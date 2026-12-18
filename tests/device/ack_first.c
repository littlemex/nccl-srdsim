/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Checks that the device acknowledges a message without waiting for the receive's completion to reach the
 * target's CQ, as a NIC acknowledges a packet as it places it, whatever the target host is doing.
 *
 *   ack_first DELAY_MS [ROUNDS]
 *
 * Run against a stand-in built with SD_TEST_SLOW_RECEIVE_COMPLETION=DELAY_MS, in which pushing a receive's
 * completion takes DELAY_MS, and with SRDSIM_DEVICE_COUNT=2. One process opens an endpoint on each of the two
 * devices, each in its own domain, so that each has its own agent, and sends ROUNDS messages from the first to
 * the second, one at a time. For each, it polls only the sender until the send completes, then only the
 * receiver until the receive completes, and times both from the send. After each round both sides are polled
 * for three times DELAY_MS, so that the provider's own packets do not hold the next message up at the device.
 * The first round sets up the peers and is not judged. In every later round the send must complete in under half of DELAY_MS, and the receive must
 * take at least DELAY_MS, which shows the delay was in force.
 * Exits 0 when every round judged passed, 1 when one did not, 2 on any other failure.
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <rdma/fabric.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_errno.h>

#define SIZE 64

#define CHECK(call) do { int r_ = (int)(call); if (r_) { \
	fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, fi_strerror(-r_)); exit(2); } } while (0)

struct side {
	struct fid_domain *dom;
	struct fid_ep *ep;
	struct fid_cq *cq;
	struct fid_av *av;
};

static void open_side(struct fid_fabric *fab, struct fi_info *info, struct side *s)
{
	struct fi_cq_attr cq_attr = { .format = FI_CQ_FORMAT_MSG, .size = 64 };
	struct fi_av_attr av_attr = { .type = FI_AV_TABLE };

	CHECK(fi_domain(fab, info, &s->dom, NULL));
	CHECK(fi_endpoint(s->dom, info, &s->ep, NULL));
	CHECK(fi_cq_open(s->dom, &cq_attr, &s->cq, NULL));
	CHECK(fi_av_open(s->dom, &av_attr, &s->av, NULL));
	CHECK(fi_ep_bind(s->ep, &s->cq->fid, FI_SEND | FI_RECV));
	CHECK(fi_ep_bind(s->ep, &s->av->fid, 0));
	CHECK(fi_enable(s->ep));
}

static double now_ms(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

/* Polls cq until one completion, for at most limit ms from start: its time since start, or -1 on timeout. */
static double wait_one(struct fid_cq *cq, double start, double limit)
{
	struct fi_cq_msg_entry e;

	for (;;) {
		ssize_t n = fi_cq_read(cq, &e, 1);

		if (n == 1)
			return now_ms() - start;
		if (n == -FI_EAVAIL) {
			struct fi_cq_err_entry err = { 0 };

			fi_cq_readerr(cq, &err, 0);
			fprintf(stderr, "completion error: %s (prov %d)\n", fi_strerror(err.err), err.prov_errno);
			exit(2);
		}
		if (n != -FI_EAGAIN) {
			fprintf(stderr, "fi_cq_read: %s\n", fi_strerror((int)-n));
			exit(2);
		}
		if (now_ms() - start > limit)
			return -1;
	}
}

/* Polls both sides in turn until each has one completion, for at most limit ms from start: their times since
 * start in *sent and *got, -1 for a side that had none. */
static void both(struct side *a, struct side *b, double start, double limit, double *sent, double *got)
{
	*sent = *got = -1;
	while ((*sent < 0 || *got < 0) && now_ms() - start <= limit) {
		if (*sent < 0)
			*sent = wait_one(a->cq, start, now_ms() - start);
		if (*got < 0)
			*got = wait_one(b->cq, start, now_ms() - start);
	}
}

/* Polls both sides for ms, so that whatever the provider still has to send or take in goes. */
static void settle(struct side *a, struct side *b, double ms)
{
	struct fi_cq_msg_entry e;
	double start = now_ms();

	while (now_ms() - start < ms)
		if (fi_cq_read(a->cq, &e, 1) == 1 || fi_cq_read(b->cq, &e, 1) == 1) {
			fprintf(stderr, "a completion nothing was posted for\n");
			exit(2);
		}
}

int main(int argc, char **argv)
{
	struct fi_info *hints = fi_allocinfo(), *info, *i0 = NULL, *i1 = NULL, *it;
	struct fid_fabric *fab;
	struct side a, b;
	char name[256], sbuf[SIZE], rbuf[SIZE];
	size_t len = sizeof(name);
	struct fi_context sctx, rctx;
	fi_addr_t to_b;
	double delay, worst = 0;
	int rounds, round, bad = 0;

	if (argc < 2 || (delay = atof(argv[1])) <= 0) {
		fprintf(stderr, "usage: %s DELAY_MS [ROUNDS]\n", argv[0]);
		return 2;
	}
	rounds = argc > 2 ? atoi(argv[2]) : 5;

	hints->caps = FI_MSG;
	hints->ep_attr->type = FI_EP_RDM;
	hints->fabric_attr->prov_name = strdup("efa");
	hints->fabric_attr->name = strdup("efa");
	hints->domain_attr->mr_mode = FI_MR_VIRT_ADDR | FI_MR_ALLOCATED | FI_MR_PROV_KEY;
	hints->mode = FI_CONTEXT;
	CHECK(fi_getinfo(FI_VERSION(1, 18), NULL, NULL, 0, hints, &info));
	for (it = info; it; it = it->next)
		if (!i0)
			i0 = it;
		else if (strcmp(it->domain_attr->name, i0->domain_attr->name)) {
			i1 = it;
			break;
		}
	if (!i1) {
		fprintf(stderr, "two devices needed (SRDSIM_DEVICE_COUNT=2), the provider gave one\n");
		return 2;
	}
	CHECK(fi_fabric(i0->fabric_attr, &fab, NULL));
	open_side(fab, i0, &a);
	open_side(fab, i1, &b);
	CHECK(fi_getname(&b.ep->fid, name, &len));
	if (fi_av_insert(a.av, name, 1, &to_b, 0, NULL) != 1) {
		fprintf(stderr, "fi_av_insert failed\n");
		return 2;
	}
	memset(sbuf, 0x5a, sizeof(sbuf));

	for (round = 1; round <= rounds; round++) {
		double start, sent, got;
		ssize_t r;

		CHECK(fi_recv(b.ep, rbuf, sizeof(rbuf), NULL, FI_ADDR_UNSPEC, &rctx));
		start = now_ms();
		while ((r = fi_send(a.ep, sbuf, sizeof(sbuf), NULL, to_b, &sctx)) == -FI_EAGAIN)
			fi_cq_read(a.cq, NULL, 0);
		CHECK(r);
		if (round == 1) {
			/* setting the peers up needs both sides polled: the receiver posts its first receive buffers
			 * only when it is first polled, so the first message may meet none and be answered with RNR,
			 * which the sender resends only when it is polled in turn */
			both(&a, &b, start, 8 * delay, &sent, &got);
		} else {
			/* the sender alone: nothing here drives the receiver's side of the provider */
			sent = wait_one(a.cq, start, 4 * delay);
			got = wait_one(b.cq, start, 8 * delay);
		}
		if (sent < 0 || got < 0) {
			fprintf(stderr, "round %d: no %s completion within the limit\n", round, sent < 0 ? "send" : "receive");
			return 2;
		}
		printf("round %d: send completed after %.1f ms, receive after %.1f ms\n", round, sent, got);
		/* the provider's own packets of this round (the first round's handshake) each take DELAY_MS at the
		 * device too, and would hold the next round's message behind them: they are let through first */
		settle(&a, &b, 3 * delay);
		if (round == 1)
			continue;
		if (got < delay) {
			fprintf(stderr, "round %d: the receive completed in %.1f ms, under the delay of %.0f ms: "
				"the stand-in was not built with it\n", round, got, delay);
			return 2;
		}
		if (sent >= delay / 2)
			bad++;
		if (sent > worst)
			worst = sent;
	}
	if (bad)
		printf("FAIL %d of %d sends completed only after %.0f ms or more, the slowest after %.1f ms: the "
		       "acknowledgement waited for the receive's completion\n", bad, rounds - 1, delay / 2, worst);
	else
		printf("PASS every send completed within %.1f ms while each receive's completion took %.0f ms\n",
		       worst, delay);
	CHECK(fi_close(&a.ep->fid));
	CHECK(fi_close(&b.ep->fid));
	CHECK(fi_close(&a.av->fid));
	CHECK(fi_close(&b.av->fid));
	CHECK(fi_close(&a.cq->fid));
	CHECK(fi_close(&b.cq->fid));
	CHECK(fi_close(&a.dom->fid));
	CHECK(fi_close(&b.dom->fid));
	CHECK(fi_close(&fab->fid));
	fi_freeinfo(info);
	fi_freeinfo(hints);
	return bad ? 1 : 0;
}
