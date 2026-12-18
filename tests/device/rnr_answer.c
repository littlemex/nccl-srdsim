/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Sends messages to an endpoint that takes none in for a while, and checks that every one still arrives once,
 * whether the device answers them with RNR or holds them.
 *
 *   rnr_answer RNR_RETRY COUNT IDLE_MS
 *
 * Run with SRDSIM_DEVICE_COUNT=2. One process opens an endpoint on each of the two devices, each in its own
 * domain, so that each has its own agent. When RNR_RETRY is 0 to 7, it is set on the sender's endpoint with
 * FI_OPT_EFA_RNR_RETRY before the endpoint is enabled; when it is -1, the provider's default stays. The sender
 * posts COUNT messages, each carrying its index, and is polled for IDLE_MS while nothing polls the receiver, so
 * the receiver's provider posts no more receive buffers to its QP. Then COUNT receives are posted and both
 * sides are polled until every message has arrived, for at most 60 seconds.
 * Exits 0 when every index arrived once with its payload, 1 when one is missing, repeated or wrong, 2 on any
 * other failure. How many messages the device answered with RNR is in the stand-in's SRDSIM_DEVICE_STATS line.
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
#include <rdma/fi_ext.h>

#define SIZE 256
#define MAX_COUNT 1024

#define CHECK(call) do { int r_ = (int)(call); if (r_) { \
	fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, fi_strerror(-r_)); exit(2); } } while (0)

struct side {
	struct fid_domain *dom;
	struct fid_ep *ep;
	struct fid_cq *cq;
	struct fid_av *av;
};

static void open_side(struct fid_fabric *fab, struct fi_info *info, struct side *s, int rnr_retry)
{
	struct fi_cq_attr cq_attr = { .format = FI_CQ_FORMAT_MSG, .size = 2 * MAX_COUNT };
	struct fi_av_attr av_attr = { .type = FI_AV_TABLE };

	CHECK(fi_domain(fab, info, &s->dom, NULL));
	CHECK(fi_endpoint(s->dom, info, &s->ep, NULL));
	if (rnr_retry >= 0) {
		size_t v = (size_t)rnr_retry;

		CHECK(fi_setopt(&s->ep->fid, FI_OPT_ENDPOINT, FI_OPT_EFA_RNR_RETRY, &v, sizeof(v)));
	}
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

/* Reads what cq has: the number of completions; an error completion ends the test. */
static int drain(struct fid_cq *cq, const char *who)
{
	struct fi_cq_msg_entry e[16];
	ssize_t n = fi_cq_read(cq, e, 16);

	if (n > 0)
		return (int)n;
	if (n == -FI_EAVAIL) {
		struct fi_cq_err_entry err = { 0 };

		fi_cq_readerr(cq, &err, 0);
		fprintf(stderr, "%s completion error: %s (prov %d)\n", who, fi_strerror(err.err), err.prov_errno);
		exit(2);
	}
	if (n != -FI_EAGAIN) {
		fprintf(stderr, "%s fi_cq_read: %s\n", who, fi_strerror((int)-n));
		exit(2);
	}
	return 0;
}

static void fill(char *buf, int index)
{
	int i;

	memcpy(buf, &index, sizeof(index));
	for (i = sizeof(index); i < SIZE; i++)
		buf[i] = (char)(index * 31 + i);
}

int main(int argc, char **argv)
{
	static char sbuf[MAX_COUNT][SIZE], rbuf[MAX_COUNT][SIZE];
	static struct fi_context sctx[MAX_COUNT], rctx[MAX_COUNT];
	static int seen[MAX_COUNT];
	struct fi_info *hints = fi_allocinfo(), *info, *i0 = NULL, *i1 = NULL, *it;
	struct fid_fabric *fab;
	struct side a, b;
	char name[256], want[SIZE];
	size_t len = sizeof(name);
	fi_addr_t to_b;
	double idle, start;
	int rnr_retry, count, i, sent = 0, got = 0, bad = 0;

	if (argc != 4 || (rnr_retry = atoi(argv[1])) < -1 || rnr_retry > 7 || (count = atoi(argv[2])) < 1 ||
	    count > MAX_COUNT || (idle = atof(argv[3])) < 0) {
		fprintf(stderr, "usage: %s RNR_RETRY(-1..7) COUNT(1..%d) IDLE_MS\n", argv[0], MAX_COUNT);
		return 2;
	}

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
	open_side(fab, i0, &a, rnr_retry);
	open_side(fab, i1, &b, -1);
	CHECK(fi_getname(&b.ep->fid, name, &len));
	if (fi_av_insert(a.av, name, 1, &to_b, 0, NULL) != 1) {
		fprintf(stderr, "fi_av_insert failed\n");
		return 2;
	}

	for (i = 0; i < count; i++) {
		ssize_t r;

		fill(sbuf[i], i);
		while ((r = fi_send(a.ep, sbuf[i], SIZE, NULL, to_b, &sctx[i])) == -FI_EAGAIN)
			sent += drain(a.cq, "send");
		CHECK(r);
	}
	/* the sender alone: nothing here drives the receiver's side of the provider */
	start = now_ms();
	while (now_ms() - start < idle)
		sent += drain(a.cq, "send");
	for (i = 0; i < count; i++)
		CHECK(fi_recv(b.ep, rbuf[i], SIZE, NULL, FI_ADDR_UNSPEC, &rctx[i]));
	start = now_ms();
	while ((sent < count || got < count) && now_ms() - start < 60000) {
		sent += drain(a.cq, "send");
		got += drain(b.cq, "receive");
	}
	if (sent < count || got < count) {
		printf("FAIL %d of %d sends and %d of %d receives completed within 60 s\n", sent, count, got, count);
		return 1;
	}
	for (i = 0; i < count; i++) {
		int index;

		memcpy(&index, rbuf[i], sizeof(index));
		if (index < 0 || index >= count) {
			bad++;
			continue;
		}
		fill(want, index);
		if (memcmp(want, rbuf[i], SIZE) || seen[index]++)
			bad++;
	}
	if (bad)
		printf("FAIL %d of %d received messages were wrong or repeated\n", bad, count);
	else
		printf("PASS all %d messages arrived once after the receiver took none in for %.0f ms (rnr_retry %s)\n",
		       count, idle, rnr_retry < 0 ? "default" : argv[1]);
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
