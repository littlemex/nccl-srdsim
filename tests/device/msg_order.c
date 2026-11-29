/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Checks EFA-MSG-001: on the efa fabric's RDM endpoints, messages from one endpoint to another are
 * received in the order they were sent, although SRD below delivers them in any order (EFA-MSG-002).
 *
 *   msg_order [COUNT]
 *
 * One process opens two endpoints on the same domain, sends COUNT numbered messages from the first to
 * the second, sizes alternating between one that fits a packet and one that does not, and checks that
 * the i-th receive holds message i, whole: its length, and a marker at its start and end that no other
 * message and no untouched buffer has. Every receive is posted with room for the larger size, so a message
 * taken by the wrong receive shows as out of order, not as truncated. Each operation has its own context,
 * as FI_CONTEXT asks, and each receive completion must name a receive and give its message's length. Two
 * endpoints on one host would use shm unless FI_EFA_ENABLE_SHM_TRANSFER=0, which the caller sets so that
 * the messages cross the device.
 * Exits 0 when every message arrived in order, 1 when one did not, 2 on any other failure.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <rdma/fabric.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_errno.h>

#define SMALL 64
#define LARGE (64 * 1024)
#define WINDOW 64

#define CHECK(call) do { int r_ = (int)(call); if (r_) { \
	fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, fi_strerror(-r_)); exit(2); } } while (0)

struct side {
	struct fid_ep *ep;
	struct fid_cq *cq;
	struct fid_av *av;
};

static void open_side(struct fid_domain *dom, struct fi_info *info, struct side *s)
{
	struct fi_cq_attr cq_attr = { .format = FI_CQ_FORMAT_MSG, .size = 4 * WINDOW };
	struct fi_av_attr av_attr = { .type = FI_AV_TABLE };

	CHECK(fi_endpoint(dom, info, &s->ep, NULL));
	CHECK(fi_cq_open(dom, &cq_attr, &s->cq, NULL));
	CHECK(fi_av_open(dom, &av_attr, &s->av, NULL));
	CHECK(fi_ep_bind(s->ep, &s->cq->fid, FI_SEND | FI_RECV));
	CHECK(fi_ep_bind(s->ep, &s->av->fid, 0));
	CHECK(fi_enable(s->ep));
}

static size_t size_of(long i)
{
	return i % 2 ? LARGE : SMALL;
}

static struct fi_context *rctx;
static long count;

/* The marker of message i: never 0, so a buffer nothing was written to does not pass for message 0. */
static uint64_t marker(long i)
{
	return 0x5352444d00000000ull | (uint64_t)(i + 1);
}

/*
 * Reads completions into *done, after checking each receive completion (recv true) names a receive and
 * gives the length its message has; exits 2 on an error completion or a completion that does not.
 */
static int drain(struct fid_cq *cq, long *done, bool recv)
{
	struct fi_cq_msg_entry e[16];
	ssize_t n = fi_cq_read(cq, e, 16), k;

	if (n == -FI_EAVAIL) {
		struct fi_cq_err_entry err = { 0 };

		fi_cq_readerr(cq, &err, 0);
		fprintf(stderr, "completion error: %s (prov %d)\n", fi_strerror(err.err), err.prov_errno);
		exit(2);
	}
	if (n < 0 && n != -FI_EAGAIN) {
		fprintf(stderr, "fi_cq_read: %s\n", fi_strerror((int)-n));
		exit(2);
	}
	for (k = 0; recv && k < n; k++) {
		long i = (struct fi_context *)e[k].op_context - rctx;

		if (i < 0 || i >= count || !(e[k].flags & FI_RECV)) {
			fprintf(stderr, "a receive completion that names no receive\n");
			exit(2);
		}
		/* the length is the message's that the receive took, which need not be message i's */
		if (e[k].len != SMALL && e[k].len != LARGE) {
			fprintf(stderr, "receive %ld completed with %zu bytes\n", i, e[k].len);
			exit(2);
		}
	}
	if (n > 0)
		*done += n;
	return n > 0 ? (int)n : 0;
}

int main(int argc, char **argv)
{
	long sent = 0, send_done = 0, posted = 0, recv_done = 0;
	struct fi_info *hints = fi_allocinfo(), *info;
	struct fid_fabric *fab;
	struct fid_domain *dom;
	struct side a, b;
	char name[256];
	size_t len = sizeof(name);
	fi_addr_t to_b;
	char **rbuf, **sbuf;
	struct fi_context *sctx;
	long i, bad = 0;

	count = argc > 1 ? atol(argv[1]) : 2000;

	hints->caps = FI_MSG;
	hints->ep_attr->type = FI_EP_RDM;
	hints->fabric_attr->prov_name = strdup("efa");
	hints->fabric_attr->name = strdup("efa");
	hints->domain_attr->mr_mode = FI_MR_VIRT_ADDR | FI_MR_ALLOCATED | FI_MR_PROV_KEY;
	hints->mode = FI_CONTEXT;
	CHECK(fi_getinfo(FI_VERSION(1, 18), NULL, NULL, 0, hints, &info));
	CHECK(fi_fabric(info->fabric_attr, &fab, NULL));
	CHECK(fi_domain(fab, info, &dom, NULL));
	open_side(dom, info, &a);
	open_side(dom, info, &b);
	CHECK(fi_getname(&b.ep->fid, name, &len));
	if (fi_av_insert(a.av, name, 1, &to_b, 0, NULL) != 1) {
		fprintf(stderr, "fi_av_insert failed\n");
		return 2;
	}

	/* A buffer per message, so that up to WINDOW sends are in flight and SRD can reorder them. */
	rbuf = calloc((size_t)count, sizeof(*rbuf));
	sbuf = calloc((size_t)count, sizeof(*sbuf));
	rctx = calloc((size_t)count, sizeof(*rctx));
	sctx = calloc((size_t)count, sizeof(*sctx));
	if (!rbuf || !sbuf || !rctx || !sctx)
		return 2;
	for (i = 0; i < count; i++) {
		uint64_t m = marker(i);

		rbuf[i] = calloc(1, LARGE);
		sbuf[i] = calloc(1, size_of(i));
		if (!rbuf[i] || !sbuf[i])
			return 2;
		memcpy(sbuf[i], &m, sizeof(m));
		memcpy(sbuf[i] + size_of(i) - sizeof(m), &m, sizeof(m));
	}

	while (recv_done < count || send_done < count) {
		while (posted < count && posted - recv_done < WINDOW) {
			ssize_t r = fi_recv(b.ep, rbuf[posted], LARGE, NULL, FI_ADDR_UNSPEC, &rctx[posted]);

			if (r == -FI_EAGAIN)
				break;
			CHECK(r);
			posted++;
		}
		while (sent < count && sent - send_done < WINDOW && sent < posted) {
			ssize_t r = fi_send(a.ep, sbuf[sent], size_of(sent), NULL, to_b, &sctx[sent]);

			if (r == -FI_EAGAIN)
				break;
			CHECK(r);
			sent++;
		}
		drain(a.cq, &send_done, false);
		drain(b.cq, &recv_done, true);
	}

	for (i = 0; i < count; i++) {
		uint64_t head, tail;

		memcpy(&head, rbuf[i], sizeof(head));
		memcpy(&tail, rbuf[i] + size_of(i) - sizeof(tail), sizeof(tail));
		if (head != marker(i) || tail != marker(i)) {
			if (bad < 5)
				fprintf(stderr, "receive %ld holds message %lld (tail %lld)\n", i,
					(long long)(head & 0xffffffffu) - 1, (long long)(tail & 0xffffffffu) - 1);
			bad++;
		}
	}
	printf("%s %ld of %ld messages out of order\n", bad ? "FAIL" : "PASS", bad, count);
	CHECK(fi_close(&a.ep->fid));
	CHECK(fi_close(&b.ep->fid));
	CHECK(fi_close(&a.av->fid));
	CHECK(fi_close(&b.av->fid));
	CHECK(fi_close(&a.cq->fid));
	CHECK(fi_close(&b.cq->fid));
	CHECK(fi_close(&dom->fid));
	CHECK(fi_close(&fab->fid));
	fi_freeinfo(info);
	fi_freeinfo(hints);
	for (i = 0; i < count; i++) {
		free(rbuf[i]);
		free(sbuf[i]);
	}
	free(rbuf);
	free(sbuf);
	free(rctx);
	free(sctx);
	return bad ? 1 : 0;
}
