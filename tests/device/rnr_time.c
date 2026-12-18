/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Measures how long the device takes to answer a send with RNR when the target has posted no receive, for one
 * IBV_QP_RNR_RETRY value: the time the device's own resends take, which the stand-in models as SD_RNR_HOLD_MS.
 *
 *   rnr_time RNR_RETRY ROUNDS
 *
 * Runs the same on real EFA and on the stand-in (SRDSIM_DEVICE_COUNT=2). One process opens an endpoint on each
 * of two devices. The receiver is never polled, so its provider never posts a receive buffer to its QP. The
 * sender has resource management disabled (FI_RM_DISABLED), so the provider reports RNR to it as an error
 * completion instead of resending, and has RNR_RETRY (0 to 6) set with FI_OPT_EFA_RNR_RETRY. Each round posts
 * one send and times it until its completion. Prints each time and the median.
 * Exits 0 when every round ended in RNR (provider error 10), 1 when one completed or failed otherwise, 2 on any
 * other failure.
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

#define SIZE 64
#define MAX_COUNT 16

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

static int cmp(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return x < y ? -1 : x > y;
}

int main(int argc, char **argv)
{
	struct fi_info *hints = fi_allocinfo(), *info, *i0 = NULL, *i1 = NULL, *it;
	struct fid_fabric *fab;
	struct side a, b;
	char name[256], sbuf[SIZE];
	size_t len = sizeof(name);
	struct fi_context ctx;
	fi_addr_t to_b;
	double t[MAX_COUNT];
	int rnr_retry, rounds, i, bad = 0;

	if (argc != 3 || (rnr_retry = atoi(argv[1])) < 0 || rnr_retry > 6 || (rounds = atoi(argv[2])) < 1 ||
	    rounds > MAX_COUNT) {
		fprintf(stderr, "usage: %s RNR_RETRY(0..6) ROUNDS(1..%d)\n", argv[0], MAX_COUNT);
		return 2;
	}
	hints->caps = FI_MSG;
	hints->ep_attr->type = FI_EP_RDM;
	hints->fabric_attr->prov_name = strdup("efa");
	hints->fabric_attr->name = strdup("efa");
	hints->domain_attr->mr_mode = FI_MR_VIRT_ADDR | FI_MR_ALLOCATED | FI_MR_PROV_KEY;
	hints->domain_attr->resource_mgmt = FI_RM_DISABLED;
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
		fprintf(stderr, "two devices needed, the provider gave one\n");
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
	memset(sbuf, 0x5a, sizeof(sbuf));
	for (i = 0; i < rounds; i++) {
		struct fi_cq_msg_entry e;
		double start = now_ms();
		ssize_t r, n;

		while ((r = fi_send(a.ep, sbuf, SIZE, NULL, to_b, &ctx)) == -FI_EAGAIN)
			fi_cq_read(a.cq, NULL, 0);
		CHECK(r);
		while ((n = fi_cq_read(a.cq, &e, 1)) == -FI_EAGAIN && now_ms() - start < 30000)
			;
		t[i] = now_ms() - start;
		if (n == -FI_EAVAIL) {
			struct fi_cq_err_entry err = { 0 };

			fi_cq_readerr(a.cq, &err, 0);
			printf("round %d: %.3f ms, error %s, provider error %d\n", i + 1, t[i], fi_strerror(err.err),
			       err.prov_errno);
			if (err.prov_errno != 10)
				bad++;
		} else {
			printf("round %d: %.3f ms, %s\n", i + 1, t[i], n == 1 ? "completed without error" : "no completion");
			bad++;
		}
	}
	qsort(t, (size_t)rounds, sizeof(t[0]), cmp);
	printf("%s rnr_retry %d: median %.3f ms over %d rounds (min %.3f, max %.3f)\n", bad ? "FAIL" : "PASS",
	       rnr_retry, t[rounds / 2], rounds, t[0], t[rounds - 1]);
	return bad ? 1 : 0;
}
