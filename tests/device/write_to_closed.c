/* SPDX-License-Identifier: Apache-2.0 */
/*
 * What a write to a peer that has closed its endpoint completes with, and how long that takes, on a real EFA
 * device or the stand-in, so that the two can be compared.
 *
 *   write_to_closed FABRIC [COUNT] [WHAT] [PEER]
 *
 * FABRIC is efa or efa-direct. Two processes. The target opens an endpoint and a window, hands the sender
 * their names, and keeps reading its completion queue. PEER says whether the target inserts the sender's
 * address into its own address vector first: "known" (the default) does, "unknown" does not. On efa-direct an
 * RMA write lands only at a target that has an address handle for the sender, which the target's insert
 * creates; the efa fabric creates one itself in its handshake. The sender first writes once and waits for that
 * write to complete, so the two have met. Then the target closes, as WHAT says:
 * "ep" (the default) closes its endpoint, which destroys its QP; "mr" closes only the window's registration.
 * The sender then posts COUNT writes (default 8) one at a time and prints, for each, how it completed (ok, or
 * the error and the provider's error number and text) and the microseconds from the post to the completion.
 * A write that has not completed after 30 s is printed as such. Exits 0 once every write is accounted for,
 * 2 on a failure of the test itself.
 */
#define _GNU_SOURCE
#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <rdma/fabric.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_errno.h>
#include <rdma/fi_rma.h>

#define SIZE 4096
#define WAIT_US (30 * 1000000LL)

#define CHECK(call) do { int r_ = (int)(call); if (r_) { \
	fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, fi_strerror(-r_)); exit(2); } } while (0)
#define SYS(call) do { if ((call) < 0) { perror(#call); exit(2); } } while (0)

static const char *fabric;

struct side {
	struct fi_info *info;
	struct fid_fabric *fab;
	struct fid_domain *dom;
	struct fid_ep *ep;
	struct fid_cq *cq;
	struct fid_av *av;
};

struct target {
	char name[256];
	size_t len;
	uint64_t addr, key;
};

static long long now_us(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1000000LL + t.tv_nsec / 1000;
}

static void open_side(struct side *s)
{
	struct fi_info *hints = fi_allocinfo();
	struct fi_cq_attr cq_attr = { .format = FI_CQ_FORMAT_DATA, .size = 1024 };
	struct fi_av_attr av_attr = { .type = FI_AV_TABLE };

	hints->caps = FI_MSG | FI_RMA;
	hints->ep_attr->type = FI_EP_RDM;
	hints->fabric_attr->prov_name = strdup("efa");
	hints->fabric_attr->name = strdup(fabric);
	hints->domain_attr->mr_mode = FI_MR_LOCAL | FI_MR_VIRT_ADDR | FI_MR_ALLOCATED | FI_MR_PROV_KEY;
	/* efa-direct offers FI_RMA only to a caller that accepts FI_RX_CQ_DATA */
	hints->mode = FI_CONTEXT | FI_CONTEXT2 | FI_RX_CQ_DATA;
	CHECK(fi_getinfo(FI_VERSION(1, 18), NULL, NULL, 0, hints, &s->info));
	fi_freeinfo(hints);
	CHECK(fi_fabric(s->info->fabric_attr, &s->fab, NULL));
	CHECK(fi_domain(s->fab, s->info, &s->dom, NULL));
	CHECK(fi_endpoint(s->dom, s->info, &s->ep, NULL));
	CHECK(fi_cq_open(s->dom, &cq_attr, &s->cq, NULL));
	CHECK(fi_av_open(s->dom, &av_attr, &s->av, NULL));
	CHECK(fi_ep_bind(s->ep, &s->cq->fid, FI_TRANSMIT | FI_RECV));
	CHECK(fi_ep_bind(s->ep, &s->av->fid, 0));
	CHECK(fi_enable(s->ep));
}

static void read_all(int fd, void *buf, size_t len)
{
	for (size_t got = 0; got < len;) {
		ssize_t r = read(fd, (char *)buf + got, len - got);

		if (r <= 0) {
			fprintf(stderr, "the other process went away\n");
			exit(2);
		}
		got += (size_t)r;
	}
}

/* Reads the target's CQ until a byte arrives on fd, so that its endpoint answers what it is sent. */
static void progress_until(struct side *s, int fd)
{
	struct fi_cq_data_entry e;
	char c;

	for (;;) {
		fd_set set;
		struct timeval tv = { 0, 1000 };

		(void)fi_cq_read(s->cq, &e, 1);
		FD_ZERO(&set);
		FD_SET(fd, &set);
		if (select(fd + 1, &set, NULL, NULL, &tv) > 0) {
			read_all(fd, &c, 1);
			return;
		}
	}
}

static int target(int to_sender, int from_sender, const char *what, bool known)
{
	struct side s = { 0 };
	struct target t = { .len = sizeof(t.name) }, them;
	struct fid_mr *mr;
	char *window = calloc(1, SIZE);
	fi_addr_t peer;

	open_side(&s);
	CHECK(fi_mr_reg(s.dom, window, SIZE, FI_REMOTE_WRITE, 0, 0, 0, &mr, NULL));
	CHECK(fi_getname(&s.ep->fid, t.name, &t.len));
	t.addr = (uint64_t)(uintptr_t)window;
	t.key = fi_mr_key(mr);
	SYS(write(to_sender, &t, sizeof(t)));
	read_all(from_sender, &them, sizeof(them));
	if (known && fi_av_insert(s.av, them.name, 1, &peer, 0, NULL) != 1) {
		fprintf(stderr, "the target's fi_av_insert failed\n");
		return 2;
	}
	SYS(write(to_sender, "r", 1));
	progress_until(&s, from_sender);		/* the first write has completed */
	if (strcmp(what, "mr") == 0) {
		CHECK(fi_close(&mr->fid));
		mr = NULL;
	} else {
		CHECK(fi_close(&s.ep->fid));
		s.ep = NULL;
	}
	SYS(write(to_sender, "c", 1));
	if (s.ep)
		progress_until(&s, from_sender);	/* keep answering while the sender writes */
	else
		read_all(from_sender, &t, 1);
	if (s.ep)
		CHECK(fi_close(&s.ep->fid));
	if (mr)
		CHECK(fi_close(&mr->fid));
	return 0;
}

/* Posts one write and waits for its completion; prints how it ended and after how long. */
static void one_write(struct side *s, struct fid_mr *mr, char *src, fi_addr_t to, const struct target *t, int i)
{
	struct fi_context2 ctx;
	struct fi_cq_data_entry e;
	struct fi_cq_err_entry err;
	long long start = now_us(), took;
	ssize_t r;

	do {
		r = fi_write(s->ep, src, SIZE, fi_mr_desc(mr), to, t->addr, t->key, &ctx);
		if (r == -FI_EAGAIN)
			(void)fi_cq_read(s->cq, &e, 0);
	} while (r == -FI_EAGAIN && now_us() - start < WAIT_US);
	if (r) {
		printf("write %d: post failed after %lld us: %s\n", i, now_us() - start, fi_strerror((int)-r));
		return;
	}
	for (;;) {
		r = fi_cq_read(s->cq, &e, 1);
		took = now_us() - start;
		if (r == 1) {
			printf("write %d: ok after %lld us\n", i, took);
			return;
		}
		if (r == -FI_EAVAIL) {
			memset(&err, 0, sizeof(err));
			(void)fi_cq_readerr(s->cq, &err, 0);
			printf("write %d: error after %lld us: err %d (%s), prov_errno %d (%s)\n", i, took, err.err,
			       fi_strerror(err.err), err.prov_errno,
			       fi_cq_strerror(s->cq, err.prov_errno, err.err_data, NULL, 0));
			return;
		}
		if (r != -FI_EAGAIN) {
			printf("write %d: fi_cq_read failed after %lld us: %s\n", i, took, fi_strerror((int)-r));
			return;
		}
		if (took > WAIT_US) {
			printf("write %d: no completion after %lld us\n", i, took);
			return;
		}
	}
}

static int sender(pid_t child, int from_target, int to_target, long count, const char *what, bool known)
{
	struct side s = { 0 };
	struct target t, me = { .len = sizeof(me.name) };
	struct fid_mr *mr;
	fi_addr_t to;
	char *src = malloc(SIZE), c;
	int status;

	memset(src, 0x5a, SIZE);
	open_side(&s);
	CHECK(fi_mr_reg(s.dom, src, SIZE, FI_WRITE, 0, 0, 0, &mr, NULL));
	read_all(from_target, &t, sizeof(t));
	if (fi_av_insert(s.av, t.name, 1, &to, 0, NULL) != 1) {
		fprintf(stderr, "fi_av_insert failed\n");
		return 2;
	}
	CHECK(fi_getname(&s.ep->fid, me.name, &me.len));
	SYS(write(to_target, &me, sizeof(me)));
	read_all(from_target, &c, 1);				/* the target has inserted it, or not */
	printf("fabric %s, provider %s, the sender %s to the target, the target closes its %s\n", fabric,
	       s.info->fabric_attr->prov_name, known ? "known" : "unknown",
	       strcmp(what, "mr") == 0 ? "window's registration" : "endpoint");
	one_write(&s, mr, src, to, &t, 0);			/* before the close */
	SYS(write(to_target, "w", 1));
	read_all(from_target, &c, 1);				/* closed */
	for (int i = 1; i <= count; i++)
		one_write(&s, mr, src, to, &t, i);
	SYS(write(to_target, "x", 1));
	SYS(waitpid(child, &status, 0));
	CHECK(fi_close(&s.ep->fid));
	CHECK(fi_close(&mr->fid));
	CHECK(fi_close(&s.av->fid));
	CHECK(fi_close(&s.cq->fid));
	CHECK(fi_close(&s.dom->fid));
	CHECK(fi_close(&s.fab->fid));
	fi_freeinfo(s.info);
	return WIFEXITED(status) && WEXITSTATUS(status) == 0 ? 0 : 2;
}

int main(int argc, char **argv)
{
	long count = argc > 2 ? atol(argv[2]) : 8;
	const char *what = argc > 3 ? argv[3] : "ep";
	const char *peer = argc > 4 ? argv[4] : "known";
	int up[2], down[2];
	pid_t child;

	if (argc < 2 || (strcmp(argv[1], "efa") && strcmp(argv[1], "efa-direct")) || count < 1 ||
	    (strcmp(what, "ep") && strcmp(what, "mr")) || (strcmp(peer, "known") && strcmp(peer, "unknown"))) {
		fprintf(stderr, "usage: %s efa|efa-direct [COUNT] [ep|mr] [known|unknown]\n", argv[0]);
		return 2;
	}
	fabric = argv[1];
	setvbuf(stdout, NULL, _IOLBF, 0);
	SYS(pipe(up));
	SYS(pipe(down));
	SYS(child = fork());
	if (child == 0) {
		close(up[0]);
		close(down[1]);
		return target(up[1], down[0], what, strcmp(peer, "known") == 0);
	}
	close(up[1]);
	close(down[0]);
	return sender(child, up[0], down[1], count, what, strcmp(peer, "known") == 0);
}
