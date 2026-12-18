/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Closes an endpoint after its device has taken a handshake trigger and before its provider has read it, and
 * reports what happens to the write that sent the trigger.
 *
 *   trigger_lost MODE [WAIT_MS]
 *
 * Two processes on the efa fabric. The target opens an endpoint and a window, reads its CQ once (so its provider
 * posts its receive buffers), hands the sender their names, and then reads its CQ no more. The sender posts one
 * write of 1 MiB to the window. Its provider has had no handshake from the target, so it sends the target a
 * trigger (a 0-byte EAGER_RTW, efa_rdm_ep_trigger_handshake) and queues the write until the handshake comes back
 * (efa_rdm_ep_enforce_handshake_for_txe). After the sender has progressed its CQ for SETTLE_MS, so the trigger is
 * on the target's receive queue, the target:
 *
 *   close  closes its endpoint at once. A closing endpoint releases what it received without handling it
 *          (efa_rdm_cq_process_wc_closing_ep), so the trigger is never answered.
 *   read   keeps reading its CQ, which answers the trigger with a handshake, until the sender has finished
 *          waiting, and then closes: the control, in which the write must complete.
 *
 * The sender, once the target has closed (close) or started reading (read), reads its CQ for WAIT_MS and prints one line: whether the write completed, failed, or did
 * neither. Exits 0 when it printed that line, 2 when the run itself failed.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <poll.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <rdma/fabric.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_errno.h>
#include <rdma/fi_rma.h>

#define SIZE (1u << 20)
#define SETTLE_MS 200

#define CHECK(call) do { int r_ = (int)(call); if (r_) { \
	fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, fi_strerror(-r_)); exit(2); } } while (0)
#define SYS(call) do { if ((call) < 0) { perror(#call); exit(2); } } while (0)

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

static double now_ms(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static void open_side(struct side *s)
{
	struct fi_info *hints = fi_allocinfo();
	struct fi_cq_attr cq_attr = { .format = FI_CQ_FORMAT_DATA, .size = 1024 };
	struct fi_av_attr av_attr = { .type = FI_AV_TABLE };

	hints->caps = FI_MSG | FI_RMA;
	hints->ep_attr->type = FI_EP_RDM;
	hints->fabric_attr->prov_name = strdup("efa");
	hints->fabric_attr->name = strdup("efa");
	hints->domain_attr->mr_mode = FI_MR_LOCAL | FI_MR_VIRT_ADDR | FI_MR_ALLOCATED | FI_MR_PROV_KEY;
	hints->mode = FI_CONTEXT;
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

static void close_side(struct side *s, struct fid_mr *mr)
{
	if (s->ep)
		CHECK(fi_close(&s->ep->fid));
	CHECK(fi_close(&mr->fid));
	CHECK(fi_close(&s->av->fid));
	CHECK(fi_close(&s->cq->fid));
	CHECK(fi_close(&s->dom->fid));
	CHECK(fi_close(&s->fab->fid));
	fi_freeinfo(s->info);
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

/* Reads cq for ms milliseconds; counts the completions and the errors it returned. */
static void progress(struct fid_cq *cq, double ms, long *done, long *failed)
{
	struct fi_cq_data_entry e;
	struct fi_cq_err_entry err;

	for (double end = now_ms() + ms; now_ms() < end;) {
		ssize_t r = fi_cq_read(cq, &e, 1);

		if (r > 0) {
			if (done)
				*done += r;
		} else if (r == -FI_EAVAIL) {
			memset(&err, 0, sizeof(err));
			if (fi_cq_readerr(cq, &err, 0) > 0 && failed) {
				(*failed)++;
				fprintf(stderr, "write failed: %s (prov_errno %d)\n", fi_strerror(err.err), err.prov_errno);
			}
		} else if (r != -FI_EAGAIN) {
			fprintf(stderr, "fi_cq_read: %s\n", fi_strerror((int)-r));
			exit(2);
		}
	}
}

static int target(int to_sender, int from_sender, int read_first)
{
	struct side s = { 0 };
	struct target t = { .len = sizeof(t.name) };
	struct fid_mr *mr;
	char *window = calloc(1, SIZE), go, closed = 'c';

	if (!window)
		return 2;
	open_side(&s);
	CHECK(fi_mr_reg(s.dom, window, SIZE, FI_REMOTE_WRITE, 0, 0, 0, &mr, NULL));
	progress(s.cq, 10, NULL, NULL);	/* the provider posts its receive buffers on its first progress */
	CHECK(fi_getname(&s.ep->fid, t.name, &t.len));
	t.addr = (uint64_t)(uintptr_t)window;
	t.key = fi_mr_key(mr);
	SYS(write(to_sender, &t, sizeof(t)));
	read_all(from_sender, &go, 1);	/* the trigger is on this endpoint's receive queue, unread */
	if (read_first) {
		struct pollfd w = { .fd = from_sender, .events = POLLIN };

		SYS(write(to_sender, &closed, 1));
		while (poll(&w, 1, 0) == 0)	/* until the sender has finished waiting */
			progress(s.cq, 10, NULL, NULL);
	} else {
		CHECK(fi_close(&s.ep->fid));
		s.ep = NULL;
		SYS(write(to_sender, &closed, 1));
	}
	read_all(from_sender, &go, 1);
	close_side(&s, mr);
	return 0;
}

static int sender(pid_t child, int from_target, int to_target, const char *mode, long wait_ms)
{
	struct side s = { 0 };
	struct target t;
	struct fi_context ctx;
	struct fid_mr *mr;
	fi_addr_t to;
	char *src = malloc(SIZE), closed;
	long done = 0, failed = 0;
	int status;

	if (!src)
		return 2;
	memset(src, 0x5a, SIZE);
	read_all(from_target, &t, sizeof(t));
	open_side(&s);
	CHECK(fi_mr_reg(s.dom, src, SIZE, FI_WRITE, 0, 0, 0, &mr, NULL));
	if (fi_av_insert(s.av, t.name, 1, &to, 0, NULL) != 1) {
		fprintf(stderr, "fi_av_insert failed\n");
		return 2;
	}
	CHECK(fi_write(s.ep, src, SIZE, fi_mr_desc(mr), to, t.addr, t.key, &ctx));
	progress(s.cq, SETTLE_MS, &done, &failed);	/* sends the trigger */
	SYS(write(to_target, "g", 1));
	read_all(from_target, &closed, 1);
	progress(s.cq, (double)wait_ms, &done, &failed);
	printf("pids sender %d target %d\n", (int)getpid(), (int)child);
	printf("%s: the target's endpoint closed %s; in %ld ms after that the write %s\n", mode,
	       strcmp(mode, "close") ? "only after this wait, reading its CQ throughout" : "with the trigger unread", wait_ms,
	       done ? "completed" : failed ? "failed" : "neither completed nor failed");
	SYS(write(to_target, "x", 1));
	SYS(waitpid(child, &status, 0));
	if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
		fprintf(stderr, "the target failed\n");
		return 2;
	}
	/* the write may still be queued: the sender's endpoint is closed with it, as aws-ofi-nccl's close does */
	close_side(&s, mr);
	return 0;
}

int main(int argc, char **argv)
{
	const char *mode = argc > 1 ? argv[1] : "";
	long wait_ms = argc > 2 ? atol(argv[2]) : 3000;
	int up[2], down[2];
	pid_t child;

	if ((strcmp(mode, "close") && strcmp(mode, "read")) || wait_ms < 1) {
		fprintf(stderr, "usage: %s close|read [WAIT_MS]\n", argv[0]);
		return 2;
	}
	SYS(pipe(up));
	SYS(pipe(down));
	SYS(child = fork());
	if (child == 0) {
		close(up[0]);
		close(down[1]);
		return target(up[1], down[0], !strcmp(mode, "read"));
	}
	close(up[1]);
	close(down[0]);
	return sender(child, up[0], down[1], mode, wait_ms);
}
