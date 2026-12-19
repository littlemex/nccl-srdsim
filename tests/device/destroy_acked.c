/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Destroys a QP while the acknowledgement of a write it posted is on its way, for tools/device_monitor.py to
 * check the order of the write's completion and the QP's destroy.
 *
 *   destroy_acked [ROUNDS]
 *
 * Two processes on the efa-direct fabric. The target opens an endpoint and a window, hands the sender their
 * names, and waits, its device running. The sender, ROUNDS times, opens an endpoint, posts one write of 4 KiB
 * to the window, and closes the endpoint at once, without reading a completion: the target's device
 * acknowledges the write while the sender's QP is being destroyed. With the stand-in built with
 * -DSD_TEST_ACK_QUEUED_AT_DESTROY the acknowledgement is queued on the QP's socket when the destroy begins,
 * on every round. Exits 0 once both have closed, 2 on any failure.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include <rdma/fabric.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_errno.h>
#include <rdma/fi_rma.h>

#define SIZE 4096u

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

/* What the target hands the sender: its endpoint's name, and where its window is. */
struct target {
	char name[256];
	size_t len;
	uint64_t addr, key;
};

static void open_side(struct side *s)
{
	struct fi_info *hints = fi_allocinfo();
	struct fi_cq_attr cq_attr = { .format = FI_CQ_FORMAT_DATA, .size = 1024 };
	struct fi_av_attr av_attr = { .type = FI_AV_TABLE };

	hints->caps = FI_MSG | FI_RMA;
	hints->ep_attr->type = FI_EP_RDM;
	hints->fabric_attr->prov_name = strdup("efa");
	hints->fabric_attr->name = strdup("efa-direct");
	hints->domain_attr->mr_mode = FI_MR_LOCAL | FI_MR_VIRT_ADDR | FI_MR_ALLOCATED | FI_MR_PROV_KEY;
	hints->mode = FI_CONTEXT | FI_RX_CQ_DATA;	/* efa-direct offers FI_RMA only to a caller that accepts FI_RX_CQ_DATA */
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

static int target(int to_sender, int from_sender)
{
	struct side s = { 0 };
	struct target t = { .len = sizeof(t.name) };
	struct fid_mr *mr;
	char *window = calloc(1, SIZE), done;

	if (!window)
		return 2;
	open_side(&s);
	CHECK(fi_mr_reg(s.dom, window, SIZE, FI_REMOTE_WRITE, 0, 0, 0, &mr, NULL));
	CHECK(fi_getname(&s.ep->fid, t.name, &t.len));
	t.addr = (uint64_t)(uintptr_t)window;
	t.key = fi_mr_key(mr);
	SYS(write(to_sender, &t, sizeof(t)));
	read_all(from_sender, &done, 1);	/* the device acknowledges the writes meanwhile */
	close_side(&s, mr);
	return 0;
}

static int sender(pid_t child, int from_target, int to_target, long rounds)
{
	struct target t;
	struct fi_context ctx;
	char *src = malloc(SIZE);
	int status;

	if (!src)
		return 2;
	memset(src, 0x5a, SIZE);
	read_all(from_target, &t, sizeof(t));
	for (long i = 0; i < rounds; i++) {
		struct side s = { 0 };
		struct fid_mr *mr;
		fi_addr_t to;

		open_side(&s);
		CHECK(fi_mr_reg(s.dom, src, SIZE, FI_WRITE, 0, 0, 0, &mr, NULL));
		if (fi_av_insert(s.av, t.name, 1, &to, 0, NULL) != 1) {
			fprintf(stderr, "fi_av_insert failed\n");
			return 2;
		}
		CHECK(fi_write(s.ep, src, SIZE, fi_mr_desc(mr), to, t.addr, t.key, &ctx));
		/* no completion read: the QP goes while the write's acknowledgement is on its way */
		CHECK(fi_close(&s.ep->fid));
		s.ep = NULL;
		close_side(&s, mr);
	}
	printf("%ld rounds of one write of %u bytes, each QP destroyed right after its post\n", rounds, SIZE);
	SYS(write(to_target, "x", 1));
	SYS(waitpid(child, &status, 0));
	if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
		fprintf(stderr, "the target failed\n");
		return 2;
	}
	return 0;
}

int main(int argc, char **argv)
{
	long rounds = argc > 1 ? atol(argv[1]) : 20;
	int up[2], down[2];
	pid_t child;

	if (rounds < 1)
		return 2;
	SYS(pipe(up));
	SYS(pipe(down));
	SYS(child = fork());
	if (child == 0) {
		close(up[0]);
		close(down[1]);
		return target(up[1], down[0]);
	}
	close(up[1]);
	close(down[0]);
	return sender(child, up[0], down[1], rounds);
}
