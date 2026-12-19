/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Frames and the agent: the thread per device context that does what the hardware does on its own.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/timerfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "queue.h"

/*
 * Memory the agent needs to keep work it has accepted. Running out of it would lose a WR without a completion,
 * which no device does, so the process stops instead, loudly.
 */
static void *xcalloc(size_t n, size_t size)
{
	void *p = calloc(n, size);

	if (!p) {
		sd_log("out of memory: %zu x %zu bytes; work the device accepted would be lost", n, size);
		abort();
	}
	return p;
}

#define SD_MAGIC 0x53524446u		/* "SRDF" */

enum sd_frame_type {
	SD_F_SEND = 1,		/* a whole message */
	SD_F_WRITE,		/* a chunk of an RDMA write */
	SD_F_READ_REQ,		/* a read of [raddr, raddr + total) under rkey */
	SD_F_READ_RESP,		/* a chunk of the answer to a read, or its status */
	SD_F_ACK,		/* the target finished a send or a write; status says how */
};

#define SD_FF_IMM 1u
/* The requester's QP resends a message without a receive a limited number of times (rnr_retry below 7). */
#define SD_FF_RNR_LIMITED 4u
/* ... and has not yet been answered with RNR by this destination (SD_RNR_FIRST_HOLD_US). */
#define SD_FF_RNR_FIRST 8u
#define SD_MORE 1
/* How long a QP being destroyed waits for full destinations to take what was posted to it. */
#define SD_ORPHAN_SEND_MS 2000

struct sd_frame {
	uint32_t magic;
	uint8_t type, flags;
	uint16_t status;
	uint32_t src_dev, src_qpn, dst_qpn, qkey, rkey, imm, len;
	uint64_t op_id, raddr, total, offset;
	unsigned char data[];
};

#define SD_FRAME_MAX (sizeof(struct sd_frame) + (SD_CHUNK > SD_PORT_MAX_MSG_SZ ? SD_CHUNK : SD_PORT_MAX_MSG_SZ))

enum sd_tx_kind { SD_TX_OP, SD_TX_ACK, SD_TX_RESP };

struct sd_chunks;

/* Something the agent has to send: the frames of an op, an acknowledgement, or the answer to a read. */
struct sd_tx {
	struct sd_tx *next;
	enum sd_tx_kind kind;
	struct sd_qp *from;
	struct sd_op *op;		/* SD_TX_OP */
	int dev;			/* SD_TX_ACK and SD_TX_RESP: where to */
	uint32_t dst_qpn;
	uint64_t op_id;
	uint16_t status;
	uint32_t rkey;			/* SD_TX_RESP: the memory to read, through the key the request named */
	uint64_t raddr, total;
	struct sd_chunks *chunks;	/* SD_TX_RESP: the chunks still to send */
};

/* An RDMA write arriving at a QP of this context, until its last chunk. */
struct sd_rxw {
	struct sd_rxw *next;
	uint32_t src_dev, src_qpn, dst_qpn;
	uint64_t op_id, total;
	struct sd_chunks *chunks;	/* the chunks still to arrive; a repeated one is taken once */
	uint16_t status;
	bool acked;		/* only under SD_MUTATION_EARLY_ACK */
};

/*
 * How many of the first queued items, or of the first chunks of one transfer not yet sent, the next frame is
 * drawn from under SRDSIM_MODE=srd.
 */
#define SD_REORDER_WINDOW 16

struct sd_agent {
	pthread_t thread;
	int epfd, wakefd;
	int rnr_timer;			/* timerfd: fires when the first held frame is due for RNR */
	bool stop;
	struct sd_tx *tx, **tx_tail;
	struct sd_op *inflight;		/* sent, waiting for their answer */
	struct sd_rxw *rxw;
	uint64_t next_op_id;
	bool reorder;
	uint64_t rng, seed;
	/* reported at close under SRDSIM_DEVICE_STATS */
	uint64_t frames, reordered, chunks_reordered;
	uint64_t gpu_out, gpu_in;	/* payload bytes read from and placed into GPU memory (src/gpu contract) */
	uint64_t rnr;			/* messages answered with RNR because no receive was posted */
	unsigned char buf[SD_FRAME_MAX];
};

static uint64_t rng_next(struct sd_agent *ag)
{
	ag->rng ^= ag->rng << 13;
	ag->rng ^= ag->rng >> 7;
	ag->rng ^= ag->rng << 17;
	return ag->rng;
}

/*
 * The chunks of one RDMA transfer, by index (chunk i starts at byte i * SD_CHUNK): which are done, and, on
 * the sending side, which goes next. SRD does not keep the packets of one operation in order (EFA-RMA-001),
 * so under SRDSIM_MODE=srd the next chunk is drawn from the first SD_REORDER_WINDOW not yet sent, and every
 * draw that is not the lowest is counted in chunks_reordered. The receiving side keeps the same record, so
 * it takes each chunk once and finishes when every chunk has come, not when enough bytes have.
 */
struct sd_chunks {
	uint64_t n, first, left;	/* how many; the lowest not done; how many are not */
	uint64_t next;			/* the chunk drawn to go next, kept until it is out; UINT64_MAX for none */
	uint8_t done[];			/* one bit per chunk */
};

static uint64_t chunk_len(uint64_t total, uint64_t i)
{
	uint64_t off = i * SD_CHUNK;

	return total - off < SD_CHUNK ? total - off : SD_CHUNK;
}

/* A transfer of no bytes still travels as one empty chunk. */
static struct sd_chunks *chunks_new(uint64_t total)
{
	uint64_t n = total ? (total + SD_CHUNK - 1) / SD_CHUNK : 1;
	struct sd_chunks *c = xcalloc(1, sizeof(*c) + (n + 7) / 8);

	c->n = c->left = n;
	c->next = UINT64_MAX;
	return c;
}

void chunks_free(struct sd_chunks *c)
{
	free(c);
}

static bool chunk_is_done(const struct sd_chunks *c, uint64_t i)
{
	return c->done[i / 8] & (1u << (i % 8));
}

/* Marks chunk i done; false when it already was. */
static bool chunk_mark(struct sd_chunks *c, uint64_t i)
{
	if (chunk_is_done(c, i))
		return false;
	c->done[i / 8] |= (uint8_t)(1u << (i % 8));
	c->left--;
	while (c->first < c->n && chunk_is_done(c, c->first))
		c->first++;
	return true;
}

static uint64_t chunk_pick(struct sd_agent *ag, struct sd_chunks *c)
{
	uint64_t i, w = 0, k = 0;

	if (c->next != UINT64_MAX)
		return c->next;
	if (ag->reorder) {
		for (i = c->first; i < c->n && w < SD_REORDER_WINDOW; i++)
			if (!chunk_is_done(c, i))
				w++;
		k = rng_next(ag) % w;
	}
	if (k)
		ag->chunks_reordered++;
	for (i = c->first; chunk_is_done(c, i) || k-- > 0; i++)
		;
	c->next = i;
	return i;
}

static void chunk_sent(struct sd_chunks *c)
{
	chunk_mark(c, c->next);
	c->next = UINT64_MAX;
}

/* Whether a frame carries a whole chunk of a transfer of total bytes that c describes. */
static bool chunk_fits(const struct sd_chunks *c, uint64_t total, const struct sd_frame *f)
{
	return f->total == total && f->offset % SD_CHUNK == 0 && f->offset / SD_CHUNK < c->n &&
	       f->len == chunk_len(total, f->offset / SD_CHUNK);
}

void wake(struct sd_context *ctx)
{
	uint64_t one = 1;

	if (write(ctx->agent->wakefd, &one, sizeof(one)) < 0 && errno != EAGAIN)
		dlog("wake: %s", strerror(errno));
}

int agent_watch(struct sd_context *ctx, int fd, bool add)
{
	struct epoll_event ev = { .events = EPOLLIN, .data.fd = fd };

	return epoll_ctl(ctx->agent->epfd, add ? EPOLL_CTL_ADD : EPOLL_CTL_DEL, fd, &ev);
}

static void tx_push(struct sd_agent *ag, struct sd_tx *t)
{
	t->next = NULL;
	*ag->tx_tail = t;
	ag->tx_tail = &t->next;
}

static void tx_free(struct sd_tx *t)
{
	chunks_free(t->chunks);
	free(t);
}

static void rxw_free(struct sd_rxw *w)
{
	chunks_free(w->chunks);
	free(w);
}

/* Under ctx->lock. */
void tx_append(struct sd_context *ctx, struct sd_op *op)
{
	struct sd_agent *ag = ctx->agent;

	while (op) {
		struct sd_op *next = op->next;
		struct sd_tx *t = xcalloc(1, sizeof(*t));

		op->next = NULL;
		op->id = ++ag->next_op_id;
		dev_event("\"ev\":\"accept\",\"dev\":%d,\"qpn\":%u,\"op\":%llu,\"kind\":\"%s\"", ctx->device->index,
			  op->qp->ex.qp_base.qp_num, (unsigned long long)op->id,
			  op->kind == SD_OP_SEND ? "send" : op->kind == SD_OP_WRITE ? "write" : "read");
		if (op->has_ah)
			trace("post %d:%u %d:%u %llu %s %llu %d", ctx->device->index, op->qp->ex.qp_base.qp_num,
			      op->dst_dev, op->dst_qpn, (unsigned long long)op->id,
			      op->kind == SD_OP_SEND ? "send" : op->kind == SD_OP_WRITE ? "write" : "read",
			      op->kind == SD_OP_WRITE && op->len ? (unsigned long long)((op->len + SD_CHUNK - 1) / SD_CHUNK) : 1ull,
			      op->has_imm);
		t->kind = SD_TX_OP;
		t->from = op->qp;
		t->op = op;
		tx_push(ag, t);
		op = next;
	}
}

/* The event of op's end (SRDSIM_DEVICE_EVENTS): with its completion (why NULL), or dropped without one, for why. */
static void op_end(const struct sd_op *op, const char *why, enum sd_status st)
{
	int dev = sd_ctx(op->qp->ex.qp_base.context)->device->index;

	if (why)
		dev_event("\"ev\":\"end\",\"dev\":%d,\"qpn\":%u,\"op\":%llu,\"how\":\"dropped\",\"why\":\"%s\"", dev,
			  op->qp->ex.qp_base.qp_num, (unsigned long long)op->id, why);
	else
		dev_event("\"ev\":\"end\",\"dev\":%d,\"qpn\":%u,\"op\":%llu,\"how\":\"completed\",\"st\":%d", dev,
			  op->qp->ex.qp_base.qp_num, (unsigned long long)op->id, (int)st);
}

static void complete_op(struct sd_op *op, enum sd_status st)
{
	struct sd_cqe e = {
		.wr_id = op->wr_id,
		.status = to_ibv_status(st),
		.vendor_err = st,
		/* as libefa: only a write reads as a write; a read reads as a send */
		.opcode = op->kind == SD_OP_WRITE ? IBV_WC_RDMA_WRITE : IBV_WC_SEND,
		.qp_num = op->qp->ex.qp_base.qp_num,
		.slid = 0xffff,
	};

	if (op->orphaned) {
		op_end(op, "qp destroyed", st);
		free_op(op);
		return;
	}
	/* traced only once the provider can read it: an overrun CQ loses the completion, and the trace with it */
	if (cq_push(op->qp->ex.qp_base.send_cq, &e)) {
		op_end(op, NULL, st);
		if (op->has_ah)
			trace("tx %d:%u %d:%u %llu %d", sd_ctx(op->qp->ex.qp_base.context)->device->index,
			      op->qp->ex.qp_base.qp_num, op->dst_dev, op->dst_qpn, (unsigned long long)op->id, st);
	} else {
		op_end(op, "send CQ overrun", st);
	}
	op->qp->sq_outstanding--;
	free_op(op);
}

static int send_frame(struct sd_qp *from, int dev, uint32_t dst_qpn, struct sd_frame *f, size_t size);
static void frame_init(struct sd_frame *f, struct sd_context *ctx, struct sd_qp *from, uint8_t type,
		       uint32_t dst_qpn, uint64_t op_id);
static ssize_t recv_frame(int fd, void *buf, size_t len);
static void handle(struct sd_context *ctx, struct sd_qp *qp, struct sd_frame *f, size_t size);
static int pump_reply(struct sd_context *ctx, struct sd_tx *t);
static void ack_event(struct sd_context *ctx, struct sd_qp *from, uint32_t src_dev, uint32_t src_qpn, uint64_t op_id,
		      int st, bool deferred);
static int pump_op(struct sd_context *ctx, struct sd_op *op);

/* The operations a QP being destroyed has refused, so that each requester is told once. */
struct sd_refused {
	struct { uint32_t dev, qpn; uint64_t op_id; } *ops;
	size_t n, cap;
};

/* Under ctx->lock: tells the requester of req that qp is gone, once per operation. */
static void refuse(struct sd_context *ctx, struct sd_qp *qp, const struct sd_frame *req, struct sd_refused *r)
{
	struct sd_frame f;

	for (size_t i = 0; i < r->n; i++)
		if (r->ops[i].dev == req->src_dev && r->ops[i].qpn == req->src_qpn && r->ops[i].op_id == req->op_id)
			return;
	if (r->n == r->cap) {
		r->cap = r->cap ? 2 * r->cap : 16;
		r->ops = realloc(r->ops, r->cap * sizeof(*r->ops));
		if (!r->ops)
			abort();
	}
	r->ops[r->n].dev = req->src_dev;
	r->ops[r->n].qpn = req->src_qpn;
	r->ops[r->n].op_id = req->op_id;
	r->n++;
	if (req->type != SD_F_READ_REQ)
		trace("ack %u:%u %d:%u %llu %d", req->src_dev, req->src_qpn, ctx->device->index, qp->ex.qp_base.qp_num,
		      (unsigned long long)req->op_id, SD_ST_REMOTE_BAD_DEST_QPN);
	/* a read is answered as a read, with no data; anything else with an acknowledgement */
	frame_init(&f, ctx, qp, req->type == SD_F_READ_REQ ? SD_F_READ_RESP : SD_F_ACK, req->src_qpn, req->op_id);
	f.status = SD_ST_REMOTE_BAD_DEST_QPN;
	/* best effort, as a dropped packet: a requester whose socket is full or gone learns nothing more */
	(void)send_frame(qp, (int)req->src_dev, req->src_qpn, &f, sizeof(f));
}

/*
 * Under ctx->lock: drop everything queued for, waiting on, or arriving at qp, which is going away, and refuse
 * what is held at it for want of a receive.
 */
#ifdef SD_TEST_ACK_QUEUED_AT_DESTROY
unsigned sd_agent_unsent(struct sd_context *ctx, struct sd_qp *qp)
{
	unsigned n = 0;

	for (struct sd_tx *x = ctx->agent->tx; x; x = x->next)
		n += x->from == qp && x->kind == SD_TX_OP && x->op;
	return n;
}

#endif
void tx_forget_qp(struct sd_context *ctx, struct sd_qp *qp)
{
	struct sd_agent *ag = ctx->agent;
	struct sd_tx **t = &ag->tx;
	struct sd_op **o = &ag->inflight;
	struct sd_rxw **w = &ag->rxw;
	ssize_t got;

	unsigned queued = 0;
	uint32_t outstanding = qp->sq_outstanding;	/* each completion takes one off */

	/*
	 * The destroy's event is logged once the frames that had already reached the QP's socket are handled
	 * (below): the device takes a packet as it arrives, so an acknowledgement that arrived before the destroy
	 * completes its operation before the destroy, as on real EFA, and the log says so (tools/device_monitor.py
	 * rule 3). Its two witnesses: "queued", the QP's ops that had not left the device, counted before
	 * anything is handled; "drained", the ops those frames completed (the QP's sq_outstanding before less after).
	 */
	for (struct sd_tx *x = ag->tx; x; x = x->next)
		queued += x->from == qp && x->kind == SD_TX_OP && x->op;
#ifdef SD_MUTATION_DESTROY_MARK_FIRST
	/* Wrong on purpose, for ci/device_monitor.sh's control: the destroy is logged before the frames that
	 * reached the socket earlier are handled, as the stand-in did before #117 was settled. */
	dev_event("\"ev\":\"destroy\",\"dev\":%d,\"qpn\":%u,\"queued\":%u", ctx->device->index,
		  qp->ex.qp_base.qp_num, queued);
	(void)outstanding;
#endif

	/*
	 * Frames already queued on the socket had reached the device, which takes a packet as it arrives: they
	 * are handled as the agent would have, and the answers they make are sent now, while the socket is open.
	 */
	while ((got = recv_frame(qp->fd, ag->buf, sizeof(ag->buf))) >= 0)
		if (got > 0)
			handle(ctx, qp, (struct sd_frame *)ag->buf, (size_t)got);
#ifndef SD_MUTATION_DESTROY_MARK_FIRST
	dev_event("\"ev\":\"destroy\",\"dev\":%d,\"qpn\":%u,\"queued\":%u,\"drained\":%u", ctx->device->index,
		  qp->ex.qp_base.qp_num, queued, outstanding - qp->sq_outstanding);
#endif
	for (struct sd_tx *x = ag->tx; x; x = x->next)
		if (x->from == qp && x->kind != SD_TX_OP)
			while (pump_reply(ctx, x) == SD_MORE)
				;
	/*
	 * A WR posted to qp before the destroy has been handed to the device, which puts it on the wire within
	 * microseconds of the doorbell; what the destroy takes away is its completion, not its packets. The
	 * stand-in's agent sends later than that, so a QP destroyed right after a post would otherwise lose
	 * packets a real device had already sent: a peer then waits for a control message that never comes. Each
	 * queued op is sent on now, and ends without a completion. A destination that is full stops it, as a
	 * peer that has gone away stops a real device's sender.
	 */
	{
		/* A full destination is waited for, as a real sender retransmits until the peer takes the packet,
		 * but not for ever: a peer that has stopped reading would otherwise hold this destroy. */
		struct timespec start, now;
		bool gave_up = false;

		clock_gettime(CLOCK_MONOTONIC, &start);
#ifdef SD_MUTATION_DROP_ON_DESTROY
		/* Wrong on purpose, for ci/device_monitor.sh's control: the ops still queued are thrown away, unsent
		 * and unaccounted for, as the stand-in did before it sent them on at a destroy. */
		for (struct sd_tx *x = ag->tx; x; x = x->next)
			if (x->from == qp && x->kind == SD_TX_OP && x->op) {
				free_op(x->op);
				x->op = NULL;
			}
#endif
		for (struct sd_tx *x = ag->tx; x; x = x->next)
			if (x->from == qp && x->kind == SD_TX_OP && x->op) {
				int r;

				x->op->orphaned = true;
				while (!gave_up && (r = pump_op(ctx, x->op)) != 0) {
					if (r != EAGAIN)
						continue;
					clock_gettime(CLOCK_MONOTONIC, &now);
					if ((now.tv_sec - start.tv_sec) * 1000 + (now.tv_nsec - start.tv_nsec) / 1000000 >=
					    SD_ORPHAN_SEND_MS) {
						gave_up = true;
						trace("orphan-stop %d:%u %d:%u %llu", ctx->device->index,
						      qp->ex.qp_base.qp_num, x->op->dst_dev, x->op->dst_qpn,
						      (unsigned long long)x->op->id);
						break;
					}
					usleep(50);
				}
				if (!gave_up)
					x->op = NULL;	/* out, and now in inflight (dropped below), or ended */
			}
	}
	while (*t) {
		if ((*t)->from == qp) {
			struct sd_tx *x = *t;

			*t = x->next;
			if (x->op) {
				/* an op a full destination kept from going out before the destroy gave up on it */
				op_end(x->op, "qp destroyed before it was sent", SD_ST_OK);
				free_op(x->op);
			}
			tx_free(x);
		} else {
			t = &(*t)->next;
		}
	}
	ag->tx_tail = &ag->tx;
	while (*ag->tx_tail)
		ag->tx_tail = &(*ag->tx_tail)->next;
	/*
	 * What the requesters of qp are still owed an answer for. A real device's sender retransmits a packet until
	 * the target acknowledges it, or retries one the target turned away for want of a receive (an RNR retry
	 * without limit); once the QP is gone, its next attempt finds no QP of that number, and the operation ends
	 * with that error. The stand-in's frames are not retransmitted, so each requester is told now, through
	 * this QP's socket while it is still open: for a frame held for want of a receive, and for a write whose
	 * first chunks have arrived. The caller has already removed the QP's name, so nothing more can arrive.
	 */
	{
		struct sd_refused refused = { 0 };

		while (qp->held) {
			struct sd_held *h = qp->held;

			qp->held = h->next;
			refuse(ctx, qp, (const struct sd_frame *)h->frame, &refused);
			free(h);
		}
		qp->held_tail = &qp->held;
		for (struct sd_rxw *x = ag->rxw; x; x = x->next)
			if (x->dst_qpn == qp->ex.qp_base.qp_num) {
				struct sd_frame req = { .type = SD_F_WRITE, .src_dev = x->src_dev, .src_qpn = x->src_qpn,
							.op_id = x->op_id };

				refuse(ctx, qp, &req, &refused);
			}
		free(refused.ops);
	}
	while (*o) {
		if ((*o)->qp == qp) {
			struct sd_op *x = *o;

			*o = x->next;
			op_end(x, "qp destroyed", SD_ST_OK);
			free_op(x);
		} else {
			o = &(*o)->next;
		}
	}
	/* a later QP of the same number must not finish a write that began at this one */
	while (*w) {
		if ((*w)->dst_qpn == qp->ex.qp_base.qp_num) {
			struct sd_rxw *x = *w;

			*w = x->next;
			rxw_free(x);
		} else {
			w = &(*w)->next;
		}
	}
}

/*
 * Under ctx->lock: the host address of [addr, addr + len) under key, or NULL unless key names an MR of pd that
 * allows access (0 for a local read, which every MR allows) and holds the whole range. addr is in the MR's
 * IOVA space, which is its host address unless it was registered with a different IOVA. The checks
 * subtract rather than add, so no address or length wraps past them.
 */
static unsigned char *mr_range_of(struct sd_context *ctx, struct ibv_pd *pd, uint32_t key, uint64_t addr,
				  uint64_t len, int access, bool *gpu)
{
	struct sd_mr *m = sd_mr_find(ctx, key);

	if (!m || m->ibv_mr.pd != pd || (m->access & access) != access || addr < m->iova ||
	    len > m->ibv_mr.length || addr - m->iova > m->ibv_mr.length - len)
		return NULL;
	if (gpu)
		*gpu = m->gpu_pinned;
	return m->host + (addr - m->iova);
}

static unsigned char *mr_range(struct sd_context *ctx, struct ibv_pd *pd, uint32_t key, uint64_t addr,
			       uint64_t len, int access)
{
	return mr_range_of(ctx, pd, key, addr, len, access, NULL);
}

/*
 * Under ctx->lock: counts n payload bytes moved out of or into GPU memory, so a run can show that the
 * device, not a host staging copy, moved them. Under SD_MUTATION_CORRUPT_GPU_WRITES (built wrong on purpose,
 * for the GPU data control) every placement into GPU memory has its first byte changed, so a test that
 * checks what it received in GPU memory must fail.
 */
static void gpu_moved(struct sd_context *ctx, bool gpu, bool into, unsigned char *at, uint64_t n)
{
	if (!gpu || !n)
		return;
	if (into)
		ctx->agent->gpu_in += n;
	else
		ctx->agent->gpu_out += n;
#ifdef SD_MUTATION_CORRUPT_GPU_WRITES
	if (into)
		at[0] ^= 0x5a;
#else
	(void)at;
#endif
}

/* Under ctx->lock: whether every SGE lies inside an MR of pd that allows access. */
static bool sges_valid(struct sd_context *ctx, struct ibv_pd *pd, const struct ibv_sge *sge, int n, int access)
{
	int i;

	for (i = 0; i < n; i++)
		if (!mr_range(ctx, pd, sge[i].lkey, sge[i].addr, sge[i].length, access))
			return false;
	return true;
}

/*
 * Under ctx->lock: copies len bytes at offset off of the buffer an SGE list of pd describes, into the SGEs
 * (which then need local write access) or out of them. Copies nothing and returns false when an SGE does not
 * lie inside an MR that allows it, as one deregistered since the WR was posted no longer does.
 */
static bool sge_copy(struct sd_context *ctx, struct ibv_pd *pd, const struct ibv_sge *sge, int n, uint64_t off,
		     void *buf, uint64_t len, bool into_sges)
{
	int access = into_sges ? IBV_ACCESS_LOCAL_WRITE : 0;
	unsigned char *b = buf;
	int i;

	if (!sges_valid(ctx, pd, sge, n, access))
		return false;
	for (i = 0; i < n && len; i++) {
		uint64_t l = sge[i].length, k;
		unsigned char *host;
		bool gpu = false;

		if (off >= l) {
			off -= l;
			continue;
		}
		k = l - off < len ? l - off : len;
		host = mr_range_of(ctx, pd, sge[i].lkey, sge[i].addr + off, k, access, &gpu);
		if (into_sges)
			memcpy(host, b, k);
		else
			memcpy(b, host, k);
		gpu_moved(ctx, gpu, into_sges, host, k);
		b += k;
		len -= k;
		off = 0;
	}
	return true;
}

/* Sends one frame from qp's socket; 0, EAGAIN, or the status the op ends with. */
static int send_frame(struct sd_qp *from, int dev, uint32_t dst_qpn, struct sd_frame *f, size_t size)
{
	struct sockaddr_un a;
	socklen_t alen = qp_name(dev, dst_qpn, &a);

	int err;

	if (sendto(from->fd, f, size, 0, (struct sockaddr *)&a, alen) == (ssize_t)size)
		return 0;
	err = errno;	/* before logging, which may change it */
	if (err == EAGAIN || err == EWOULDBLOCK || err == ENOBUFS)
		return EAGAIN;
	dlog("qpn %u -> %d/%u: %s", from->ex.qp_base.qp_num, dev, dst_qpn, strerror(err));
	/* assumed: no QP of that number answers */
	return err == ECONNREFUSED || err == ENOENT ? SD_ST_REMOTE_BAD_DEST_QPN : SD_ST_LOCAL_UNREACH_REMOTE;
}

/* Whether dev/qpn/qkey has answered a message of qp with RNR; then its next one is held SD_RNR_HOLD_US only. */
static bool rnr_answered(const struct sd_qp *qp, int dev, uint32_t qpn, uint32_t qkey)
{
	for (size_t i = 0; i < qp->n_rnr_answered; i++)
		if (qp->rnr_answered[i].dev == dev && qp->rnr_answered[i].qpn == qpn && qp->rnr_answered[i].qkey == qkey)
			return true;
	return false;
}

/* Under ctx->lock: records that dev/qpn/qkey answered a message of qp with RNR. Without memory it is not
 * recorded, and that destination's next RNR takes SD_RNR_FIRST_HOLD_US again. */
static void note_rnr_answer(struct sd_qp *qp, int dev, uint32_t qpn, uint32_t qkey)
{
	struct sd_dest *d;

	if (rnr_answered(qp, dev, qpn, qkey))
		return;
	d = realloc(qp->rnr_answered, (qp->n_rnr_answered + 1) * sizeof(*d));
	if (!d)
		return;
	qp->rnr_answered = d;
	d[qp->n_rnr_answered++] = (struct sd_dest){ .dev = dev, .qpn = qpn, .qkey = qkey };
}

static void frame_init(struct sd_frame *f, struct sd_context *ctx, struct sd_qp *from, uint8_t type,
		       uint32_t dst_qpn, uint64_t op_id)
{
	memset(f, 0, sizeof(*f));
	f->magic = SD_MAGIC;
	f->type = type;
	f->src_dev = (uint32_t)ctx->device->index;
	f->src_qpn = from->ex.qp_base.qp_num;
	f->dst_qpn = dst_qpn;
	f->op_id = op_id;
	if (from->rnr_retry != SD_RNR_RETRY_INFINITE)
		f->flags |= SD_FF_RNR_LIMITED;
}


/*
 * Under ctx->lock: sends the next frame of an op. SD_MORE when frames remain, 0 when its frames are all
 * out (the op then waits in inflight for its answer, or has completed with an error), EAGAIN when the
 * destination is full.
 */
static int pump_op(struct sd_context *ctx, struct sd_op *op)
{
	struct sd_agent *ag = ctx->agent;
	struct sd_frame *f = (struct sd_frame *)ag->buf;
	struct ibv_pd *pd = op->qp->ex.qp_base.pd;
	uint64_t chunk = 0, off = 0, n = 0;
	int dev, st;

	if (!op->checked) {
		op->checked = true;
		if (!op->has_ah) {
			complete_op(op, SD_ST_LOCAL_INVALID_AH);
			return 0;
		}
		if ((op->kind == SD_OP_SEND && op->len > SD_PORT_MAX_MSG_SZ) ||
		    (op->kind != SD_OP_SEND && op->len > SD_EFA_MAX_RDMA_SIZE)) {
			complete_op(op, SD_ST_LOCAL_BAD_LENGTH);
			return 0;
		}
		/* a read's SGEs are where its answer lands */
		if (!op->inline_data &&
		    !sges_valid(ctx, pd, op->sge, op->nsge, op->kind == SD_OP_READ ? IBV_ACCESS_LOCAL_WRITE : 0)) {
			complete_op(op, SD_ST_LOCAL_INVALID_LKEY);
			return 0;
		}
		if (op->kind == SD_OP_WRITE)
			op->out = chunks_new(op->len);
		else if (op->kind == SD_OP_READ)
			op->in = chunks_new(op->len);
	}
	dev = op->dst_dev;
	switch (op->kind) {
	case SD_OP_SEND:
		frame_init(f, ctx, op->qp, SD_F_SEND, op->dst_qpn, op->id);
		n = op->len;
		break;
	case SD_OP_WRITE:
		frame_init(f, ctx, op->qp, SD_F_WRITE, op->dst_qpn, op->id);
		chunk = chunk_pick(ag, op->out);
		off = chunk * SD_CHUNK;
		n = chunk_len(op->len, chunk);
		break;
	case SD_OP_READ:
		frame_init(f, ctx, op->qp, SD_F_READ_REQ, op->dst_qpn, op->id);
		break;
	}
	f->qkey = op->qkey;
	if ((f->flags & SD_FF_RNR_LIMITED) && !rnr_answered(op->qp, dev, op->dst_qpn, op->qkey))
		f->flags |= SD_FF_RNR_FIRST;
	f->rkey = op->rkey;
	f->raddr = op->raddr + off;
	f->total = op->len;
	f->offset = off;
	f->len = (uint32_t)n;
	if (op->has_imm) {
		f->flags |= SD_FF_IMM;
		f->imm = op->imm;
	}
	/* The sender's memory is read now, when the frame leaves, not when the WR was posted. */
	if (op->inline_data) {
		memcpy(f->data, op->inline_data + off, n);
	} else if (op->kind != SD_OP_READ && !sge_copy(ctx, pd, op->sge, op->nsge, off, f->data, n, false)) {
		complete_op(op, SD_ST_LOCAL_INVALID_LKEY);
		return 0;
	}
	st = send_frame(op->qp, dev, op->dst_qpn, f, sizeof(*f) + n);
	if (st == EAGAIN)
		return EAGAIN;
	if (st) {
		complete_op(op, (enum sd_status)st);
		return 0;
	}
	if (op->kind == SD_OP_WRITE) {
		chunk_sent(op->out);
		if (op->out->left)
			return SD_MORE;
	}
	op->sent = true;
	op->next = ag->inflight;
	ag->inflight = op;
	return 0;
}

static int pump_reply(struct sd_context *ctx, struct sd_tx *t)
{
	struct sd_agent *ag = ctx->agent;
	struct sd_frame *f = (struct sd_frame *)ag->buf;
	uint64_t chunk = 0, off = 0, n = 0;
	int st;

	frame_init(f, ctx, t->from, t->kind == SD_TX_ACK ? SD_F_ACK : SD_F_READ_RESP, t->dst_qpn, t->op_id);
	if (t->kind == SD_TX_RESP && !t->status) {
		unsigned char *src;
		bool gpu = false;

		chunk = chunk_pick(ag, t->chunks);
		off = chunk * SD_CHUNK;
		n = chunk_len(t->total, chunk);
		/* The target's memory is read now, through the key, so memory deregistered since the request ends
		 * the read with an error instead of being read after it was freed. */
		src = mr_range_of(ctx, t->from->ex.qp_base.pd, t->rkey, t->raddr + off, n, IBV_ACCESS_REMOTE_READ, &gpu);
		if (src) {
			memcpy(f->data, src, n);
			gpu_moved(ctx, gpu, false, src, n);
		} else {
			t->status = SD_ST_REMOTE_BAD_ADDRESS;
			off = n = 0;
		}
	}
	f->status = t->status;
	f->total = t->total;
	f->offset = off;
	f->len = (uint32_t)n;
	st = send_frame(t->from, t->dev, t->dst_qpn, f, sizeof(*f) + n);
	if (st == EAGAIN)
		return EAGAIN;
	if (t->kind == SD_TX_ACK)
		ack_event(ctx, t->from, (uint32_t)t->dev, t->dst_qpn, t->op_id, t->status, false);
	if (st)
		return 0;	/* the requester is gone; nothing waits for this answer */
	if (t->kind == SD_TX_RESP && !t->status) {
		chunk_sent(t->chunks);
		if (t->chunks->left)
			return SD_MORE;
	}
	return 0;
}

/*
 * Which queued item sends its next frame. SRD delivers neither messages nor the packets of one RDMA
 * operation in the order they were posted (EFA-MSG-002, EFA-RMA-001), so under SRDSIM_MODE=srd, the
 * default, it is drawn at random from the first SD_REORDER_WINDOW items, seeded by SRDSIM_SEED; under
 * SRDSIM_MODE=inorder it is always the first. Which chunk of an item goes is drawn the same way (chunk_pick()).
 */
static unsigned int pick(struct sd_agent *ag)
{
	unsigned int n = 0;
	struct sd_tx *t;

	if (!ag->reorder)
		return 0;
	for (t = ag->tx; t && n < SD_REORDER_WINDOW; t = t->next)
		n++;
	return (unsigned int)(rng_next(ag) % n);
}

/*
 * Whether a frame of t overtakes an operation posted earlier on the same QP to the same
 * destination: a message reordered in the sense SRD allows, as opposed to one passing an acknowledgement or
 * another flow's work. This is what SRDSIM_DEVICE_STATS counts as reordered.
 */
static bool overtook(struct sd_agent *ag, const struct sd_tx *t)
{
	struct sd_tx *e;

	for (e = ag->tx; e && e != t; e = e->next)
		if (e->kind == SD_TX_OP && e->from == t->from && e->op->dst_dev == t->op->dst_dev &&
		    e->op->dst_qpn == t->op->dst_qpn)
			return true;
	return false;
}

/* Under ctx->lock: sends queued frames until a destination is full. Whether it stopped early. */
static bool pump(struct sd_context *ctx)
{
	struct sd_agent *ag = ctx->agent;

	while (ag->tx) {
		unsigned int k = pick(ag);
		struct sd_tx **p = &ag->tx, *t;
		bool over;
		int r;

		while (k--)
			p = &(*p)->next;
		t = *p;
		/* asked before sending: an op that completes on this frame is freed by it */
		over = t->kind == SD_TX_OP && overtook(ag, t);
		r = t->kind == SD_TX_OP ? pump_op(ctx, t->op) : pump_reply(ctx, t);
		if (r == EAGAIN)
			return true;
		ag->frames++;
		ag->reordered += over;
		if (r == SD_MORE)
			continue;
		*p = t->next;
		if (ag->tx_tail == &t->next)
			ag->tx_tail = p;
		tx_free(t);
	}
	return false;
}

/*
 * The event of an acknowledgement of req leaving from, or, deferred, queued because its destination is full. st is
 * the device status it carries, written only when it is not 0: an RNR answer is an acknowledgement too, but says
 * the operation was not placed.
 */
static void ack_event(struct sd_context *ctx, struct sd_qp *from, uint32_t src_dev, uint32_t src_qpn, uint64_t op_id,
		      int st, bool deferred)
{
	char status[24] = "";

	if (st)
		snprintf(status, sizeof(status), ",\"st\":%d", st);
	dev_event("\"ev\":\"ack\",\"dev\":%d,\"qpn\":%u,\"from\":\"%u:%u\",\"op\":%llu%s%s", ctx->device->index,
		  from->ex.qp_base.qp_num, src_dev, src_qpn, (unsigned long long)op_id, status,
		  deferred ? ",\"deferred\":true" : "");
}

static void trace_ack(struct sd_context *ctx, struct sd_qp *from, const struct sd_frame *req, enum sd_status st)
{
	trace("ack %u:%u %d:%u %llu %d", req->src_dev, req->src_qpn, ctx->device->index, from->ex.qp_base.qp_num,
	      (unsigned long long)req->op_id, st);
}

/* Queues an answer to req, as reply() does, without tracing it. */
static void queue_answer(struct sd_context *ctx, struct sd_qp *from, const struct sd_frame *req,
			 enum sd_tx_kind kind, enum sd_status st)
{
	struct sd_tx *t = xcalloc(1, sizeof(*t));

	t->kind = kind;
	t->from = from;
	t->dev = (int)req->src_dev;
	t->dst_qpn = req->src_qpn;
	t->op_id = req->op_id;
	t->status = (uint16_t)st;
	if (kind == SD_TX_RESP && !st) {
		t->rkey = req->rkey;
		t->raddr = req->raddr;
		t->total = req->total;
		t->chunks = chunks_new(req->total);
	}
	tx_push(ctx->agent, t);
}

/* Queues an answer to req: an acknowledgement, or for a read that may go ahead, the memory it names. */
static void reply(struct sd_context *ctx, struct sd_qp *from, const struct sd_frame *req, enum sd_tx_kind kind,
		  enum sd_status st)
{
	if (kind == SD_TX_ACK)
		trace_ack(ctx, from, req, st);
	queue_answer(ctx, from, req, kind, st);
}

/*
 * Acknowledges req at once, where reply() queues the acknowledgement for the end of the agent's turn. A device
 * acknowledges a packet as it places it, whatever the host is doing; the delivery paths call this before they
 * push the receive's completion, because pushing it can wake a thread of the process, which then runs in
 * place of this one, and an acknowledgement queued behind it waits for as long as that thread keeps the CPU.
 * A requester whose QP goes away in that time never gets its completion. f is a frame of its own, as req is
 * usually the agent's receive buffer. A destination that is full gets the acknowledgement queued as before.
 */
static void ack_now(struct sd_context *ctx, struct sd_qp *from, const struct sd_frame *req, enum sd_status st)
{
	struct sd_frame f;
	int r;

#ifdef SD_MUTATION_ACK_AFTER_COMPLETION
	/* Wrong on purpose, for ci/device_ack.sh's control: the acknowledgement is queued, as before this function,
	 * and goes only once the agent's turn ends, after the receive's completion. */
	reply(ctx, from, req, SD_TX_ACK, st);
	return;
#endif
	/* traced before it is sent, as the requester traces its completion as soon as it has the frame */
	trace_ack(ctx, from, req, st);
	frame_init(&f, ctx, from, SD_F_ACK, req->src_qpn, req->op_id);
	f.status = (uint16_t)st;
	r = send_frame(from, (int)req->src_dev, req->src_qpn, &f, sizeof(f));
	ack_event(ctx, from, req->src_dev, req->src_qpn, req->op_id, st, r == EAGAIN);
	if (r == EAGAIN)
		queue_answer(ctx, from, req, SD_TX_ACK, st);
	else if (!r)
		ctx->agent->frames++;
}

#define SD_FF_WRITE_DONE 2u	/* on a held frame: the write has landed and waits for a receive */

/*
 * The op on qp that an answer f is for: the same op id, from the QP the op went to, and the kind of answer the
 * op takes (a read's data, or an acknowledgement for anything else). Anything else is not an answer to it.
 */
static struct sd_op *inflight_take(struct sd_agent *ag, struct sd_qp *qp, const struct sd_frame *f)
{
	struct sd_op **p;

	for (p = &ag->inflight; *p; p = &(*p)->next) {
		struct sd_op *op = *p;

		if (op->qp == qp && op->id == f->op_id && (uint32_t)op->dst_dev == f->src_dev &&
		    op->dst_qpn == f->src_qpn && (op->kind == SD_OP_READ) == (f->type == SD_F_READ_RESP)) {
			*p = op->next;
			op->next = NULL;
			return op;
		}
	}
	return NULL;
}

static struct sd_recv *rq_pop(struct sd_qp *qp)
{
	struct sd_recv *r = qp->rq;

	if (r) {
		qp->rq = r->next;
		if (!qp->rq)
			qp->rq_tail = &qp->rq;
		qp->rq_count--;
	}
	return r;
}

static bool recv_cqe(struct sd_context *ctx, struct sd_qp *qp, const struct sd_frame *f, uint64_t wr_id,
		     enum sd_status st, enum ibv_wc_opcode opcode, uint32_t len, bool unsolicited)
{
	struct sd_cqe e = {
		.wr_id = wr_id,
		.status = to_ibv_status(st),
		.vendor_err = st,
		.opcode = opcode,
		.byte_len = len,
		.has_imm = f->flags & SD_FF_IMM,
		.imm = f->imm,
		.unsolicited = unsolicited,
		.qp_num = qp->ex.qp_base.qp_num,
		.src_qp = f->src_qpn,
	};

#ifdef SD_TEST_SLOW_RECEIVE_COMPLETION
	/* For ci/device_ack.sh only: pushing the completion takes SD_TEST_SLOW_RECEIVE_COMPLETION ms, as it does
	 * when the push wakes a thread of the process that then keeps the CPU from the agent. */
	usleep(SD_TEST_SLOW_RECEIVE_COMPLETION * 1000);
#endif
	sd_gid_of((int)f->src_dev, &e.sgid);
	e.slid = sd_ahn_of(ctx, qp->ex.qp_base.pd, &e.sgid);
	if (!cq_push(qp->ex.qp_base.recv_cq, &e))
		return false;
	dev_event("\"ev\":\"visible\",\"dev\":%d,\"qpn\":%u,\"from\":\"%u:%u\",\"op\":%llu", ctx->device->index,
		  qp->ex.qp_base.qp_num, f->src_dev, f->src_qpn, (unsigned long long)f->op_id);
	return true;
}

static void deliver_send(struct sd_context *ctx, struct sd_qp *qp, const struct sd_frame *f, struct sd_recv *r)
{
	uint64_t cap = 0;
	int i;

	for (i = 0; i < r->nsge; i++)
		cap += r->sge[i].length;
	if (f->len > cap) {
		ack_now(ctx, qp, f, SD_ST_REMOTE_BAD_LENGTH);
		recv_cqe(ctx, qp, f, r->wr_id, SD_ST_LOCAL_BAD_LENGTH, IBV_WC_RECV, f->len, false);
	} else if (!sge_copy(ctx, qp->ex.qp_base.pd, r->sge, r->nsge, 0, (void *)f->data, f->len, true)) {
		ack_now(ctx, qp, f, SD_ST_REMOTE_ABORT);	/* assumed */
		recv_cqe(ctx, qp, f, r->wr_id, SD_ST_LOCAL_INVALID_LKEY, IBV_WC_RECV, f->len, false);
	} else {
		trace("match %u:%u %d:%u %llu", f->src_dev, f->src_qpn, ctx->device->index, qp->ex.qp_base.qp_num,
		      (unsigned long long)f->op_id);
		ack_now(ctx, qp, f, SD_ST_OK);
		recv_cqe(ctx, qp, f, r->wr_id, SD_ST_OK, IBV_WC_RECV, f->len, false);
	}
	free(r);
}

static void deliver_write_imm(struct sd_context *ctx, struct sd_qp *qp, const struct sd_frame *f, struct sd_recv *r)
{
	ack_now(ctx, qp, f, SD_ST_OK);
	if (recv_cqe(ctx, qp, f, r ? r->wr_id : 0, SD_ST_OK, IBV_WC_RECV_RDMA_WITH_IMM, (uint32_t)f->total, !r))
		trace("rx %u:%u %d:%u %llu", f->src_dev, f->src_qpn, ctx->device->index, qp->ex.qp_base.qp_num,
		      (unsigned long long)f->op_id);
	free(r);
}

static struct sd_held *hold(struct sd_qp *qp, const struct sd_frame *f, size_t size, uint8_t extra_flags)
{
	struct sd_held *h = xcalloc(1, sizeof(*h) + size);

	h->next = NULL;
	h->size = size;
	memcpy(h->frame, f, size);
	((struct sd_frame *)h->frame)->flags |= extra_flags;
	*qp->held_tail = h;
	qp->held_tail = &h->next;
	return h;
}

static uint64_t mono_ns(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

/*
 * A send or a write with immediate data that finds no receive is held until one is posted. A requester whose
 * rnr_retry is limited is answered with RNR if none is posted within SD_RNR_HOLD_US, or SD_RNR_FIRST_HOLD_US until
 * this QP has answered that requester with RNR once, and resends it itself. Under
 * SRDSIM_MODE=inorder nothing is answered with RNR: the resend would arrive after later messages, and that mode is
 * the device that never changes the order.
 */
static void no_receive(struct sd_qp *qp, const struct sd_frame *f, size_t size, uint8_t extra_flags)
{
	struct sd_held *h = hold(qp, f, size, extra_flags);

#ifndef SD_MUTATION_RNR_HOLD
	if ((f->flags & SD_FF_RNR_LIMITED) && sd_ctx(qp->ex.qp_base.context)->agent->reorder)
		h->rnr_at_ns = mono_ns() +
			       ((f->flags & SD_FF_RNR_FIRST) ? SD_RNR_FIRST_HOLD_US : SD_RNR_HOLD_US) * 1000ull;
#else
	(void)h;
#endif
}

/* Under ctx->lock: answers with RNR the held frames whose time is up, and arms the timer for the next. */
static void expire_held(struct sd_context *ctx)
{
	uint64_t now = mono_ns(), next = 0;
	struct sd_qp *qp;

	for (qp = ctx->qps; qp; qp = qp->next) {
		struct sd_held **p = &qp->held;

		while (*p) {
			struct sd_held *h = *p;

			if (!h->rnr_at_ns || h->rnr_at_ns > now) {
				if (h->rnr_at_ns && (!next || h->rnr_at_ns < next))
					next = h->rnr_at_ns;
				p = &h->next;
				continue;
			}
			*p = h->next;
			ctx->agent->rnr++;
			reply(ctx, qp, (const struct sd_frame *)h->frame, SD_TX_ACK, SD_ST_REMOTE_RNR);
			free(h);
		}
		qp->held_tail = p;
	}
	{
		struct itimerspec at = { { 0, 0 }, { (time_t)(next / 1000000000u), (long)(next % 1000000000u) } };

		/* next is 0 when nothing is held with a limit, which disarms the timer */
		if (timerfd_settime(ctx->agent->rnr_timer, TFD_TIMER_ABSTIME, &at, NULL))
			dlog("rnr timer: %s", strerror(errno));
	}
}

/* Under ctx->lock: hands held frames to receives posted since, in arrival order. */
static void retry_held(struct sd_context *ctx)
{
	struct sd_qp *qp;

	for (qp = ctx->qps; qp; qp = qp->next) {
		while (qp->held && qp->rq) {
			struct sd_held *h = qp->held;
			struct sd_frame *f = (struct sd_frame *)h->frame;

			qp->held = h->next;
			if (!qp->held)
				qp->held_tail = &qp->held;
			if (f->flags & SD_FF_WRITE_DONE)
				deliver_write_imm(ctx, qp, f, rq_pop(qp));
			else
				deliver_send(ctx, qp, f, rq_pop(qp));
			free(h);
		}
	}
}

/* The write f is a chunk of, arriving at qp: found, or with take false begun. */
static struct sd_rxw *rxw_get(struct sd_agent *ag, struct sd_qp *qp, const struct sd_frame *f, bool take)
{
	struct sd_rxw **p, *w;

	for (p = &ag->rxw; *p; p = &(*p)->next) {
		w = *p;
		if (w->src_dev == f->src_dev && w->src_qpn == f->src_qpn && w->dst_qpn == qp->ex.qp_base.qp_num &&
		    w->op_id == f->op_id) {
			if (take)
				*p = w->next;
			return w;
		}
	}
	if (take)
		return NULL;
	w = xcalloc(1, sizeof(*w));
	w->src_dev = f->src_dev;
	w->src_qpn = f->src_qpn;
	w->dst_qpn = qp->ex.qp_base.qp_num;
	w->op_id = f->op_id;
	w->total = f->total;
	w->chunks = chunks_new(f->total);
	w->next = ag->rxw;
	ag->rxw = w;
	return w;
}

/* Whether qp takes requests that name qkey: it must be ready to receive and have that key. */
static bool qp_accepts(const struct sd_qp *qp, uint32_t qkey)
{
	return qp->ex.qp_base.state >= IBV_QPS_RTR && qp->ex.qp_base.state <= IBV_QPS_SQD && qkey == qp->qkey;
}

/*
 * Whether qp's PD has an address handle for the frame's sender. An RDMA write or read lands only at a target
 * that has one (efa_errno.h, status 14: "No valid address handle at remote side (required for RDMA
 * operations)"); on real EFA, an efa-direct write to a live QP whose side never inserted the sender fails with
 * it, while a send does not need one. The QP is checked first and the memory region after: on real EFA a
 * write to a closed QP from an unknown sender ends with status 9, and one to a deregistered region with 14.
 */
static bool knows_sender(struct sd_context *ctx, struct ibv_pd *pd, const struct sd_frame *f)
{
	union ibv_gid gid;

#ifdef SD_MUTATION_ANY_SENDER
	/* Wrong on purpose, for ci/device_peer_errors.sh's control: RDMA from any sender lands. */
	return true;
#endif
	sd_gid_of((int)f->src_dev, &gid);
	return sd_ahn_of(ctx, pd, &gid) != 0xffff;
}

/* Under ctx->lock: one frame that arrived on qp's socket. */
static void handle(struct sd_context *ctx, struct sd_qp *qp, struct sd_frame *f, size_t size)
{
	struct sd_agent *ag = ctx->agent;
	struct ibv_pd *pd = qp->ex.qp_base.pd;
	struct sd_op *op;

	if (size < sizeof(*f) || f->magic != SD_MAGIC || f->len > size - sizeof(*f) ||
	    f->dst_qpn != qp->ex.qp_base.qp_num) {
		dlog("qpn %u: malformed frame of %zu bytes dropped", qp->ex.qp_base.qp_num, size);
		return;
	}
	dlog("frame type %u %u/%u -> qpn %u op %llu len %u total %llu status %u", f->type, f->src_dev,
	     f->src_qpn, qp->ex.qp_base.qp_num, (unsigned long long)f->op_id, f->len,
	     (unsigned long long)f->total, f->status);
	switch (f->type) {
	case SD_F_SEND:
		if (!qp_accepts(qp, f->qkey)) {
			reply(ctx, qp, f, SD_TX_ACK, SD_ST_REMOTE_BAD_DEST_QPN);	/* assumed */
			return;
		}
		trace("place %u:%u %d:%u %llu 1", f->src_dev, f->src_qpn, ctx->device->index, qp->ex.qp_base.qp_num,
		      (unsigned long long)f->op_id);
		if (qp->held || !qp->rq)
			no_receive(qp, f, size, 0);
		else
			deliver_send(ctx, qp, f, rq_pop(qp));
		return;
	case SD_F_WRITE: {
		struct sd_rxw *w;
		uint16_t st;

		if (f->total > SD_EFA_MAX_RDMA_SIZE) {
			dlog("qpn %u: write of %llu bytes dropped", qp->ex.qp_base.qp_num, (unsigned long long)f->total);
			return;
		}
		w = rxw_get(ag, qp, f, false);
		if (!chunk_fits(w->chunks, w->total, f)) {
			dlog("qpn %u: write chunk at %llu of %u bytes does not fit op %llu", qp->ex.qp_base.qp_num,
			     (unsigned long long)f->offset, f->len, (unsigned long long)f->op_id);
			return;
		}
		if (!chunk_mark(w->chunks, f->offset / SD_CHUNK)) {
			dlog("qpn %u: repeated write chunk at %llu dropped", qp->ex.qp_base.qp_num,
			     (unsigned long long)f->offset);
			return;
		}
		if (!w->status && !qp_accepts(qp, f->qkey))
			w->status = SD_ST_REMOTE_BAD_DEST_QPN;	/* assumed */
		if (!w->status && !knows_sender(ctx, pd, f))
			w->status = SD_ST_REMOTE_UNKNOWN_PEER;
		if (!w->status) {
			uint64_t raddr = f->raddr;
			unsigned char *dst;
			bool gpu = false;

#ifdef SD_MUTATION_CHUNKS_IN_ORDER
			/* Wrong on purpose, for the chunk order control: each chunk is placed where the next one in
			 * order would go, as by a device that assumed its packets arrive in order. */
			raddr = f->raddr - f->offset + (w->chunks->n - w->chunks->left - 1) * SD_CHUNK;
#endif
			/* the whole write must fit, checked on every chunk, so none of one that overruns is placed */
			dst = mr_range(ctx, pd, f->rkey, f->raddr - f->offset, w->total, IBV_ACCESS_REMOTE_WRITE) ?
			      mr_range_of(ctx, pd, f->rkey, raddr, f->len, IBV_ACCESS_REMOTE_WRITE, &gpu) : NULL;

			if (dst) {
				memcpy(dst, f->data, f->len);
				gpu_moved(ctx, gpu, true, dst, f->len);
				trace("place %u:%u %d:%u %llu %llu", f->src_dev, f->src_qpn, ctx->device->index,
				      qp->ex.qp_base.qp_num, (unsigned long long)f->op_id,
				      (unsigned long long)(f->offset / SD_CHUNK + 1));
			} else
				w->status = SD_ST_REMOTE_BAD_ADDRESS;
		}
#ifdef SD_MUTATION_EARLY_ACK
		/* Wrong on purpose, for the trace check's mutation control: a write is acknowledged when its
		 * first packet lands, before the target has the rest. */
		if (w->chunks->left == w->chunks->n - 1 && w->chunks->left && !w->status && !(f->flags & SD_FF_IMM)) {
			reply(ctx, qp, f, SD_TX_ACK, SD_ST_OK);
			w->acked = true;
		}
#endif
		if (w->chunks->left)
			return;
		st = w->status;
		rxw_get(ag, qp, f, true);
		if (w->acked) {
			rxw_free(w);
			return;
		}
		rxw_free(w);
		if (st || !(f->flags & SD_FF_IMM))
			reply(ctx, qp, f, SD_TX_ACK, (enum sd_status)st);
		else if (qp->unsolicited_write_recv)
			deliver_write_imm(ctx, qp, f, NULL);
		else if (qp->held || !qp->rq)
			no_receive(qp, f, sizeof(*f), SD_FF_WRITE_DONE);
		else
			deliver_write_imm(ctx, qp, f, rq_pop(qp));
		return;
	}
	case SD_F_READ_REQ: {
		enum sd_status st = SD_ST_OK;

		if (!qp_accepts(qp, f->qkey))
			st = SD_ST_REMOTE_BAD_DEST_QPN;	/* assumed */
		else if (!knows_sender(ctx, pd, f))
			st = SD_ST_REMOTE_UNKNOWN_PEER;
		else if (f->total > SD_EFA_MAX_RDMA_SIZE ||
			 !mr_range(ctx, pd, f->rkey, f->raddr, f->total, IBV_ACCESS_REMOTE_READ))
			st = SD_ST_REMOTE_BAD_ADDRESS;
		reply(ctx, qp, f, SD_TX_RESP, st);
		return;
	}
	case SD_F_READ_RESP:
		op = inflight_take(ag, qp, f);
		if (!op)
			return;
		if (f->status) {
			complete_op(op, (enum sd_status)f->status);
			return;
		}
		if (!chunk_fits(op->in, op->len, f)) {
			dlog("qpn %u: read chunk at %llu of %u bytes does not fit op %llu", qp->ex.qp_base.qp_num,
			     (unsigned long long)f->offset, f->len, (unsigned long long)f->op_id);
		} else if (!chunk_is_done(op->in, f->offset / SD_CHUNK)) {
			if (!sge_copy(ctx, pd, op->sge, op->nsge, f->offset, f->data, f->len, true)) {
				complete_op(op, SD_ST_LOCAL_INVALID_LKEY);
				return;
			}
			chunk_mark(op->in, f->offset / SD_CHUNK);
			if (!op->in->left) {
				complete_op(op, SD_ST_OK);
				return;
			}
		}
		op->next = ag->inflight;	/* more to come */
		ag->inflight = op;
		return;
	case SD_F_ACK:
		op = inflight_take(ag, qp, f);
		if (op && f->status == SD_ST_REMOTE_RNR)
			note_rnr_answer(op->qp, op->dst_dev, op->dst_qpn, op->qkey);
		if (op)
			complete_op(op, (enum sd_status)f->status);
		return;
	}
	dlog("qpn %u: frame of unknown type %u dropped", qp->ex.qp_base.qp_num, f->type);
}

/*
 * Receives one frame, or returns 0 for one dropped and -1 when nothing is left. Only this user can reach the
 * socket (sock_dir()); as a second line, should the directory be opened up, frames are taken only from
 * processes of this one's user: the kernel attaches the sender's credentials (SO_PASSCRED), so they
 * cannot be forged, and a frame without them is dropped too. A frame must also come from the socket of the QP
 * it names as its source, which the kernel reports and the sender cannot choose, since only the QP bound to
 * a name sends from it.
 */
static ssize_t recv_frame(int fd, void *buf, size_t len)
{
	union {
		struct cmsghdr h;
		char space[CMSG_SPACE(sizeof(struct ucred))];
	} ctl;
	struct iovec iov = { .iov_base = buf, .iov_len = len };
	struct sockaddr_un from;
	struct msghdr m = { .msg_name = &from, .msg_namelen = sizeof(from), .msg_iov = &iov, .msg_iovlen = 1,
			    .msg_control = &ctl, .msg_controllen = sizeof(ctl) };
	struct cmsghdr *c;
	ssize_t got = recvmsg(fd, &m, 0);

	if (got < 0)
		return -1;
	if ((size_t)got >= sizeof(struct sd_frame)) {
		const struct sd_frame *f = buf;
		struct sockaddr_un want;
		socklen_t wl = qp_name((int)f->src_dev, f->src_qpn, &want);

		if (m.msg_namelen != wl || strncmp(from.sun_path, want.sun_path, sizeof(want.sun_path))) {
			dlog("frame naming %u/%u as its source, from another socket, dropped", f->src_dev, f->src_qpn);
			return 0;
		}
	}
	for (c = CMSG_FIRSTHDR(&m); c; c = CMSG_NXTHDR(&m, c)) {
		if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_CREDENTIALS) {
			struct ucred cred;

			memcpy(&cred, CMSG_DATA(c), sizeof(cred));
			if (cred.uid == geteuid())	/* the kernel reports the sender's effective uid */
				return got;
			dlog("frame from uid %u (pid %d) dropped: not this process's user", (unsigned)cred.uid, (int)cred.pid);
			return 0;
		}
	}
	dlog("frame without sender credentials dropped");
	return 0;
}

static struct sd_qp *qp_by_fd(struct sd_context *ctx, int fd)
{
	struct sd_qp *qp;

	for (qp = ctx->qps; qp; qp = qp->next)
		if (qp->fd == fd)
			return qp;
	return NULL;
}

static void *agent_main(void *arg)
{
	struct sd_context *ctx = arg;
	struct sd_agent *ag = ctx->agent;
	bool blocked = false;

	for (;;) {
		struct epoll_event ev[16];
		int n = epoll_wait(ag->epfd, ev, 16, blocked ? 1 : -1), i;

		pthread_mutex_lock(&ctx->lock);
		if (ag->stop) {
			pthread_mutex_unlock(&ctx->lock);
			return NULL;
		}
		for (i = 0; i < n; i++) {
			struct sd_qp *qp;
			ssize_t got;

			if (ev[i].data.fd == ag->wakefd) {
				uint64_t v;

				if (read(ag->wakefd, &v, sizeof(v)) < 0 && errno != EAGAIN)
					dlog("wake read: %s", strerror(errno));
				continue;
			}
			if (ev[i].data.fd == ag->rnr_timer) {
				uint64_t v;

				if (read(ag->rnr_timer, &v, sizeof(v)) < 0 && errno != EAGAIN)
					dlog("rnr timer read: %s", strerror(errno));
				continue;
			}
			qp = qp_by_fd(ctx, ev[i].data.fd);
			if (!qp)
				continue;
#ifdef SD_TEST_ACK_QUEUED_AT_DESTROY
			if (qp->test_hold_rx)
				continue;
#endif
			while ((got = recv_frame(qp->fd, ag->buf, sizeof(ag->buf))) >= 0)
				if (got > 0)
					handle(ctx, qp, (struct sd_frame *)ag->buf, (size_t)got);
		}
		retry_held(ctx);
		expire_held(ctx);
		blocked = pump(ctx);
		pthread_mutex_unlock(&ctx->lock);
	}
}

int sd_agent_start(struct sd_context *ctx)
{
	struct sd_agent *ag = calloc(1, sizeof(*ag));
	struct epoll_event ev = { .events = EPOLLIN };
	struct ibv_context *c = &ctx->vctx.context;

	if (!ag) {
		errno = ENOMEM;
		return -1;
	}
	ag->tx_tail = &ag->tx;
	{
		const char *mode = getenv("SRDSIM_MODE"), *seed = getenv("SRDSIM_SEED");

		ag->reorder = !mode || strcmp(mode, "inorder");
		ag->seed = seed && *seed ? strtoull(seed, NULL, 0) : (uint64_t)getpid() * 0x9e3779b97f4a7c15ull;
		ag->rng = ag->seed ? ag->seed : 1;
	}
	{
		struct timespec ts;

		/*
		 * Op ids name operations in frames. Each context starts its own at a different point, so a frame
		 * for an operation of a context that is gone, still queued for a QP number that has been reused,
		 * does not match an operation of this one.
		 */
		clock_gettime(CLOCK_REALTIME, &ts);
		ag->next_op_id = ((uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec) ^ ((uint64_t)getpid() << 40);
		dlog("mode %s seed %llu", ag->reorder ? "srd" : "inorder", (unsigned long long)ag->seed);
	}
	ag->epfd = epoll_create1(EPOLL_CLOEXEC);
	ag->wakefd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
	ag->rnr_timer = timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC | TFD_NONBLOCK);
	ev.data.fd = ag->wakefd;
	if (ag->epfd < 0 || ag->wakefd < 0 || ag->rnr_timer < 0 || epoll_ctl(ag->epfd, EPOLL_CTL_ADD, ag->wakefd, &ev) ||
	    (ev.data.fd = ag->rnr_timer, epoll_ctl(ag->epfd, EPOLL_CTL_ADD, ag->rnr_timer, &ev))) {
		int err = errno;

		if (ag->epfd >= 0)
			close(ag->epfd);
		if (ag->wakefd >= 0)
			close(ag->wakefd);
		if (ag->rnr_timer >= 0)
			close(ag->rnr_timer);
		free(ag);
		errno = err;
		return -1;
	}
	ctx->agent = ag;
	ctx->vctx.create_cq_ex = sd_create_cq_ex;
	ctx->vctx.create_qp_ex = sd_create_qp_ex;
	c->ops.poll_cq = sd_poll_cq;
	c->ops.req_notify_cq = sd_req_notify_cq;
	c->ops.post_send = sd_post_send;
	c->ops.post_recv = sd_post_recv;
	if (pthread_create(&ag->thread, NULL, agent_main, ctx)) {
		close(ag->epfd);
		close(ag->wakefd);
		close(ag->rnr_timer);
		free(ag);
		ctx->agent = NULL;
		errno = EAGAIN;
		return -1;
	}
	return 0;
}

void sd_agent_stop(struct sd_context *ctx)
{
	struct sd_agent *ag = ctx->agent;

	pthread_mutex_lock(&ctx->lock);
	ag->stop = true;
	pthread_mutex_unlock(&ctx->lock);
	wake(ctx);
	pthread_join(ag->thread, NULL);
	{
		const char *path = getenv("SRDSIM_DEVICE_STATS");
		FILE *f = path && *path ? fopen(path, "a") : NULL;

		if (f) {
			fprintf(f, "pid %d mode %s seed %llu frames %llu reordered %llu chunks_reordered %llu "
				"gpu_out %llu gpu_in %llu rnr %llu\n",
				(int)getpid(), ag->reorder ? "srd" : "inorder", (unsigned long long)ag->seed,
				(unsigned long long)ag->frames, (unsigned long long)ag->reordered,
				(unsigned long long)ag->chunks_reordered, (unsigned long long)ag->gpu_out,
				(unsigned long long)ag->gpu_in, (unsigned long long)ag->rnr);
			fclose(f);
		}
	}
	while (ag->tx) {
		struct sd_tx *t = ag->tx;

		ag->tx = t->next;
		if (t->op) {
			op_end(t->op, "context closed", SD_ST_OK);
			free_op(t->op);
		}
		tx_free(t);
	}
	while (ag->inflight) {
		struct sd_op *op = ag->inflight;

		ag->inflight = op->next;
		op_end(op, "context closed", SD_ST_OK);
		free_op(op);
	}
	while (ag->rxw) {
		struct sd_rxw *w = ag->rxw;

		ag->rxw = w->next;
		rxw_free(w);
	}
	close(ag->epfd);
	close(ag->wakefd);
	close(ag->rnr_timer);
	free(ag);
	ctx->agent = NULL;
}
