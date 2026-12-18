/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The CQs and QPs of the device stand-in, and how data moves between QPs: the
 * types and calls cq.c (completion queues and channels), qp.c (QPs, posting,
 * their sockets), agent.c (frames and the agent thread) and trace.c share.
 *
 * Every QP owns an AF_UNIX datagram socket, a file named by its device and QP
 * number in one directory per user (see sock_dir()), so the QPs of every
 * process of that user on the host reach each other by the (GID, QPN) the
 * provider exchanges. QP numbers are unique among them because the name is:
 * a QP takes the first free one.
 *
 * Each device context has one thread, the agent, that does everything the
 * hardware does on its own: it sends the frames of posted work, reading the
 * sender's memory only when it sends (so a buffer changed before it was sent
 * arrives changed, as from a device), applies incoming sends to posted
 * receives and incoming RDMA to registered memory, answers reads, and writes
 * completions.
 * Sockets are non-blocking and only the agent sends, so two agents whose
 * queues are full never wait on each other.
 *
 * What a completion looks like follows rdma-core's libefa (providers/efa/
 * verbs.c), which turns the device's completion descriptors into what the
 * caller reads: vendor_err is the device status, a completed RDMA read reads
 * as IBV_WC_SEND, slid is the receiver's AH number for the sender or 0xffff,
 * and the source GID is given only when slid is 0xffff. Posting follows its
 * checks too: a send needs the QP in RTS, every WR must be signaled unless
 * sq_sig_all is set, only IBV_SEND_SIGNALED and IBV_SEND_INLINE are accepted,
 * and a full queue says ENOMEM.
 *
 * Frames leave in a random order (see pick() and chunk_pick()), so messages
 * between two QPs, and the chunks of one RDMA operation, arrive out of order
 * as SRD allows.
 *
 * A send or a write with immediate data that finds no receive is held; when
 * the sender's rnr_retry is limited, only for SD_RNR_HOLD_US, then answered
 * with RNR.
 *
 * Not modelled yet: CQ overrun (an entry that does not fit is dropped and
 * logged).
 */
#ifndef SRDSIM_QUEUE_H
#define SRDSIM_QUEUE_H

#include <sys/socket.h>
#include <sys/un.h>

#include "device.h"

#define dlog sd_log
#define SD_CHUNK 32768u			/* bytes of RDMA data per frame */
#define SD_MAX_SGE_ANY 8

/* The trace and the event log (trace.c). */
void trace(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
bool dev_events_on(void);
void dev_event(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

/* ---- completion queues (cq.c) ---- */

struct sd_cqe {
	uint64_t wr_id;
	enum ibv_wc_status status;
	uint32_t vendor_err;
	enum ibv_wc_opcode opcode;
	uint32_t byte_len;
	uint32_t imm;			/* host order, as the device writes it */
	bool has_imm;
	bool unsolicited;
	bool orphan;			/* its QP was destroyed before it was read */
	uint32_t qp_num;
	uint32_t src_qp;
	uint16_t slid;
	union ibv_gid sgid;
};

/* A completion channel: an eventfd that counts events, and the CQs whose events are not read yet. */
struct sd_channel {
	struct ibv_comp_channel ch;
	pthread_mutex_t lock;
	struct sd_cq *fired, **fired_tail;
};

struct sd_cq {
	struct ibv_cq_ex ex;
	struct sd_cq *next_fired;
	unsigned int queued;		/* events on its channel not yet read; on the fired list while nonzero */
	struct efadv_cq dv;
	atomic_int users;
	/*
	 * The ring. Taken only for the moment an entry goes in or comes out: the efa provider leaves a poll
	 * open across calls (start_poll once, end_poll later), and the device writes completions all the
	 * while, so nothing may hold this from start_poll to end_poll.
	 */
	pthread_mutex_t lock;
	struct sd_cqe *ring;
	uint32_t size, head, count;
	struct sd_cqe cur;
	bool armed;
	uint64_t overruns;
};

static inline struct sd_cq *cq_of(struct ibv_cq_ex *ex)
{
	return (struct sd_cq *)ex;
}

enum ibv_wc_status to_ibv_status(enum sd_status st);
bool cq_push(struct ibv_cq *ibcq, const struct sd_cqe *e);
struct ibv_cq_ex *sd_create_cq_ex(struct ibv_context *c, struct ibv_cq_init_attr_ex *attr);
int sd_poll_cq(struct ibv_cq *ibcq, int n, struct ibv_wc *wc);
int sd_req_notify_cq(struct ibv_cq *ibcq, int solicited);

/* ---- queue pairs and posted work (qp.c) ---- */

struct sd_chunks;

enum sd_op_kind { SD_OP_SEND, SD_OP_WRITE, SD_OP_READ };

/* A posted send queue WR, from posting until its completion. */
struct sd_op {
	struct sd_op *next;
	struct sd_qp *qp;
	uint64_t id;			/* names it in frames and their answers */
	uint64_t wr_id;
	enum sd_op_kind kind;
	bool has_imm;
	uint32_t imm;
	bool has_ah;
	int dst_dev;			/* copied from the AH, which may be destroyed while the op is in flight */
	uint32_t dst_qpn, qkey;
	uint64_t raddr;
	uint32_t rkey;
	int nsge;
	struct ibv_sge sge[SD_MAX_SGE_ANY];
	uint8_t *inline_data;		/* copied at posting, as inline data is */
	bool has_data;			/* an SGE list or inline data was set */
	uint64_t len;
	struct sd_chunks *out;		/* a write's chunks still to send */
	struct sd_chunks *in;		/* a read's chunks still to arrive */
	bool sent;			/* every frame is out; it waits in inflight for its answer */
	bool checked;			/* local keys checked, done once when sending starts */
	bool orphaned;			/* its QP is being destroyed: sent on, but completed without a CQE */
};

struct sd_recv {
	struct sd_recv *next;
	uint64_t wr_id;
	int nsge;
	struct ibv_sge sge[SD_MAX_SGE_ANY];
};

/* A frame that arrived for a receive not posted yet. */
struct sd_held {
	struct sd_held *next;
	size_t size;
	uint64_t rnr_at_ns;	/* CLOCK_MONOTONIC time it is answered with RNR if still held; 0 is never */
	unsigned char frame[];
};

struct sd_dest {
	int dev;
	uint32_t qpn, qkey;
};

struct sd_qp {
	struct ibv_qp_ex ex;
	struct sd_qp *next;		/* in ctx->qps */
	int fd;				/* its socket */
#ifdef SD_TEST_ACK_QUEUED_AT_DESTROY
	bool test_hold_rx;		/* test build: the agent leaves the socket unread, a destroy has begun */
#endif
	uint32_t qkey;
	bool sq_sig_all;
	bool unsolicited_write_recv;
	/* IBV_QP_RNR_RETRY: how often the device resends a message the target has no receive for, 7 without limit */
	uint8_t rnr_retry;
	/* the destinations (device, QP number, qkey) that have answered a message of this QP with RNR */
	struct sd_dest *rnr_answered;
	size_t n_rnr_answered;
	struct ibv_qp_cap cap;
	uint32_t sq_outstanding;	/* posted and not completed */
	struct sd_op *batch, **batch_tail;	/* between wr_start and wr_complete */
	int batch_count, batch_err;
	struct sd_recv *rq, **rq_tail;
	uint32_t rq_count;
	struct sd_held *held, **held_tail;
#if SD_HAVE_EFADV_QP_EX
	struct efadv_qp dv;		/* efadv_qp_from_ibv_qp_ex */
#endif
};

static inline struct sd_qp *qp_of(struct ibv_qp *qp)
{
	return (struct sd_qp *)qp;
}

static inline struct sd_qp *qp_of_ex(struct ibv_qp_ex *ex)
{
	return (struct sd_qp *)ex;
}

void free_op(struct sd_op *op);
int sd_post_send(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad);
int sd_post_recv(struct ibv_qp *ibqp, struct ibv_recv_wr *wr, struct ibv_recv_wr **bad);
struct ibv_qp *sd_create_qp_ex(struct ibv_context *c, struct ibv_qp_init_attr_ex *attr);
socklen_t qp_name(int device, uint32_t qpn, struct sockaddr_un *a);

/* ---- frames and the agent (agent.c) ---- */

void wake(struct sd_context *ctx);
int agent_watch(struct sd_context *ctx, int fd, bool add);
void tx_append(struct sd_context *ctx, struct sd_op *op);
void tx_forget_qp(struct sd_context *ctx, struct sd_qp *qp);
#ifdef SD_TEST_ACK_QUEUED_AT_DESTROY
/* Under ctx->lock, in that test build only: how many of qp's ops are still waiting for the agent to send them. */
unsigned sd_agent_unsent(struct sd_context *ctx, struct sd_qp *qp);
#endif
void chunks_free(struct sd_chunks *c);

#endif
