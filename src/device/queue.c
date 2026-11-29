/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The CQs and QPs of the device stand-in, and how data moves between QPs.
 *
 * Every QP owns an AF_UNIX datagram socket, a file named by its device and QP
 * number in one directory per user (see sock_dir()), so the QPs of every
 * process of that user on the host reach each other by the (GID, QPN) the
 * provider exchanges. QP numbers are unique among them because the name is:
 * a QP takes the first free one.
 *
 * Each device context has one thread, the agent, that does everything the
 * hardware does on its own: it sends the frames of posted work, reading the
 * sender's memory only when it sends (so a buffer reused before it was
 * sent is caught; one reused after that but before its completion is not), applies incoming sends to posted receives and
 * incoming RDMA to registered memory, answers reads, and writes completions.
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
 * Not modelled yet: RNR retry limits (a send that finds no receive waits for
 * one) and CQ overrun (an entry that does not fit is dropped and logged).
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
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "device.h"

#define dlog sd_log
#define SD_CHUNK 32768u			/* bytes of RDMA data per frame */
#define SD_MAX_SGE_ANY 8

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

/*
 * The trace (SRDSIM_DEVICE_TRACE=FILE): one line per step that models/device/SrdDevice.tla names, so that
 * tools/trace_check.py can ask TLC whether what the stand-in did is a behaviour of the model. Every line is
 * one write to a file opened with O_APPEND, so lines from several processes never interleave, and each is
 * written before the step can cause another (a post before its first frame leaves, a placement before the
 * acknowledgement that completes it), so the file's order respects causality.
 *
 *   post SRC DST ID KIND PACKETS IMM    the sender posted operation ID (send, write or read)
 *   place SRC DST ID K                   the target placed packet K (from 1) of operation ID
 *   match SRC DST ID                     the target matched send ID to a receive
 *   ack SRC DST ID STATUS                the target acknowledged ID with device status STATUS
 *   rx SRC DST ID                        the target raised write ID's completion with immediate data
 *   tx SRC DST ID STATUS                 the sender completed ID with device status STATUS
 *
 * SRC and DST are DEVICE:QPN of the sending and the receiving QP.
 */
static int trace_fd = -2;

static void trace(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void trace(const char *fmt, ...)
{
	char line[160];
	va_list ap;
	int n;

	if (trace_fd == -2) {
		const char *path = getenv("SRDSIM_DEVICE_TRACE");

		trace_fd = path && *path ? open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644) : -1;
	}
	if (trace_fd < 0)
		return;
	va_start(ap, fmt);
	n = vsnprintf(line, sizeof(line) - 1, fmt, ap);
	va_end(ap);
	if (n < 0 || n >= (int)sizeof(line) - 1)
		return;
	line[n++] = '\n';
	if (write(trace_fd, line, (size_t)n) != n)
		dlog("trace write: %s", strerror(errno));
}

static void use(atomic_int *n, int d)
{
	atomic_fetch_add(n, d);
}

static void wake(struct sd_context *ctx);

/* ---- completion queues ------------------------------------------------- */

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

static struct sd_cq *cq_of(struct ibv_cq_ex *ex)
{
	return (struct sd_cq *)ex;
}

static enum ibv_wc_status to_ibv_status(enum sd_status st)
{
	switch (st) {
	case SD_ST_OK: return IBV_WC_SUCCESS;
	case SD_ST_FLUSHED: return IBV_WC_WR_FLUSH_ERR;
	case SD_ST_LOCAL_QP_INTERNAL_ERROR:
	case SD_ST_LOCAL_UNSUPPORTED_OP:
	case SD_ST_LOCAL_INVALID_AH: return IBV_WC_LOC_QP_OP_ERR;
	case SD_ST_LOCAL_INVALID_LKEY: return IBV_WC_LOC_PROT_ERR;
	case SD_ST_LOCAL_BAD_LENGTH: return IBV_WC_LOC_LEN_ERR;
	case SD_ST_REMOTE_ABORT: return IBV_WC_REM_ABORT_ERR;
	case SD_ST_REMOTE_RNR: return IBV_WC_RNR_RETRY_EXC_ERR;
	case SD_ST_REMOTE_BAD_DEST_QPN: return IBV_WC_REM_INV_RD_REQ_ERR;
	case SD_ST_REMOTE_BAD_STATUS: return IBV_WC_BAD_RESP_ERR;
	case SD_ST_REMOTE_BAD_LENGTH: return IBV_WC_REM_INV_REQ_ERR;
	case SD_ST_LOCAL_UNRESP_REMOTE:
	case SD_ST_LOCAL_UNREACH_REMOTE: return IBV_WC_RESP_TIMEOUT_ERR;
	case SD_ST_REMOTE_BAD_ADDRESS: return IBV_WC_REM_ACCESS_ERR;
	case SD_ST_REMOTE_UNKNOWN_PEER: return IBV_WC_REM_OP_ERR;
	}
	return IBV_WC_GENERAL_ERR;
}

/* Called by the agent, under ctx->lock. */
/* Whether the entry went in: a full CQ drops it, as an overrun. */
static bool cq_push(struct ibv_cq *ibcq, const struct sd_cqe *e)
{
	struct sd_cq *cq = (struct sd_cq *)ibcq;
	struct ibv_comp_channel *ch;
	bool notify = false, inserted = false;

	pthread_mutex_lock(&cq->lock);
	if (cq->count == cq->size) {
		cq->overruns++;
		dlog("CQ %p overrun: completion for wr_id 0x%llx dropped", (void *)cq,
		     (unsigned long long)e->wr_id);
	} else {
		cq->ring[(cq->head + cq->count) % cq->size] = *e;
		cq->count++;
		inserted = true;
		notify = cq->armed;
		cq->armed = false;
	}
	ch = cq->ex.channel;
	pthread_mutex_unlock(&cq->lock);
	if (notify && ch) {
		struct sd_channel *sc = (struct sd_channel *)ch;
		uint64_t one = 1;

		pthread_mutex_lock(&sc->lock);
		/* one event per notification armed, as the kernel's channel gives, each with its own token */
		if (!cq->queued++) {
			cq->next_fired = NULL;
			*sc->fired_tail = cq;
			sc->fired_tail = &cq->next_fired;
		}
		if (write(ch->fd, &one, sizeof(one)) < 0)
			dlog("completion channel write: %s", strerror(errno));
		pthread_mutex_unlock(&sc->lock);
	}
	dlog("cqe cq %p wr_id 0x%llx status %d vendor %u opcode %d len %u qp %u src %u slid 0x%x",
	     (void *)cq, (unsigned long long)e->wr_id, e->status, e->vendor_err, e->opcode,
	     e->byte_len, e->qp_num, e->src_qp, e->slid);
	return inserted;
}

/*
 * Under cq->lock. As libefa does for a completion whose QP is gone, an orphan is consumed and reported
 * as EINVAL; the efa provider drains a CQ after destroying a QP by polling until ENOENT.
 */
static int take(struct sd_cq *cq)
{
	if (!cq->count)
		return ENOENT;
	cq->cur = cq->ring[cq->head];
	cq->head = (cq->head + 1) % cq->size;
	cq->count--;
	if (cq->cur.orphan) {
		dlog("CQ %p: completion of destroyed QP %u -> EINVAL", (void *)cq, cq->cur.qp_num);
		return EINVAL;
	}
	cq->ex.wr_id = cq->cur.wr_id;
	cq->ex.status = cq->cur.status;
	return 0;
}

static int take_locked(struct sd_cq *cq)
{
	int r;

	pthread_mutex_lock(&cq->lock);
	r = take(cq);
	pthread_mutex_unlock(&cq->lock);
	return r;
}

static int sd_start_poll(struct ibv_cq_ex *ex, struct ibv_poll_cq_attr *attr)
{
	(void)attr;
	return take_locked(cq_of(ex));
}

static int sd_next_poll(struct ibv_cq_ex *ex)
{
	return take_locked(cq_of(ex));
}

static void sd_end_poll(struct ibv_cq_ex *ex)
{
	(void)ex;
}

static enum ibv_wc_opcode sd_read_opcode(struct ibv_cq_ex *ex) { return cq_of(ex)->cur.opcode; }
static uint32_t sd_read_vendor_err(struct ibv_cq_ex *ex) { return cq_of(ex)->cur.vendor_err; }
static uint32_t sd_read_byte_len(struct ibv_cq_ex *ex) { return cq_of(ex)->cur.byte_len; }
static __be32 sd_read_imm(struct ibv_cq_ex *ex) { return htobe32(cq_of(ex)->cur.imm); }
static uint32_t sd_read_qp_num(struct ibv_cq_ex *ex) { return cq_of(ex)->cur.qp_num; }
static uint32_t sd_read_src_qp(struct ibv_cq_ex *ex) { return cq_of(ex)->cur.src_qp; }
static uint32_t sd_read_slid(struct ibv_cq_ex *ex) { return cq_of(ex)->cur.slid; }
static uint8_t sd_read_zero8(struct ibv_cq_ex *ex) { (void)ex; return 0; }

static unsigned int sd_read_wc_flags(struct ibv_cq_ex *ex)
{
	return cq_of(ex)->cur.has_imm ? IBV_WC_WITH_IMM : 0;
}

static struct sd_cq *cq_of_dv(struct efadv_cq *dv)
{
	return (struct sd_cq *)((char *)dv - offsetof(struct sd_cq, dv));
}

static int sd_wc_read_sgid(struct efadv_cq *dv, union ibv_gid *sgid)
{
	struct sd_cq *cq = cq_of_dv(dv);

	if (cq->cur.slid != 0xffff)
		return -ENOENT;		/* as libefa: the GID only when the AH is unknown */
	*sgid = cq->cur.sgid;
	return 0;
}

#if SD_HAVE_EFADV_WC_IS_UNSOLICITED
static bool sd_wc_is_unsolicited(struct efadv_cq *dv)
{
	return cq_of_dv(dv)->cur.unsolicited;
}
#endif

static int sd_poll_cq(struct ibv_cq *ibcq, int n, struct ibv_wc *wc)
{
	struct sd_cq *cq = (struct sd_cq *)ibcq;
	int i, r = 0;

	pthread_mutex_lock(&cq->lock);
	for (i = 0; i < n && !(r = take(cq)); i++) {
		memset(&wc[i], 0, sizeof(wc[i]));
		wc[i].wr_id = cq->cur.wr_id;
		wc[i].status = cq->cur.status;
		wc[i].opcode = cq->cur.opcode;
		wc[i].vendor_err = cq->cur.vendor_err;
		wc[i].byte_len = cq->cur.byte_len;
		wc[i].imm_data = htobe32(cq->cur.imm);
		wc[i].qp_num = cq->cur.qp_num;
		wc[i].src_qp = cq->cur.src_qp;
		wc[i].wc_flags = sd_read_wc_flags(&cq->ex);
		wc[i].slid = cq->cur.slid;
	}
	pthread_mutex_unlock(&cq->lock);
	return r == EINVAL && !i ? -1 : i;
}

static int sd_req_notify_cq(struct ibv_cq *ibcq, int solicited)
{
	struct sd_cq *cq = (struct sd_cq *)ibcq;

	(void)solicited;
	pthread_mutex_lock(&cq->lock);
	cq->armed = true;
	pthread_mutex_unlock(&cq->lock);
	return 0;
}

static struct ibv_cq_ex *create_cq(struct ibv_context *c, struct ibv_cq_init_attr_ex *attr)
{
	struct sd_cq *cq;

	if (!attr->cqe || attr->cqe > SD_MAX_CQE) {
		errno = EINVAL;
		return NULL;
	}
	cq = calloc(1, sizeof(*cq));
	if (cq)
		cq->ring = calloc(attr->cqe, sizeof(*cq->ring));
	if (!cq || !cq->ring) {
		free(cq);
		errno = ENOMEM;
		return NULL;
	}
	cq->size = attr->cqe;
	pthread_mutex_init(&cq->lock, NULL);
	cq->ex.context = c;
	cq->ex.channel = attr->channel;
	if (attr->channel) {
		pthread_mutex_lock(&sd_ctx(c)->lock);
		attr->channel->refcnt++;
		pthread_mutex_unlock(&sd_ctx(c)->lock);
	}
	cq->ex.cq_context = attr->cq_context;
	cq->ex.cqe = (int)attr->cqe;
	pthread_mutex_init(&cq->ex.mutex, NULL);
	pthread_cond_init(&cq->ex.cond, NULL);
	cq->ex.start_poll = sd_start_poll;
	cq->ex.next_poll = sd_next_poll;
	cq->ex.end_poll = sd_end_poll;
	cq->ex.read_opcode = sd_read_opcode;
	cq->ex.read_vendor_err = sd_read_vendor_err;
	cq->ex.read_byte_len = sd_read_byte_len;
	cq->ex.read_imm_data = sd_read_imm;
	cq->ex.read_qp_num = sd_read_qp_num;
	cq->ex.read_src_qp = sd_read_src_qp;
	cq->ex.read_wc_flags = sd_read_wc_flags;
	cq->ex.read_slid = sd_read_slid;
	cq->ex.read_sl = sd_read_zero8;
	cq->ex.read_dlid_path_bits = sd_read_zero8;
	cq->dv.wc_read_sgid = sd_wc_read_sgid;
#if SD_HAVE_EFADV_WC_IS_UNSOLICITED
	cq->dv.wc_is_unsolicited = sd_wc_is_unsolicited;
#endif
	dlog("create_cq cqe %u wc_flags 0x%llx -> %p", attr->cqe,
	     (unsigned long long)attr->wc_flags, (void *)cq);
	return &cq->ex;
}

static struct ibv_cq_ex *sd_create_cq_ex(struct ibv_context *c, struct ibv_cq_init_attr_ex *attr)
{
	return create_cq(c, attr);
}

EXPORT struct ibv_cq_ex *efadv_create_cq(struct ibv_context *c, struct ibv_cq_init_attr_ex *attr,
					 struct efadv_cq_init_attr *efa_attr, uint32_t inlen)
{
	(void)efa_attr; (void)inlen;
	return create_cq(c, attr);
}

EXPORT struct efadv_cq *efadv_cq_from_ibv_cq_ex(struct ibv_cq_ex *ex)
{
	return &cq_of(ex)->dv;
}

#if SD_HAVE_EFADV_QUERY_CQ
EXPORT int efadv_query_cq(struct ibv_cq *cq, struct efadv_cq_attr *attr, uint32_t inlen)
{
	(void)cq; (void)attr; (void)inlen;
	/* The direct data path needs the CQ ring; the stand-in has none. */
	return EOPNOTSUPP;
}
#endif

EXPORT int ibv_destroy_cq(struct ibv_cq *ibcq)
{
	struct sd_cq *cq = (struct sd_cq *)ibcq;

	/* SD_MUTATION_CQ_IN_USE builds the stand-in wrong on purpose, for the CI's mutation control. */
#ifndef SD_MUTATION_CQ_IN_USE
	int n = atomic_load(&cq->users);

	if (n) {
		dlog("destroy_cq %p -> EBUSY (%d QPs)", (void *)cq, n);
		return EBUSY;
	}
#else
	/* Wrong on purpose: says the CQ is gone while QPs use it, but keeps it, so the rest of the run is sound. */
	if (atomic_load(&cq->users)) {
		dlog("destroy_cq %p -> 0 while in use (SD_MUTATION_CQ_IN_USE)", (void *)cq);
		return 0;
	}
#endif
	dlog("destroy_cq %p (%llu overruns)", (void *)cq, (unsigned long long)cq->overruns);
	if (cq->ex.channel) {
		struct sd_channel *sc = (struct sd_channel *)cq->ex.channel;
		struct sd_cq **p;

		pthread_mutex_lock(&sc->lock);
		for (p = &sc->fired; *p; p = &(*p)->next_fired)
			if (*p == cq) {
				*p = cq->next_fired;
				break;
			}
		sc->fired_tail = &sc->fired;
		while (*sc->fired_tail)
			sc->fired_tail = &(*sc->fired_tail)->next_fired;
		pthread_mutex_unlock(&sc->lock);
	}
	if (cq->ex.channel) {
		pthread_mutex_lock(&sd_ctx(ibcq->context)->lock);
		cq->ex.channel->refcnt--;
		pthread_mutex_unlock(&sd_ctx(ibcq->context)->lock);
	}
	pthread_mutex_destroy(&cq->lock);
	pthread_mutex_destroy(&cq->ex.mutex);
	pthread_cond_destroy(&cq->ex.cond);
	free(cq->ring);
	free(cq);
	return 0;
}

EXPORT void ibv_ack_cq_events(struct ibv_cq *cq, unsigned int nevents)
{
	(void)cq; (void)nevents;
}

EXPORT struct ibv_comp_channel *ibv_create_comp_channel(struct ibv_context *c)
{
	struct sd_channel *sc = calloc(1, sizeof(*sc));

	if (!sc) {
		errno = ENOMEM;
		return NULL;
	}
	sc->ch.context = c;
	/* One read per event, as the kernel's channel gives one event per read. */
	sc->ch.fd = eventfd(0, EFD_CLOEXEC | EFD_SEMAPHORE);
	if (sc->ch.fd < 0) {
		free(sc);
		return NULL;
	}
	pthread_mutex_init(&sc->lock, NULL);
	sc->fired_tail = &sc->fired;
	return &sc->ch;
}

/* Waits for the next event on the channel, or fails with EAGAIN when its fd is non-blocking. */
EXPORT int ibv_get_cq_event(struct ibv_comp_channel *ch, struct ibv_cq **cq, void **cq_context)
{
	struct sd_channel *sc = (struct sd_channel *)ch;
	struct sd_cq *c;
	uint64_t v;

	/* A token whose CQ was destroyed before its event was read has no event left; the next one is waited for. */
	for (;;) {
		if (read(ch->fd, &v, sizeof(v)) != sizeof(v))
			return -1;
		pthread_mutex_lock(&sc->lock);
		c = sc->fired;
		if (c) {
			if (!--c->queued) {
				sc->fired = c->next_fired;
				if (!sc->fired)
					sc->fired_tail = &sc->fired;
			}
			*cq = (struct ibv_cq *)c;
			*cq_context = c->ex.cq_context;
		}
		pthread_mutex_unlock(&sc->lock);
		if (c)
			return 0;
	}
}

EXPORT int ibv_destroy_comp_channel(struct ibv_comp_channel *ch)
{
	/* refcnt counts the CQs bound to the channel, as in rdma-core. */
	if (ch->refcnt) {
		dlog("destroy_comp_channel -> EBUSY (%d CQs)", ch->refcnt);
		return EBUSY;
	}
	if (ch->fd >= 0)
		close(ch->fd);
	pthread_mutex_destroy(&((struct sd_channel *)ch)->lock);
	free(ch);
	return 0;
}

/* ---- queue pairs and posted work ------------------------------------------ */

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
	unsigned char frame[];
};

struct sd_qp {
	struct ibv_qp_ex ex;
	struct sd_qp *next;		/* in ctx->qps */
	int fd;				/* its socket */
	uint32_t qkey;
	bool sq_sig_all;
	bool unsolicited_write_recv;
	struct ibv_qp_cap cap;
	uint32_t sq_outstanding;	/* posted and not completed */
	struct sd_op *batch, **batch_tail;	/* between wr_start and wr_complete */
	int batch_count, batch_err;
	struct sd_recv *rq, **rq_tail;
	uint32_t rq_count;
	struct sd_held *held, **held_tail;
};

static struct sd_qp *qp_of(struct ibv_qp *qp)
{
	return (struct sd_qp *)qp;
}

static struct sd_qp *qp_of_ex(struct ibv_qp_ex *ex)
{
	return (struct sd_qp *)ex;
}

static void chunks_free(struct sd_chunks *c);

static void free_op(struct sd_op *op)
{
	free(op->inline_data);
	chunks_free(op->out);
	chunks_free(op->in);
	free(op);
}

static void sd_wr_start(struct ibv_qp_ex *ex)
{
	struct sd_qp *qp = qp_of_ex(ex);

	qp->batch = NULL;
	qp->batch_tail = &qp->batch;
	qp->batch_count = 0;
	qp->batch_err = 0;
}

static struct sd_op *batch_last(struct sd_qp *qp)
{
	struct sd_op *op = qp->batch;

	while (op && op->next)
		op = op->next;
	return op;
}

static void new_op(struct ibv_qp_ex *ex, enum sd_op_kind kind, bool has_imm, uint32_t imm,
		   uint32_t rkey, uint64_t raddr)
{
	struct sd_qp *qp = qp_of_ex(ex);
	struct sd_op *op;

	dlog("wr kind %d qpn %u wr_id 0x%llx flags 0x%x", kind, ex->qp_base.qp_num,
	     (unsigned long long)ex->wr_id, ex->wr_flags);
	if (qp->batch_err)
		return;
	if (!(ex->wr_flags & IBV_SEND_SIGNALED) && !qp->sq_sig_all) {
		dlog("qpn %u: non-signaled WRs are not supported", ex->qp_base.qp_num);
		qp->batch_err = EINVAL;
		return;
	}
	if (ex->wr_flags & ~(unsigned int)(IBV_SEND_SIGNALED | IBV_SEND_INLINE)) {
		dlog("qpn %u: unsupported wr_flags 0x%x", ex->qp_base.qp_num, ex->wr_flags);
		qp->batch_err = EINVAL;
		return;
	}
	op = calloc(1, sizeof(*op));
	if (!op) {
		qp->batch_err = ENOMEM;
		return;
	}
	op->qp = qp;
	op->wr_id = ex->wr_id;
	op->kind = kind;
	op->has_imm = has_imm;
	op->imm = imm;
	op->rkey = rkey;
	op->raddr = raddr;
	*qp->batch_tail = op;
	qp->batch_tail = &op->next;
	qp->batch_count++;
}

static void sd_wr_send(struct ibv_qp_ex *ex) { new_op(ex, SD_OP_SEND, false, 0, 0, 0); }
static void sd_wr_send_imm(struct ibv_qp_ex *ex, __be32 imm) { new_op(ex, SD_OP_SEND, true, be32toh(imm), 0, 0); }
static void sd_wr_rdma_write(struct ibv_qp_ex *ex, uint32_t rkey, uint64_t addr) { new_op(ex, SD_OP_WRITE, false, 0, rkey, addr); }
static void sd_wr_rdma_write_imm(struct ibv_qp_ex *ex, uint32_t rkey, uint64_t addr, __be32 imm) { new_op(ex, SD_OP_WRITE, true, be32toh(imm), rkey, addr); }
static void sd_wr_rdma_read(struct ibv_qp_ex *ex, uint32_t rkey, uint64_t addr) { new_op(ex, SD_OP_READ, false, 0, rkey, addr); }

static void sd_wr_set_ud_addr(struct ibv_qp_ex *ex, struct ibv_ah *ah, uint32_t qpn, uint32_t qkey)
{
	struct sd_op *op = batch_last(qp_of_ex(ex));

	if (!op)
		return;
	op->has_ah = ah != NULL;
	op->dst_dev = ah ? sd_gid_device(&((struct sd_ah *)ah)->gid) : -1;
	op->dst_qpn = qpn;
	op->qkey = qkey;
}

static void sd_wr_set_sge_list(struct ibv_qp_ex *ex, size_t n, const struct ibv_sge *sg)
{
	struct sd_qp *qp = qp_of_ex(ex);
	struct sd_op *op = batch_last(qp);
	size_t i;

	if (!op || qp->batch_err)
		return;
	if (op->has_data || n > qp->cap.max_send_sge || n > SD_MAX_SGE_ANY) {
		qp->batch_err = EINVAL;
		return;
	}
	op->has_data = true;
	op->nsge = (int)n;
	op->len = 0;
	for (i = 0; i < n; i++) {
		op->sge[i] = sg[i];
		op->len += sg[i].length;
	}
}

static void sd_wr_set_sge(struct ibv_qp_ex *ex, uint32_t lkey, uint64_t addr, uint32_t len)
{
	struct ibv_sge sg = { .addr = addr, .length = len, .lkey = lkey };

	sd_wr_set_sge_list(ex, 1, &sg);
}

static void sd_wr_set_inline_data_list(struct ibv_qp_ex *ex, size_t n, const struct ibv_data_buf *b)
{
	struct sd_qp *qp = qp_of_ex(ex);
	struct sd_op *op = batch_last(qp);
	size_t i, total = 0;

	if (!op || qp->batch_err)
		return;
	/* One data setter per WR; a read has nowhere to put inline data. Each length is checked against what is
	 * left of the QP's inline size before it is added, so the sum cannot wrap past the check. */
	if (op->has_data || op->kind == SD_OP_READ) {
		qp->batch_err = EINVAL;
		return;
	}
	for (i = 0; i < n; i++) {
		if (b[i].length > qp->cap.max_inline_data - total) {
			qp->batch_err = EINVAL;
			return;
		}
		total += b[i].length;
	}
	op->has_data = true;
	op->inline_data = malloc(total ? total : 1);
	if (!op->inline_data) {
		qp->batch_err = ENOMEM;
		return;
	}
	op->len = 0;
	for (i = 0; i < n; i++) {
		memcpy(op->inline_data + op->len, b[i].addr, b[i].length);
		op->len += b[i].length;
	}
}

static void sd_wr_set_inline_data(struct ibv_qp_ex *ex, void *addr, size_t len)
{
	struct ibv_data_buf b = { .addr = addr, .length = len };

	sd_wr_set_inline_data_list(ex, 1, &b);
}

static void sd_wr_abort(struct ibv_qp_ex *ex)
{
	struct sd_qp *qp = qp_of_ex(ex);

	while (qp->batch) {
		struct sd_op *op = qp->batch;

		qp->batch = op->next;
		free_op(op);
	}
	sd_wr_start(ex);
}

static void tx_append(struct sd_context *ctx, struct sd_op *first);

static int sd_wr_complete(struct ibv_qp_ex *ex)
{
	struct sd_qp *qp = qp_of_ex(ex);
	struct sd_context *ctx = sd_ctx(ex->qp_base.context);
	int err = qp->batch_err;

	/* A UD QP (the efa-dgram fabric) can be made and torn down, but moves no data: its receives start with a
	 * GRH and its delivery is unreliable, neither of which the stand-in models. */
	if (!err && ex->qp_base.qp_type != IBV_QPT_DRIVER)
		err = EOPNOTSUPP;
	pthread_mutex_lock(&ctx->lock);
	if (!err && ex->qp_base.state != IBV_QPS_RTS && ex->qp_base.state != IBV_QPS_SQD) {
		dlog("qpn %u: posting in state %d", ex->qp_base.qp_num, ex->qp_base.state);
		err = EINVAL;
	}
	if (!err && qp->sq_outstanding + (uint32_t)qp->batch_count > qp->cap.max_send_wr)
		err = ENOMEM;
	if (!err) {
		qp->sq_outstanding += (uint32_t)qp->batch_count;
		tx_append(ctx, qp->batch);
		qp->batch = NULL;
	}
	pthread_mutex_unlock(&ctx->lock);
	if (err) {
		dlog("wr_complete qpn %u: %d WRs refused with %d", ex->qp_base.qp_num, qp->batch_count, err);
		sd_wr_abort(ex);
		return err;
	}
	dlog("wr_complete qpn %u: %d WRs", ex->qp_base.qp_num, qp->batch_count);
	sd_wr_start(ex);
	wake(ctx);
	return 0;
}

static int sd_post_send(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad)
{
	(void)qp;
	/* The efa provider posts sends through ibv_wr_*; this path is not used. */
	if (bad)
		*bad = wr;
	return EOPNOTSUPP;
}

static int sd_post_recv(struct ibv_qp *ibqp, struct ibv_recv_wr *wr, struct ibv_recv_wr **bad)
{
	struct sd_qp *qp = qp_of(ibqp);
	struct sd_context *ctx = sd_ctx(ibqp->context);
	int err = 0, i, added = 0;
	uint32_t posted;

	if (ibqp->qp_type != IBV_QPT_DRIVER) {
		if (bad)
			*bad = wr;
		return EOPNOTSUPP;	/* see sd_wr_complete() */
	}
	pthread_mutex_lock(&ctx->lock);
	for (; wr; wr = wr->next) {
		struct sd_recv *r;

		if (wr->num_sge < 0 || (uint32_t)wr->num_sge > qp->cap.max_recv_sge ||
		    wr->num_sge > SD_MAX_SGE_ANY) {
			err = EINVAL;
			break;
		}
		if (qp->rq_count >= qp->cap.max_recv_wr) {
			err = ENOMEM;
			break;
		}
		r = calloc(1, sizeof(*r));
		if (!r) {
			err = ENOMEM;
			break;
		}
		r->wr_id = wr->wr_id;
		r->nsge = wr->num_sge;
		for (i = 0; i < wr->num_sge; i++)
			r->sge[i] = wr->sg_list[i];
		*qp->rq_tail = r;
		qp->rq_tail = &r->next;
		qp->rq_count++;
		added++;
	}
	posted = qp->rq_count;
	pthread_mutex_unlock(&ctx->lock);
	if (sd_log_enabled())
		dlog("post_recv qpn %u -> %d, %u posted", ibqp->qp_num, err, posted);
	if (err && bad)
		*bad = wr;
	/* A frame held for want of a receive, or one arriving now, can take it; the agent looks. */
	if (added)
		wake(ctx);
	return err;
}

/*
 * The directory the QP sockets live in: SRDSIM_RUN_DIR, or /tmp/srdsim-EUID. It is made with mode 0700 and
 * used only if it is a directory this user owns that no one else can enter. Nobody else can then bind a QP's
 * name before it, or send to one, or read what is sent to one: a socket file is reached through its
 * directory. Two runs of one user that must not meet set different SRDSIM_RUN_DIRs.
 */
static char sock_root[80];
static pthread_once_t sock_once = PTHREAD_ONCE_INIT;

static void sock_dir_init(void)
{
	const char *v = getenv("SRDSIM_RUN_DIR");
	struct stat st;
	char d[sizeof(sock_root)];

	if (v && *v)
		snprintf(d, sizeof(d), "%s", v);
	else
		snprintf(d, sizeof(d), "/tmp/srdsim-%u", (unsigned)geteuid());
	if (mkdir(d, 0700) && errno != EEXIST) {
		dlog("cannot make %s: %s", d, strerror(errno));
		return;
	}
	if (lstat(d, &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 077)) {
		dlog("%s is not a directory of this user's that only it can enter; refused", d);
		return;
	}
	memcpy(sock_root, d, sizeof(d));
}

static const char *sock_dir(void)
{
	pthread_once(&sock_once, sock_dir_init);
	return *sock_root ? sock_root : NULL;
}

static socklen_t qp_name(int device, uint32_t qpn, struct sockaddr_un *a)
{
	const char *dir = sock_dir();

	memset(a, 0, sizeof(*a));
	a->sun_family = AF_UNIX;
	snprintf(a->sun_path, sizeof(a->sun_path), "%s/d%d-q%u", dir ? dir : "/nonexistent", device, qpn);
	return (socklen_t)(offsetof(struct sockaddr_un, sun_path) + strlen(a->sun_path) + 1);
}

/* Whether a socket file is left by a QP that is gone: sending to it is refused. */
static bool stale(const struct sockaddr_un *a, socklen_t len)
{
	int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	bool gone;

	if (fd < 0)
		return false;
	gone = connect(fd, (const struct sockaddr *)a, len) && errno == ECONNREFUSED;
	close(fd);
	return gone;
}

static int agent_watch(struct sd_context *ctx, int fd, bool add);

/*
 * A socket bound to the first free QP number at or after a start that differs between processes, so QP
 * numbers are unique on the host as on one device. They stay below max_qp: the efa provider finds the
 * QP of a completion at qp_table[qp_num & (table size - 1)], with the table sized from max_qp
 * (efa_device_construct_data), so a larger number lands on another QP's slot or an empty one. The
 * provider's address also carries the number in 16 bits.
 */
#define SD_QPN_MAX (SD_MAX_QP - 1u)

static int bind_qp(int device, uint32_t *qpn)
{
	int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
	uint32_t start = ((uint32_t)getpid() * 2654435761u) % SD_QPN_MAX, i;
	int buf = 4 << 20;

	if (fd < 0)
		return -1;
	if (!sock_dir()) {
		close(fd);
		errno = EACCES;
		return -1;
	}
	setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
	setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
	/* The kernel then attaches every sender's credentials, which recv_frame() checks. */
	if (setsockopt(fd, SOL_SOCKET, SO_PASSCRED, &(int){1}, sizeof(int))) {
		close(fd);
		return -1;
	}
	for (i = 0; i < SD_QPN_MAX; i++) {
		struct sockaddr_un a;
		uint32_t n = (start + i) % SD_QPN_MAX + 1;
		socklen_t len = qp_name(device, n, &a);

		if (!bind(fd, (struct sockaddr *)&a, len)) {
			*qpn = n;
			return fd;
		}
		if (errno != EADDRINUSE)
			break;
		/* a file left by a process that died: take the name back */
		if (stale(&a, len) && !unlink(a.sun_path) && !bind(fd, (struct sockaddr *)&a, len)) {
			*qpn = n;
			return fd;
		}
	}
	close(fd);
	return -1;
}

static struct ibv_qp *create_qp(struct ibv_context *c, struct ibv_qp_init_attr_ex *attr, bool unsolicited)
{
	struct sd_context *ctx = sd_ctx(c);
	struct sd_qp *qp;
	uint32_t qpn;

	if (attr->qp_type != IBV_QPT_DRIVER && attr->qp_type != IBV_QPT_UD) {
		errno = EOPNOTSUPP;
		return NULL;
	}
	if (attr->cap.max_send_wr > SD_EFA_MAX_SQ_WR || attr->cap.max_recv_wr > SD_EFA_MAX_RQ_WR ||
	    attr->cap.max_send_sge > SD_EFA_MAX_SQ_SGE || attr->cap.max_recv_sge > SD_EFA_MAX_RQ_SGE ||
	    attr->cap.max_inline_data > SD_EFA_INLINE_BUF_SIZE) {
		dlog("create_qp caps beyond device: wr %u/%u sge %u/%u inline %u",
		     attr->cap.max_send_wr, attr->cap.max_recv_wr, attr->cap.max_send_sge,
		     attr->cap.max_recv_sge, attr->cap.max_inline_data);
		errno = EINVAL;
		return NULL;
	}
	qp = calloc(1, sizeof(*qp));
	if (!qp) {
		errno = ENOMEM;
		return NULL;
	}
	qp->fd = bind_qp(ctx->device->index, &qpn);
	if (qp->fd < 0) {
		int err = errno;

		free(qp);
		errno = err ? err : EBUSY;
		return NULL;
	}
	qp->cap = attr->cap;
	qp->sq_sig_all = attr->sq_sig_all;
	qp->unsolicited_write_recv = unsolicited;
	qp->rq_tail = &qp->rq;
	qp->held_tail = &qp->held;
	qp->ex.qp_base.context = c;
	qp->ex.qp_base.qp_context = attr->qp_context;
	qp->ex.qp_base.pd = attr->pd;
	qp->ex.qp_base.send_cq = attr->send_cq;
	qp->ex.qp_base.recv_cq = attr->recv_cq;
	qp->ex.qp_base.srq = attr->srq;
	qp->ex.qp_base.qp_type = attr->qp_type;
	qp->ex.qp_base.state = IBV_QPS_RESET;
	qp->ex.qp_base.qp_num = qpn;
	qp->ex.qp_base.handle = qpn;
	pthread_mutex_init(&qp->ex.qp_base.mutex, NULL);
	pthread_cond_init(&qp->ex.qp_base.cond, NULL);
	qp->ex.comp_mask = attr->comp_mask;
	qp->ex.wr_start = sd_wr_start;
	qp->ex.wr_complete = sd_wr_complete;
	qp->ex.wr_abort = sd_wr_abort;
	qp->ex.wr_send = sd_wr_send;
	qp->ex.wr_send_imm = sd_wr_send_imm;
	qp->ex.wr_rdma_read = sd_wr_rdma_read;
	qp->ex.wr_rdma_write = sd_wr_rdma_write;
	qp->ex.wr_rdma_write_imm = sd_wr_rdma_write_imm;
	qp->ex.wr_set_ud_addr = sd_wr_set_ud_addr;
	qp->ex.wr_set_sge = sd_wr_set_sge;
	qp->ex.wr_set_sge_list = sd_wr_set_sge_list;
	qp->ex.wr_set_inline_data = sd_wr_set_inline_data;
	qp->ex.wr_set_inline_data_list = sd_wr_set_inline_data_list;
	sd_wr_start(&qp->ex);

	use(&((struct sd_pd *)attr->pd)->users, 1);
	if (attr->send_cq)
		use(&((struct sd_cq *)attr->send_cq)->users, 1);
	if (attr->recv_cq)
		use(&((struct sd_cq *)attr->recv_cq)->users, 1);
	pthread_mutex_lock(&ctx->lock);
	if (agent_watch(ctx, qp->fd, true)) {
		int err = errno;

		pthread_mutex_unlock(&ctx->lock);
		/* the agent would never read this QP's socket: nothing sent to it would arrive */
		dlog("create_qp: cannot watch qpn %u: %s", qpn, strerror(err));
		use(&((struct sd_pd *)attr->pd)->users, -1);
		if (attr->send_cq)
			use(&((struct sd_cq *)attr->send_cq)->users, -1);
		if (attr->recv_cq)
			use(&((struct sd_cq *)attr->recv_cq)->users, -1);
		pthread_mutex_destroy(&qp->ex.qp_base.mutex);
		pthread_cond_destroy(&qp->ex.qp_base.cond);
		{
			struct sockaddr_un a;

			qp_name(ctx->device->index, qpn, &a);
			unlink(a.sun_path);
		}
		close(qp->fd);
		free(qp);
		errno = err;
		return NULL;
	}
	qp->next = ctx->qps;
	ctx->qps = qp;
	pthread_mutex_unlock(&ctx->lock);
	dlog("create_qp type %d send_wr %u recv_wr %u sig_all %d unsolicited %d -> qpn %u",
	     attr->qp_type, attr->cap.max_send_wr, attr->cap.max_recv_wr, attr->sq_sig_all,
	     unsolicited, qpn);
	return &qp->ex.qp_base;
}

static struct ibv_qp *sd_create_qp_ex(struct ibv_context *c, struct ibv_qp_init_attr_ex *attr)
{
	return create_qp(c, attr, false);
}

EXPORT struct ibv_qp *efadv_create_qp_ex(struct ibv_context *c, struct ibv_qp_init_attr_ex *attr,
					 struct efadv_qp_init_attr *efa_attr, uint32_t inlen)
{
	bool unsolicited = false;

	if (efa_attr && inlen >= offsetof(struct efadv_qp_init_attr, driver_qp_type) +
				 sizeof(efa_attr->driver_qp_type) &&
	    efa_attr->driver_qp_type != EFADV_QP_DRIVER_TYPE_SRD) {
		errno = EOPNOTSUPP;
		return NULL;
	}
#if SD_HAVE_EFADV_QP_FLAGS
	if (efa_attr && inlen >= offsetof(struct efadv_qp_init_attr, flags) + sizeof(efa_attr->flags))
		unsolicited = efa_attr->flags & EFADV_QP_FLAGS_UNSOLICITED_WRITE_RECV;
#endif
	return create_qp(c, attr, unsolicited);
}

EXPORT struct ibv_qp_ex *ibv_qp_to_qp_ex(struct ibv_qp *qp)
{
	return &qp_of(qp)->ex;
}

EXPORT int ibv_modify_qp(struct ibv_qp *ibqp, struct ibv_qp_attr *attr, int mask)
{
	struct sd_qp *qp = qp_of(ibqp);
	struct sd_context *ctx = sd_ctx(ibqp->context);

	pthread_mutex_lock(&ctx->lock);
	if (mask & IBV_QP_QKEY)
		qp->qkey = attr->qkey;
	if (mask & IBV_QP_STATE)
		ibqp->state = attr->qp_state;
	pthread_mutex_unlock(&ctx->lock);
	dlog("modify_qp qpn %u mask 0x%x state %d qkey 0x%x", ibqp->qp_num, mask, ibqp->state, qp->qkey);
	return 0;
}

static void tx_forget_qp(struct sd_context *ctx, struct sd_qp *qp);

/* Under ctx->lock: marks the unread completions of a QP that is being destroyed. */
static void orphan_cqes(struct ibv_cq *ibcq, uint32_t qp_num)
{
	struct sd_cq *cq = (struct sd_cq *)ibcq;
	uint32_t i;

	if (!cq)
		return;
	pthread_mutex_lock(&cq->lock);
	for (i = 0; i < cq->count; i++) {
		struct sd_cqe *e = &cq->ring[(cq->head + i) % cq->size];

		if (e->qp_num == qp_num)
			e->orphan = true;
	}
	pthread_mutex_unlock(&cq->lock);
}

EXPORT int ibv_destroy_qp(struct ibv_qp *ibqp)
{
	struct sd_qp *qp = qp_of(ibqp);
	struct sd_context *ctx = sd_ctx(ibqp->context);
	struct sd_qp **p;

	dlog("destroy_qp qpn %u", ibqp->qp_num);
	pthread_mutex_lock(&ctx->lock);
	for (p = &ctx->qps; *p; p = &(*p)->next)
		if (*p == qp) {
			*p = qp->next;
			break;
		}
	agent_watch(ctx, qp->fd, false);
	tx_forget_qp(ctx, qp);
	orphan_cqes(ibqp->send_cq, ibqp->qp_num);
	if (ibqp->recv_cq != ibqp->send_cq)
		orphan_cqes(ibqp->recv_cq, ibqp->qp_num);
	pthread_mutex_unlock(&ctx->lock);
	{
		struct sockaddr_un a;

		qp_name(ctx->device->index, ibqp->qp_num, &a);
		unlink(a.sun_path);
	}
	close(qp->fd);
	while (qp->rq) {
		struct sd_recv *r = qp->rq;

		qp->rq = r->next;
		free(r);
	}
	while (qp->held) {
		struct sd_held *h = qp->held;

		qp->held = h->next;
		free(h);
	}
	sd_wr_abort(&qp->ex);
	use(&((struct sd_pd *)ibqp->pd)->users, -1);
	if (ibqp->send_cq)
		use(&((struct sd_cq *)ibqp->send_cq)->users, -1);
	if (ibqp->recv_cq)
		use(&((struct sd_cq *)ibqp->recv_cq)->users, -1);
	pthread_mutex_destroy(&ibqp->mutex);
	pthread_cond_destroy(&ibqp->cond);
	free(qp);
	return 0;
}

#if SD_HAVE_IBV_QUERY_QP_DATA_IN_ORDER
EXPORT int ibv_query_qp_data_in_order(struct ibv_qp *qp, enum ibv_wr_opcode op, uint32_t flags)
{
	(void)qp; (void)op; (void)flags;
	/* SRD keeps no order between messages, and the stand-in promises none. */
	return 0;
}
#endif

#if SD_HAVE_EFADV_QUERY_QP_WQS
EXPORT int efadv_query_qp_wqs(struct ibv_qp *qp, struct efadv_wq_attr *sq, struct efadv_wq_attr *rq,
			      uint32_t inlen)
{
	(void)qp; (void)sq; (void)rq; (void)inlen;
	/* The direct data path needs the work queue rings; the stand-in has none. */
	return EOPNOTSUPP;
}
#endif

/* ---- frames and the agent --------------------------------------------- */

#define SD_MAGIC 0x53524446u		/* "SRDF" */

enum sd_frame_type {
	SD_F_SEND = 1,		/* a whole message */
	SD_F_WRITE,		/* a chunk of an RDMA write */
	SD_F_READ_REQ,		/* a read of [raddr, raddr + total) under rkey */
	SD_F_READ_RESP,		/* a chunk of the answer to a read, or its status */
	SD_F_ACK,		/* the target finished a send or a write; status says how */
};

#define SD_FF_IMM 1u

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
	bool stop;
	struct sd_tx *tx, **tx_tail;
	struct sd_op *inflight;		/* sent, waiting for their answer */
	struct sd_rxw *rxw;
	uint64_t next_op_id;
	bool reorder;
	uint64_t rng, seed;
	/* reported at close under SRDSIM_DEVICE_STATS */
	uint64_t frames, reordered, chunks_reordered;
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

static void chunks_free(struct sd_chunks *c)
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

static void wake(struct sd_context *ctx)
{
	uint64_t one = 1;

	if (write(ctx->agent->wakefd, &one, sizeof(one)) < 0 && errno != EAGAIN)
		dlog("wake: %s", strerror(errno));
}

static int agent_watch(struct sd_context *ctx, int fd, bool add)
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
static void tx_append(struct sd_context *ctx, struct sd_op *op)
{
	struct sd_agent *ag = ctx->agent;

	while (op) {
		struct sd_op *next = op->next;
		struct sd_tx *t = xcalloc(1, sizeof(*t));

		op->next = NULL;
		op->id = ++ag->next_op_id;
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

	/* traced only once the provider can read it: an overrun CQ loses the completion, and the trace with it */
	if (cq_push(op->qp->ex.qp_base.send_cq, &e) && op->has_ah)
		trace("tx %d:%u %d:%u %llu %d", sd_ctx(op->qp->ex.qp_base.context)->device->index,
		      op->qp->ex.qp_base.qp_num, op->dst_dev, op->dst_qpn,
		      (unsigned long long)op->id, st);
	op->qp->sq_outstanding--;
	free_op(op);
}

/* Under ctx->lock: drop everything queued for, waiting on, or arriving at qp, which is going away. */
static void tx_forget_qp(struct sd_context *ctx, struct sd_qp *qp)
{
	struct sd_agent *ag = ctx->agent;
	struct sd_tx **t = &ag->tx;
	struct sd_op **o = &ag->inflight;
	struct sd_rxw **w = &ag->rxw;

	while (*t) {
		if ((*t)->from == qp) {
			struct sd_tx *x = *t;

			*t = x->next;
			if (x->op)
				free_op(x->op);
			tx_free(x);
		} else {
			t = &(*t)->next;
		}
	}
	ag->tx_tail = &ag->tx;
	while (*ag->tx_tail)
		ag->tx_tail = &(*ag->tx_tail)->next;
	while (*o) {
		if ((*o)->qp == qp) {
			struct sd_op *x = *o;

			*o = x->next;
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
static unsigned char *mr_range(struct sd_context *ctx, struct ibv_pd *pd, uint32_t key, uint64_t addr,
			       uint64_t len, int access)
{
	struct sd_mr *m = sd_mr_find(ctx, key);

	if (!m || m->ibv_mr.pd != pd || (m->access & access) != access || addr < m->iova ||
	    len > m->ibv_mr.length || addr - m->iova > m->ibv_mr.length - len)
		return NULL;
	return (unsigned char *)m->ibv_mr.addr + (addr - m->iova);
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

		if (off >= l) {
			off -= l;
			continue;
		}
		k = l - off < len ? l - off : len;
		host = mr_range(ctx, pd, sge[i].lkey, sge[i].addr + off, k, access);
		if (into_sges)
			memcpy(host, b, k);
		else
			memcpy(b, host, k);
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
}

#define SD_MORE 1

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
		const unsigned char *src;

		chunk = chunk_pick(ag, t->chunks);
		off = chunk * SD_CHUNK;
		n = chunk_len(t->total, chunk);
		/* The target's memory is read now, through the key, so memory deregistered since the request ends
		 * the read with an error instead of being read after it was freed. */
		src = mr_range(ctx, t->from->ex.qp_base.pd, t->rkey, t->raddr + off, n, IBV_ACCESS_REMOTE_READ);
		if (src) {
			memcpy(f->data, src, n);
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

/* Queues an answer to req: an acknowledgement, or for a read that may go ahead, the memory it names. */
static void reply(struct sd_context *ctx, struct sd_qp *from, const struct sd_frame *req, enum sd_tx_kind kind,
		  enum sd_status st)
{
	struct sd_tx *t = xcalloc(1, sizeof(*t));

	if (kind == SD_TX_ACK)
		trace("ack %u:%u %d:%u %llu %d", req->src_dev, req->src_qpn, ctx->device->index,
		      from->ex.qp_base.qp_num, (unsigned long long)req->op_id, st);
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

	sd_gid_of((int)f->src_dev, &e.sgid);
	e.slid = sd_ahn_of(ctx, qp->ex.qp_base.pd, &e.sgid);
	return cq_push(qp->ex.qp_base.recv_cq, &e);
}

static void deliver_send(struct sd_context *ctx, struct sd_qp *qp, const struct sd_frame *f, struct sd_recv *r)
{
	uint64_t cap = 0;
	int i;

	for (i = 0; i < r->nsge; i++)
		cap += r->sge[i].length;
	if (f->len > cap) {
		recv_cqe(ctx, qp, f, r->wr_id, SD_ST_LOCAL_BAD_LENGTH, IBV_WC_RECV, f->len, false);
		reply(ctx, qp, f, SD_TX_ACK, SD_ST_REMOTE_BAD_LENGTH);
	} else if (!sge_copy(ctx, qp->ex.qp_base.pd, r->sge, r->nsge, 0, (void *)f->data, f->len, true)) {
		recv_cqe(ctx, qp, f, r->wr_id, SD_ST_LOCAL_INVALID_LKEY, IBV_WC_RECV, f->len, false);
		reply(ctx, qp, f, SD_TX_ACK, SD_ST_REMOTE_ABORT);	/* assumed */
	} else {
		trace("match %u:%u %d:%u %llu", f->src_dev, f->src_qpn, ctx->device->index, qp->ex.qp_base.qp_num,
		      (unsigned long long)f->op_id);
		recv_cqe(ctx, qp, f, r->wr_id, SD_ST_OK, IBV_WC_RECV, f->len, false);
		reply(ctx, qp, f, SD_TX_ACK, SD_ST_OK);
	}
	free(r);
}

static void deliver_write_imm(struct sd_context *ctx, struct sd_qp *qp, const struct sd_frame *f, struct sd_recv *r)
{
	if (recv_cqe(ctx, qp, f, r ? r->wr_id : 0, SD_ST_OK, IBV_WC_RECV_RDMA_WITH_IMM, (uint32_t)f->total, !r))
		trace("rx %u:%u %d:%u %llu", f->src_dev, f->src_qpn, ctx->device->index, qp->ex.qp_base.qp_num,
		      (unsigned long long)f->op_id);
	reply(ctx, qp, f, SD_TX_ACK, SD_ST_OK);
	free(r);
}

static void hold(struct sd_qp *qp, const struct sd_frame *f, size_t size, uint8_t extra_flags)
{
	struct sd_held *h = xcalloc(1, sizeof(*h) + size);

	h->next = NULL;
	h->size = size;
	memcpy(h->frame, f, size);
	((struct sd_frame *)h->frame)->flags |= extra_flags;
	*qp->held_tail = h;
	qp->held_tail = &h->next;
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
			hold(qp, f, size, 0);	/* assumed: the device retries until a receive is posted */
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
		if (!w->status) {
			uint64_t raddr = f->raddr;
			unsigned char *dst;

#ifdef SD_MUTATION_CHUNKS_IN_ORDER
			/* Wrong on purpose, for the chunk order control: each chunk is placed where the next one in
			 * order would go, as by a device that assumed its packets arrive in order. */
			raddr = f->raddr - f->offset + (w->chunks->n - w->chunks->left - 1) * SD_CHUNK;
#endif
			/* the whole write must fit, checked on every chunk, so none of one that overruns is placed */
			dst = mr_range(ctx, pd, f->rkey, f->raddr - f->offset, w->total, IBV_ACCESS_REMOTE_WRITE) ?
			      mr_range(ctx, pd, f->rkey, raddr, f->len, IBV_ACCESS_REMOTE_WRITE) : NULL;

			if (dst) {
				memcpy(dst, f->data, f->len);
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
			hold(qp, f, sizeof(*f), SD_FF_WRITE_DONE);
		else
			deliver_write_imm(ctx, qp, f, rq_pop(qp));
		return;
	}
	case SD_F_READ_REQ: {
		enum sd_status st = SD_ST_OK;

		if (!qp_accepts(qp, f->qkey))
			st = SD_ST_REMOTE_BAD_DEST_QPN;	/* assumed */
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
			qp = qp_by_fd(ctx, ev[i].data.fd);
			if (!qp)
				continue;
			while ((got = recv_frame(qp->fd, ag->buf, sizeof(ag->buf))) >= 0)
				if (got > 0)
					handle(ctx, qp, (struct sd_frame *)ag->buf, (size_t)got);
		}
		retry_held(ctx);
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
	ev.data.fd = ag->wakefd;
	if (ag->epfd < 0 || ag->wakefd < 0 || epoll_ctl(ag->epfd, EPOLL_CTL_ADD, ag->wakefd, &ev)) {
		int err = errno;

		if (ag->epfd >= 0)
			close(ag->epfd);
		if (ag->wakefd >= 0)
			close(ag->wakefd);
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
			fprintf(f, "pid %d mode %s seed %llu frames %llu reordered %llu chunks_reordered %llu\n",
				(int)getpid(), ag->reorder ? "srd" : "inorder", (unsigned long long)ag->seed,
				(unsigned long long)ag->frames, (unsigned long long)ag->reordered,
				(unsigned long long)ag->chunks_reordered);
			fclose(f);
		}
	}
	while (ag->tx) {
		struct sd_tx *t = ag->tx;

		ag->tx = t->next;
		if (t->op)
			free_op(t->op);
		tx_free(t);
	}
	while (ag->inflight) {
		struct sd_op *op = ag->inflight;

		ag->inflight = op->next;
		free_op(op);
	}
	while (ag->rxw) {
		struct sd_rxw *w = ag->rxw;

		ag->rxw = w->next;
		rxw_free(w);
	}
	close(ag->epfd);
	close(ag->wakefd);
	free(ag);
	ctx->agent = NULL;
}
