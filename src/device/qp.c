/* SPDX-License-Identifier: Apache-2.0 */
/*
 * QPs of the device stand-in: their sockets, and work posted to them until the agent takes it.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef SD_TEST_ACK_QUEUED_AT_DESTROY
#include <poll.h>
#endif
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "queue.h"

void free_op(struct sd_op *op)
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

int sd_post_send(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad)
{
	(void)qp;
	/* The efa provider posts sends through ibv_wr_*; this path is not used. */
	if (bad)
		*bad = wr;
	return EOPNOTSUPP;
}

int sd_post_recv(struct ibv_qp *ibqp, struct ibv_recv_wr *wr, struct ibv_recv_wr **bad)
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

socklen_t qp_name(int device, uint32_t qpn, struct sockaddr_un *a)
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
	sd_verb_wait(SD_VERB_CREATE_QP);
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
	qp->rnr_retry = SD_RNR_RETRY_INFINITE;	/* assumed: until the provider sets IBV_QP_RNR_RETRY */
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

struct ibv_qp *sd_create_qp_ex(struct ibv_context *c, struct ibv_qp_init_attr_ex *attr)
{
	return create_qp(c, attr, false);
}

#if SD_HAVE_EFADV_QP_EX
/*
 * A hint asks the device to schedule the next work request for packet rate. The stand-in has one way of moving
 * a message, so the hint changes nothing; it is accepted on the QPs on which rdma-core accepts it.
 */
static void set_processing_hints(struct efadv_qp *dv, uint32_t hints)
{
	(void)dv;
	dlog("wr_set_processing_hints 0x%x", hints);
}
#endif

EXPORT struct ibv_qp *sd_efadv_create_qp_ex(struct ibv_context *c, struct ibv_qp_init_attr_ex *attr,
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
#if SD_HAVE_EFADV_QP_EX
	uint64_t wr_flags = 0;
	struct ibv_qp *ibqp;

	if (efa_attr && inlen >= offsetof(struct efadv_qp_init_attr, wr_flags) + sizeof(efa_attr->wr_flags))
		wr_flags = efa_attr->wr_flags;
	/* As rdma-core: processing hints are the only work request flag there is. */
	if (wr_flags & ~(uint64_t)EFADV_WR_EX_WITH_PROCESSING_HINTS) {
		errno = EOPNOTSUPP;
		return NULL;
	}
	ibqp = create_qp(c, attr, unsolicited);
	/* As rdma-core, the hint call exists only on a QP created asking for it. */
	if (ibqp && (wr_flags & EFADV_WR_EX_WITH_PROCESSING_HINTS))
		qp_of(ibqp)->dv.wr_set_processing_hints = set_processing_hints;
	return ibqp;
#else
	return create_qp(c, attr, unsolicited);
#endif
}

#if SD_HAVE_EFADV_QP_EX
EXPORT struct efadv_qp *sd_efadv_qp_from_ibv_qp_ex(struct ibv_qp_ex *ex)
{
	return &qp_of_ex(ex)->dv;
}
#endif

EXPORT struct ibv_qp_ex *ibv_qp_to_qp_ex(struct ibv_qp *qp)
{
	return &qp_of(qp)->ex;
}

EXPORT int ibv_modify_qp(struct ibv_qp *ibqp, struct ibv_qp_attr *attr, int mask)
{
	if ((mask & IBV_QP_STATE) && attr->qp_state >= IBV_QPS_INIT && attr->qp_state <= IBV_QPS_RTS)
		sd_verb_wait(attr->qp_state == IBV_QPS_INIT ? SD_VERB_MODIFY_QP_INIT :
			     attr->qp_state == IBV_QPS_RTR ? SD_VERB_MODIFY_QP_RTR : SD_VERB_MODIFY_QP_RTS);
	struct sd_qp *qp = qp_of(ibqp);
	struct sd_context *ctx = sd_ctx(ibqp->context);

	pthread_mutex_lock(&ctx->lock);
	if (mask & IBV_QP_QKEY)
		qp->qkey = attr->qkey;
	if (mask & IBV_QP_STATE)
		ibqp->state = attr->qp_state;
	if (mask & IBV_QP_RNR_RETRY)
		qp->rnr_retry = attr->rnr_retry > SD_RNR_RETRY_INFINITE ? SD_RNR_RETRY_INFINITE : attr->rnr_retry;
	pthread_mutex_unlock(&ctx->lock);
	dlog("modify_qp qpn %u mask 0x%x state %d qkey 0x%x rnr_retry %u", ibqp->qp_num, mask, ibqp->state, qp->qkey,
	     qp->rnr_retry);
	return 0;
}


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
	sd_verb_wait(SD_VERB_DESTROY_QP);
	struct sd_qp *qp = qp_of(ibqp);
	struct sd_context *ctx = sd_ctx(ibqp->context);
	struct sd_qp **p;

	dlog("destroy_qp qpn %u", ibqp->qp_num);
#ifdef SD_TEST_ACK_QUEUED_AT_DESTROY
	/*
	 * A test build, for ci/device_monitor.sh. The destroy first tells the agent to leave the QP's socket
	 * unread, so an acknowledgement that reaches it from here on stays there. A post only puts the op on the
	 * agent's list, and the agent still sends, so the destroy then waits until every op of the QP has been sent
	 * (an op still on the list can have no acknowledgement on its way), and then for a frame on the socket. The
	 * destroy so begins with an acknowledgement queued on the socket, on every round whose write had not been
	 * acknowledged before the destroy was called. Each wait gives up after 2 s, and the monitor's
	 * --require-drained-destroy then fails a run with none.
	 */
	pthread_mutex_lock(&ctx->lock);
	qp->test_hold_rx = true;
	for (int i = 0; sd_agent_unsent(ctx, qp) != 0 && i < 20000; i++) {
		pthread_mutex_unlock(&ctx->lock);
		usleep(100);
		pthread_mutex_lock(&ctx->lock);
	}
	{
		struct pollfd w = { .fd = qp->fd, .events = POLLIN };

		(void)poll(&w, 1, 2000);
	}
#endif
	/* The name goes first, so that a frame sent from here on fails at its sender (no QP of that number),
	 * and tx_forget_qp answers every one that arrived before. */
	{
		struct sockaddr_un a;

		qp_name(ctx->device->index, ibqp->qp_num, &a);
		unlink(a.sun_path);
	}
#ifndef SD_TEST_ACK_QUEUED_AT_DESTROY
	pthread_mutex_lock(&ctx->lock);
#endif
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
	free(qp->rnr_answered);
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
EXPORT int sd_efadv_query_qp_wqs(struct ibv_qp *qp, struct efadv_wq_attr *sq, struct efadv_wq_attr *rq,
			      uint32_t inlen)
{
	(void)qp; (void)sq; (void)rq; (void)inlen;
	/* The direct data path needs the work queue rings; the stand-in has none. */
	return EOPNOTSUPP;
}
#endif
