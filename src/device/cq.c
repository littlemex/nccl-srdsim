/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Completion queues and completion channels of the device stand-in.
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

#include "queue.h"

enum ibv_wc_status to_ibv_status(enum sd_status st)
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
bool cq_push(struct ibv_cq *ibcq, const struct sd_cqe *e)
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

int sd_poll_cq(struct ibv_cq *ibcq, int n, struct ibv_wc *wc)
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

int sd_req_notify_cq(struct ibv_cq *ibcq, int solicited)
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
	sd_verb_wait(SD_VERB_CREATE_CQ);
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

struct ibv_cq_ex *sd_create_cq_ex(struct ibv_context *c, struct ibv_cq_init_attr_ex *attr)
{
	return create_cq(c, attr);
}

EXPORT struct ibv_cq_ex *sd_efadv_create_cq(struct ibv_context *c, struct ibv_cq_init_attr_ex *attr,
					 struct efadv_cq_init_attr *efa_attr, uint32_t inlen)
{
	(void)efa_attr; (void)inlen;
	return create_cq(c, attr);
}

EXPORT struct efadv_cq *sd_efadv_cq_from_ibv_cq_ex(struct ibv_cq_ex *ex)
{
	return &cq_of(ex)->dv;
}

#if SD_HAVE_EFADV_QUERY_CQ
EXPORT int sd_efadv_query_cq(struct ibv_cq *cq, struct efadv_cq_attr *attr, uint32_t inlen)
{
	(void)cq; (void)attr; (void)inlen;
	/* The direct data path needs the CQ ring; the stand-in has none. */
	return EOPNOTSUPP;
}
#endif

EXPORT int ibv_destroy_cq(struct ibv_cq *ibcq)
{
	sd_verb_wait(SD_VERB_DESTROY_CQ);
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
