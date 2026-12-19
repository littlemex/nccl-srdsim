/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Types shared by the two halves of the device stand-in: device.c (the device,
 * PD, MR and AH) and the files queue.h describes (CQ, QP and the movement of
 * data), which make libibverbs.so.1, and by efadv.c, which makes libefa.so.1
 * out of calls into it.
 */
#ifndef SRDSIM_DEVICE_H
#define SRDSIM_DEVICE_H

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

#include <infiniband/verbs.h>
#include <infiniband/efadv.h>

#include "profile.h"

#define EXPORT __attribute__((visibility("default")))

/* The completion status a device writes, as rdma-core's efa provider defines it (efa_io_defs.h). */
enum sd_status {
	SD_ST_OK = 0,
	SD_ST_FLUSHED = 1,
	SD_ST_LOCAL_QP_INTERNAL_ERROR = 2,
	SD_ST_LOCAL_UNSUPPORTED_OP = 3,
	SD_ST_LOCAL_INVALID_AH = 4,
	SD_ST_LOCAL_INVALID_LKEY = 5,
	SD_ST_LOCAL_BAD_LENGTH = 6,
	SD_ST_REMOTE_BAD_ADDRESS = 7,
	SD_ST_REMOTE_ABORT = 8,
	SD_ST_REMOTE_BAD_DEST_QPN = 9,
	SD_ST_REMOTE_RNR = 10,
	SD_ST_REMOTE_BAD_LENGTH = 11,
	SD_ST_REMOTE_BAD_STATUS = 12,
	SD_ST_LOCAL_UNRESP_REMOTE = 13,
	SD_ST_REMOTE_UNKNOWN_PEER = 14,
	SD_ST_LOCAL_UNREACH_REMOTE = 15,
};

struct sd_device {
	struct ibv_device dev;
	int index;
};

struct sd_agent;

struct sd_context {
	struct verbs_context vctx;
	struct sd_device *device;
	pthread_mutex_t lock;		/* the lists below, and every QP's queues */
	uint16_t next_ahn;
	uint32_t next_key;
	struct sd_mr *mrs;
	struct sd_ah *ahs;
	struct sd_qp *qps;
	struct sd_agent *agent;
};

struct sd_pd {
	struct ibv_pd pd;
	atomic_int users;
};

/*
 * rdma-core allocates every MR as struct verbs_mr (infiniband/driver.h, not
 * installed by distributions). The efa unit tests read its access field
 * through their own copy of the layout, so the stand-in starts with the same.
 */
struct sd_mr {
	struct ibv_mr ibv_mr;
	int mr_type;			/* enum ibv_mr_type; 0 is IBV_MR_TYPE_MR */
	int access;
	uint64_t iova;
	/*
	 * Where the agent reaches the MR's bytes: ibv_mr.addr, unless that is GPU stand-in device memory,
	 * which host code cannot address; then the host view srdsim_gpu_contract_v1 gave (gpu_mem.c), held
	 * pinned until the MR is deregistered (gpu_pinned).
	 */
	unsigned char *host;
	int gpu_pinned;
	struct sd_mr *next;
};

struct sd_ah {
	struct ibv_ah ah;
	uint16_t ahn;
	union ibv_gid gid;
	struct sd_ah *next;
};

void sd_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

/* Counts the users of a PD or CQ, which may not be destroyed while it has any. */
static inline void use(atomic_int *n, int d)
{
	atomic_fetch_add(n, d);
}
bool sd_log_enabled(void);

/*
 * Waits, before a control verb does its work, for a time drawn from the device's recorded quantiles for that verb
 * (SD_VERB_TIME_US). SRDSIM_VERB_TIME=off turns the wait off; SRDSIM_VERB_TIME=median waits the median every
 * time; the default draws from the quantiles, with SRDSIM_SEED choosing the sequence. Called without any lock held,
 * so that the wait blocks only the calling thread, as the device's own verbs do.
 */
void sd_verb_wait(enum sd_verb v);

static inline struct sd_context *sd_ctx(struct ibv_context *c)
{
	return (struct sd_context *)((char *)c - offsetof(struct verbs_context, context));
}

/* The device index a GID names; the stand-in's GIDs end in it. */
static inline int sd_gid_device(const union ibv_gid *gid)
{
	return gid->raw[15];
}

void sd_gid_of(int device, union ibv_gid *gid);

/* Under ctx->lock: the MR whose key is key, or NULL. */
struct sd_mr *sd_mr_find(struct sd_context *ctx, uint32_t key);

/*
 * gpu_mem.c: the host view of registered memory. sd_gpu_pin_va gives addr itself, with *pinned 0, when no
 * GPU stand-in is loaded or addr is not its device memory; otherwise its host view, *pinned 1. NULL with
 * errno when the GPU stand-in refuses the range, and NULL with EFAULT when addr is device memory of NVIDIA's
 * driver, which the stand-in cannot reach. sd_gpu_pin_dmabuf gives the host view of a DMA-BUF, or
 * NULL with errno. sd_gpu_unpin ends a pin.
 */
unsigned char *sd_gpu_pin_va(void *addr, size_t len, int *pinned);
unsigned char *sd_gpu_pin_dmabuf(int fd, uint64_t offset, size_t len);
void sd_gpu_unpin(unsigned char *host);

/*
 * Under ctx->lock: the AH number gid has in pd, or 0xffff when pd has no AH for it. assumed: a receive
 * completion names its sender by an AH of the receiving QP's PD; several domains of one process share a
 * device context, each with its own PD and its own AH for the same GID.
 */
uint16_t sd_ahn_of(struct sd_context *ctx, struct ibv_pd *pd, const union ibv_gid *gid);

/* agent.c */
int sd_agent_start(struct sd_context *ctx);
void sd_agent_stop(struct sd_context *ctx);

/*
 * The efadv calls, defined once in libibverbs.so.1 under the private version SRDSIM_PRIVATE_1 and forwarded by
 * libefa.so.1 (efadv.c) under rdma-core's own versions, so that both libraries share one copy of the device's
 * state. Those with SD_HAVE_* exist only when the efadv headers have them.
 */
struct ibv_cq_ex *sd_efadv_create_cq(struct ibv_context *c, struct ibv_cq_init_attr_ex *attr,
				     struct efadv_cq_init_attr *efa_attr, uint32_t inlen);
struct efadv_cq *sd_efadv_cq_from_ibv_cq_ex(struct ibv_cq_ex *ex);
struct ibv_qp *sd_efadv_create_qp_ex(struct ibv_context *c, struct ibv_qp_init_attr_ex *attr,
				     struct efadv_qp_init_attr *efa_attr, uint32_t inlen);
int sd_efadv_query_mr(struct ibv_mr *mr, struct efadv_mr_attr *attr, uint32_t inlen);
int sd_efadv_query_ah(struct ibv_ah *ah, struct efadv_ah_attr *attr, uint32_t inlen);
int sd_efadv_query_device(struct ibv_context *c, struct efadv_device_attr *attr, uint32_t inlen);
#if SD_HAVE_EFADV_QUERY_CQ
int sd_efadv_query_cq(struct ibv_cq *cq, struct efadv_cq_attr *attr, uint32_t inlen);
#endif
#if SD_HAVE_EFADV_QUERY_QP_WQS
int sd_efadv_query_qp_wqs(struct ibv_qp *qp, struct efadv_wq_attr *sq, struct efadv_wq_attr *rq, uint32_t inlen);
#endif
#if SD_HAVE_EFADV_QUEUE_DEPTH
int sd_efadv_get_max_sq_depth(struct ibv_context *c, struct efadv_sq_depth_attr *attr, uint32_t inlen);
int sd_efadv_get_max_rq_depth(struct ibv_context *c, struct efadv_rq_depth_attr *attr, uint32_t inlen);
#endif
#if SD_HAVE_EFADV_QP_EX
struct efadv_qp *sd_efadv_qp_from_ibv_qp_ex(struct ibv_qp_ex *ex);
#endif
#if SD_HAVE_EFADV_COMP_CNTR
struct ibv_comp_cntr *sd_efadv_create_comp_cntr(struct ibv_context *c, struct ibv_comp_cntr_init_attr *attr,
						struct efadv_comp_cntr_init_attr *efa_attr, uint32_t inlen);
#endif

#endif
