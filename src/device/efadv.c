/* SPDX-License-Identifier: Apache-2.0 */
/*
 * libefa.so.1: rdma-core's efadv calls, under its symbol versions (libefa.map), each passed to the stand-in's
 * definition in libibverbs.so.1. Nothing else lives here, so the device's state exists once in a process,
 * whichever library a caller reached it through.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

#include "device.h"

/*
 * The definition in libibverbs.so.1, found when first called rather than at link time: a link-time reference to
 * its private version would make the linker pass this library over when it looks for libefa.so.1 among a
 * program's libraries, and take the system's. Whatever loads the efa provider loads libibverbs.so.1 too.
 */
static void *private_call(const char *name)
{
	void *f = dlvsym(RTLD_DEFAULT, name, "SRDSIM_PRIVATE_1");

	if (!f) {
		fprintf(stderr, "srdsim libefa.so.1: %s is not loaded; the stand-in's libibverbs.so.1 must be\n", name);
		abort();
	}
	return f;
}

/* Two threads may look a call up at once; both find the same address, and the store and load are atomic. */
#define FORWARD(name) \
	static __typeof__(sd_##name) *cached; \
	__typeof__(sd_##name) *p = __atomic_load_n(&cached, __ATOMIC_ACQUIRE); \
	if (!p) { \
		p = (__typeof__(sd_##name) *)private_call("sd_" #name); \
		__atomic_store_n(&cached, p, __ATOMIC_RELEASE); \
	}

EXPORT struct ibv_cq_ex *efadv_create_cq(struct ibv_context *c, struct ibv_cq_init_attr_ex *attr,
					 struct efadv_cq_init_attr *efa_attr, uint32_t inlen)
{
	FORWARD(efadv_create_cq);
	return p(c, attr, efa_attr, inlen);
}

EXPORT struct efadv_cq *efadv_cq_from_ibv_cq_ex(struct ibv_cq_ex *ex)
{
	FORWARD(efadv_cq_from_ibv_cq_ex);
	return p(ex);
}

EXPORT struct ibv_qp *efadv_create_qp_ex(struct ibv_context *c, struct ibv_qp_init_attr_ex *attr,
					 struct efadv_qp_init_attr *efa_attr, uint32_t inlen)
{
	FORWARD(efadv_create_qp_ex);
	return p(c, attr, efa_attr, inlen);
}

EXPORT int efadv_query_mr(struct ibv_mr *mr, struct efadv_mr_attr *attr, uint32_t inlen)
{
	FORWARD(efadv_query_mr);
	return p(mr, attr, inlen);
}

EXPORT int efadv_query_ah(struct ibv_ah *ah, struct efadv_ah_attr *attr, uint32_t inlen)
{
	FORWARD(efadv_query_ah);
	return p(ah, attr, inlen);
}

EXPORT int efadv_query_device(struct ibv_context *c, struct efadv_device_attr *attr, uint32_t inlen)
{
	FORWARD(efadv_query_device);
	return p(c, attr, inlen);
}

#if SD_HAVE_EFADV_QUERY_CQ
EXPORT int efadv_query_cq(struct ibv_cq *cq, struct efadv_cq_attr *attr, uint32_t inlen)
{
	FORWARD(efadv_query_cq);
	return p(cq, attr, inlen);
}
#endif

#if SD_HAVE_EFADV_QUERY_QP_WQS
EXPORT int efadv_query_qp_wqs(struct ibv_qp *qp, struct efadv_wq_attr *sq, struct efadv_wq_attr *rq, uint32_t inlen)
{
	FORWARD(efadv_query_qp_wqs);
	return p(qp, sq, rq, inlen);
}
#endif

#if SD_HAVE_EFADV_QUEUE_DEPTH
EXPORT int efadv_get_max_sq_depth(struct ibv_context *c, struct efadv_sq_depth_attr *attr, uint32_t inlen)
{
	FORWARD(efadv_get_max_sq_depth);
	return p(c, attr, inlen);
}

EXPORT int efadv_get_max_rq_depth(struct ibv_context *c, struct efadv_rq_depth_attr *attr, uint32_t inlen)
{
	FORWARD(efadv_get_max_rq_depth);
	return p(c, attr, inlen);
}
#endif

#if SD_HAVE_EFADV_QP_EX
EXPORT struct efadv_qp *efadv_qp_from_ibv_qp_ex(struct ibv_qp_ex *ex)
{
	FORWARD(efadv_qp_from_ibv_qp_ex);
	return p(ex);
}
#endif

#if SD_HAVE_EFADV_COMP_CNTR
EXPORT struct ibv_comp_cntr *efadv_create_comp_cntr(struct ibv_context *c, struct ibv_comp_cntr_init_attr *attr,
						    struct efadv_comp_cntr_init_attr *efa_attr, uint32_t inlen)
{
	FORWARD(efadv_create_comp_cntr);
	return p(c, attr, efa_attr, inlen);
}
#endif
