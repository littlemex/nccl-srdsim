# SPDX-License-Identifier: Apache-2.0
# Builds the device stand-in as libibverbs.so.1 and libefa.so.1 in OUT.
#
#   make -C src/device OUT=/path/to/dir [MUTATION=-DSD_MUTATION_...]
#
# The efadv and verbs headers on the build host decide which calls the efa
# provider is compiled to make, so the same headers decide which of those
# calls the stand-in defines. Each probe compiles one line against them. CPPFLAGS=-I<dir> selects other
# headers than the build host's, such as those of the rdma-core an EFA installer ships.
CC ?= cc
CFLAGS ?= -O2 -g
OUT ?= lib
SRC := $(dir $(lastword $(MAKEFILE_LIST)))

probe = $(shell printf '#include <infiniband/verbs.h>\n#include <infiniband/efadv.h>\n%s\n' '$(1)' \
	| $(CC) $(CPPFLAGS) -fsyntax-only -Werror -x c - 2>/dev/null && echo 1 || echo 0)

FEATURES := \
	-DSD_HAVE_EFADV_QUERY_QP_WQS=$(call probe,int f(struct efadv_wq_attr *a) { return efadv_query_qp_wqs(0, a, a, sizeof(*a)); }) \
	-DSD_HAVE_EFADV_QUERY_CQ=$(call probe,int f(struct efadv_cq_attr *a) { return efadv_query_cq(0, a, sizeof(*a)); }) \
	-DSD_HAVE_EFADV_WC_IS_UNSOLICITED=$(call probe,int f(struct efadv_cq *c) { return c->wc_is_unsolicited != 0; }) \
	-DSD_HAVE_IBV_QUERY_QP_DATA_IN_ORDER=$(call probe,int f(struct ibv_qp *q) { return ibv_query_qp_data_in_order(q, IBV_WR_SEND, 0); }) \
	-DSD_HAVE_IBV_QUERY_PORT_SPEED=$(call probe,int f(struct ibv_context *c, uint64_t *s) { return ibv_query_port_speed(c, 1, s); }) \
	-DSD_HAVE_EFADV_QP_FLAGS=$(call probe,int f(struct efadv_qp_init_attr *a) { return a->flags & EFADV_QP_FLAGS_UNSOLICITED_WRITE_RECV; }) \
	-DSD_HAVE_EFADV_QUEUE_DEPTH=$(call probe,int f(struct efadv_sq_depth_attr *s, struct efadv_rq_depth_attr *r) { return efadv_get_max_sq_depth(0, s, sizeof(*s)) + efadv_get_max_rq_depth(0, r, sizeof(*r)); }) \
	-DSD_HAVE_EFADV_QP_EX=$(call probe,struct efadv_qp *f(struct ibv_qp_ex *q) { return efadv_qp_from_ibv_qp_ex(q); } int g(void) { return EFADV_WR_EX_WITH_PROCESSING_HINTS; }) \
	-DSD_HAVE_EFADV_COMP_CNTR=$(call probe,struct ibv_comp_cntr *f(struct ibv_comp_cntr_init_attr *a, struct efadv_comp_cntr_init_attr *e) { return efadv_create_comp_cntr(0, a, e, sizeof(*e)); }) \
	-DSD_HAVE_IBV_COMP_CNTR=$(call probe,int f(struct ibv_comp_cntr_caps *c) { return _ibv_query_comp_cntr_caps(0, c, sizeof(*c)) + ibv_qp_attach_comp_cntr(0, 0, 0); })

VERBS_SRC := $(addprefix $(SRC),device.c cq.c qp.c agent.c trace.c gpu_mem.c)
SOURCES := $(VERBS_SRC) $(addprefix $(SRC),efadv.c device.h queue.h profile.h libibverbs.map libefa.map ../gpu/srdsim_gpu_contract.h)

ALL_CFLAGS := $(CPPFLAGS) $(CFLAGS) $(MUTATION) -std=gnu11 -fPIC -Wall -Wextra -Werror -fvisibility=hidden $(FEATURES)

all: $(OUT)/libibverbs.so.1 $(OUT)/libefa.so.1

$(OUT):
	mkdir -p $@

# The flags the libraries in OUT were built with, rewritten as the Makefile is read and only when they differ:
# building again into the same OUT with another MUTATION, CFLAGS or compiler rebuilds the libraries, instead of
# keeping ones built with the old flags, and building with the same flags rebuilds nothing.
ifeq ($(filter features,$(MAKECMDGOALS)),)
BUILT_WITH := $(CC) $(ALL_CFLAGS)
$(shell mkdir -p '$(OUT)' && { printf '%s\n' '$(BUILT_WITH)' | cmp -s - '$(OUT)/.flags' || printf '%s\n' '$(BUILT_WITH)' > '$(OUT)/.flags'; })
endif

$(OUT)/libibverbs.so.1: $(SOURCES) $(OUT)/.flags | $(OUT)
	$(CC) $(ALL_CFLAGS) -shared -Wl,-soname,libibverbs.so.1 -Wl,--version-script=$(SRC)libibverbs.map \
		-o $@ $(VERBS_SRC) -lpthread -ldl

# libefa.so.1 holds only the efadv calls and passes each to libibverbs.so.1 (efadv.c), so the two share one state.
$(OUT)/libefa.so.1: $(SOURCES) $(OUT)/.flags | $(OUT)
	$(CC) $(ALL_CFLAGS) -shared -Wl,-soname,libefa.so.1 -Wl,--version-script=$(SRC)libefa.map \
		-o $@ $(SRC)efadv.c -ldl

features:
	@echo $(FEATURES)

.PHONY: all features
