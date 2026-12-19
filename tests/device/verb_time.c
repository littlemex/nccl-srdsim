/* SPDX-License-Identifier: Apache-2.0 */
/*
 * How long each control verb that libfabric's efa provider drives takes on one device, timed over ROUNDS rounds:
 * ibv_create_cq_ex, efadv_create_qp_ex (SRD), the INIT, RTR and RTS transitions, ibv_reg_mr of a host buffer of
 * LEN bytes, ibv_dereg_mr, ibv_destroy_qp and ibv_destroy_cq. Built with -DWITH_CUDA and run with GPU=1, it also
 * registers device memory, by address and by DMA-BUF. Prints p10, median, p90 and max of each, in microseconds.
 *
 *   verb_time [DEVICE] [ROUNDS] [LEN]
 *
 * DEVICE is an index into ibv_get_device_list or a device name (default 0). Runs the same on real EFA, where it
 * recorded SD_VERB_TIME_US (src/device/profile.h), and on the stand-in (ci/device_verb_time.sh).
 *   build: cc -O2 -o verb_time verb_time.c -libverbs -lefa [-DWITH_CUDA -I$CUDA/include -L$CUDA/lib64 -lcuda]
 */
#include <infiniband/verbs.h>
#include <infiniband/efadv.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>
#ifdef WITH_CUDA
#include <cuda.h>
#endif

static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static int cmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static void report(const char *name, double *v, int n)
{
	if (n == 0) { printf("%-22s n 0\n", name); return; }
	qsort(v, n, sizeof *v, cmp);
	printf("%-22s n %d p10 %.1f med %.1f p90 %.1f max %.1f us\n", name, n, v[n / 10], v[n / 2], v[n * 9 / 10], v[n - 1]);
}
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

int main(int argc, char **argv)
{
	int idx = argc > 1 ? atoi(argv[1]) : 0, rounds = argc > 2 ? atoi(argv[2]) : 200;
	size_t len = argc > 3 ? strtoul(argv[3], 0, 0) : 1 << 20;
	int ndev; struct ibv_device **list = ibv_get_device_list(&ndev);
	if (list && argc > 1 && (argv[1][0] < '0' || argv[1][0] > '9'))
		for (idx = 0; idx < ndev && strcmp(list[idx]->name, argv[1]); idx++);
	if (!list || idx >= ndev) DIE("no EFA device %s (found %d)", argc > 1 ? argv[1] : "0", ndev);
	struct ibv_context *ctx = ibv_open_device(list[idx]);
	if (!ctx) DIE("ibv_open_device %s failed", list[idx]->name);
	struct ibv_pd *pd = ibv_alloc_pd(ctx);
	if (!pd) DIE("ibv_alloc_pd failed");
	printf("device %s rounds %d len %zu\n", list[idx]->name, rounds, len);
	enum { CQ, QP, INIT, RTR, RTS, REG, DEREG, DQP, DCQ, GREG, GDEREG, GDMA, GDMADEREG, K };
	static const char *names[K] = { "create_cq_ex", "create_qp(srd)", "modify INIT", "modify RTR", "modify RTS",
		"reg_mr host", "dereg_mr host", "destroy_qp", "destroy_cq",
		"reg_mr gpu address", "dereg_mr gpu address", "reg_dmabuf_mr gpu", "dereg_mr gpu dmabuf" };
	double *v[K]; int n[K] = { 0 };
	for (int k = 0; k < K; k++) v[k] = calloc(rounds, sizeof(double));
	void *host = aligned_alloc(4096, len); memset(host, 1, len);
#ifdef WITH_CUDA
	CUdevice cd; CUcontext cc; CUdeviceptr gp = 0; int gpu = getenv("GPU") && atoi(getenv("GPU"));
	if (gpu) {
		if (cuInit(0) || cuDeviceGet(&cd, 0) || cuDevicePrimaryCtxRetain(&cc, cd) || cuCtxSetCurrent(cc) || cuMemAlloc(&gp, len)) DIE("CUDA setup failed");
	}
#endif
	for (int r = 0; r < rounds; r++) {
		double t = now_us();
		/* ibv_create_cq_ex, as libfabric's efa provider creates its CQs */
		struct ibv_cq_init_attr_ex ca = { .cqe = 256, .wc_flags = IBV_WC_EX_WITH_BYTE_LEN };
		struct ibv_cq_ex *cqx = ibv_create_cq_ex(ctx, &ca);
		if (!cqx) DIE("create_cq_ex failed");
		struct ibv_cq *cq = ibv_cq_ex_to_cq(cqx);
		v[CQ][n[CQ]++] = now_us() - t;
		struct ibv_qp_init_attr_ex a = { 0 };
		a.send_cq = cq; a.recv_cq = cq; a.qp_type = IBV_QPT_DRIVER; a.pd = pd;
		a.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
		a.send_ops_flags = IBV_QP_EX_WITH_SEND | IBV_QP_EX_WITH_RDMA_WRITE | IBV_QP_EX_WITH_RDMA_READ;
		a.cap.max_send_wr = 256; a.cap.max_recv_wr = 256; a.cap.max_send_sge = 1; a.cap.max_recv_sge = 1;
		struct efadv_qp_init_attr e = { 0 }; e.driver_qp_type = EFADV_QP_DRIVER_TYPE_SRD;
		t = now_us();
		struct ibv_qp *qp = efadv_create_qp_ex(ctx, &a, &e, sizeof e);
		if (!qp) DIE("efadv_create_qp_ex failed: %s", strerror(errno));
		v[QP][n[QP]++] = now_us() - t;
		struct ibv_qp_attr m = { 0 };
		m.qp_state = IBV_QPS_INIT; m.pkey_index = 0; m.port_num = 1; m.qkey = 0x11111111;
		t = now_us();
		if (ibv_modify_qp(qp, &m, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_QKEY)) DIE("INIT failed");
		v[INIT][n[INIT]++] = now_us() - t;
		m.qp_state = IBV_QPS_RTR; t = now_us();
		if (ibv_modify_qp(qp, &m, IBV_QP_STATE)) DIE("RTR failed");
		v[RTR][n[RTR]++] = now_us() - t;
		m.qp_state = IBV_QPS_RTS; m.sq_psn = 0; m.rnr_retry = 7; t = now_us();
		if (ibv_modify_qp(qp, &m, IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_RNR_RETRY)) DIE("RTS failed");
		v[RTS][n[RTS]++] = now_us() - t;
		int acc = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
		t = now_us();
		struct ibv_mr *mr = ibv_reg_mr(pd, host, len, acc);
		if (!mr) DIE("reg_mr host failed");
		v[REG][n[REG]++] = now_us() - t;
		t = now_us(); ibv_dereg_mr(mr); v[DEREG][n[DEREG]++] = now_us() - t;
#ifdef WITH_CUDA
		if (gpu) {
			t = now_us();
			struct ibv_mr *g = ibv_reg_mr(pd, (void *)gp, len, acc);
			if (g) { v[GREG][n[GREG]++] = now_us() - t; t = now_us(); ibv_dereg_mr(g); v[GDEREG][n[GDEREG]++] = now_us() - t; }
			int fd = -1;
			if (!cuMemGetHandleForAddressRange(&fd, gp, len, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0) && fd >= 0) {
				t = now_us();
				struct ibv_mr *d = ibv_reg_dmabuf_mr(pd, 0, len, (uint64_t)gp, fd, acc);
				if (d) { v[GDMA][n[GDMA]++] = now_us() - t; t = now_us(); ibv_dereg_mr(d); v[GDMADEREG][n[GDMADEREG]++] = now_us() - t; }
				close(fd);
			}
		}
#endif
		t = now_us(); ibv_destroy_qp(qp); v[DQP][n[DQP]++] = now_us() - t;
		t = now_us(); ibv_destroy_cq(cq); v[DCQ][n[DCQ]++] = now_us() - t;
	}
	for (int k = 0; k < K; k++) report(names[k], v[k], n[k]);
	return 0;
}
