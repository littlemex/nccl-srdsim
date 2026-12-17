/* SPDX-License-Identifier: Apache-2.0 */
/*
 * With NVIDIA's driver loaded instead of the GPU stand-in, the device stand-in refuses to register the driver's
 * device memory (EFAULT), as the kernel does without a peer-memory or DMA-BUF path, and keeps registering host
 * memory. The refusal is what libfabric's efa provider reads, at its start-up probe, as "this device does not
 * reach GPU memory".
 *
 *   nvidia_memory [FAKE_LIBCUDA]
 *
 * With FAKE_LIBCUDA (tests/device/fake_nvidia_cuda.c built as libcuda.so.1), loads it first and names part of
 * a host buffer as device memory; without it, no libcuda.so.1 is loaded and every buffer is host memory.
 * Prints one line per check. Exits 0 when every check passes, 1 when one fails, 2 on any other failure.
 */
#include <dlfcn.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <infiniband/verbs.h>

static int failed;

static void check(int ok, const char *what)
{
	printf("%s %s\n", ok ? "PASS" : "FAIL", what);
	failed |= !ok;
}

int main(int argc, char **argv)
{
	static char host[1 << 16], dev[1 << 16];
	struct ibv_device **list;
	struct ibv_context *ctx;
	struct ibv_pd *pd;
	struct ibv_mr *mr;
	int n;

	if (argc > 1) {
		void *h = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
		void (*set)(const void *, uintptr_t);

		if (!h || !(set = (void (*)(const void *, uintptr_t))dlsym(h, "fake_nvidia_set_device_range"))) {
			fprintf(stderr, "cannot load %s: %s\n", argv[1], dlerror());
			return 2;
		}
		set(dev, sizeof(dev));
	}
	list = ibv_get_device_list(&n);
	if (!list || n < 1 || !(ctx = ibv_open_device(list[0])) || !(pd = ibv_alloc_pd(ctx))) {
		fprintf(stderr, "no device to register with: %s\n", strerror(errno));
		return 2;
	}
	mr = ibv_reg_mr(pd, host, sizeof(host), IBV_ACCESS_LOCAL_WRITE);
	check(mr != NULL, "host memory registers");
	if (mr)
		ibv_dereg_mr(mr);
	errno = 0;
	mr = ibv_reg_mr(pd, dev, sizeof(dev), IBV_ACCESS_LOCAL_WRITE);
	if (argc > 1) {
		check(mr == NULL && errno == EFAULT, "device memory of NVIDIA's driver is refused with EFAULT");
	} else {
		check(mr != NULL, "without a driver loaded, the same buffer is host memory and registers");
	}
	if (mr)
		ibv_dereg_mr(mr);
	ibv_dealloc_pd(pd);
	ibv_close_device(ctx);
	ibv_free_device_list(list);
	return failed;
}
