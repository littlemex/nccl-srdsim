/* SPDX-License-Identifier: Apache-2.0 */
/*
 * How the device stand-in reaches GPU memory: through the GPU stand-in's contract
 * (src/gpu/srdsim_gpu_contract.h), looked up in a libcuda.so.1 that is already loaded. The device
 * stand-in never loads one itself, so in a process without the GPU stand-in every registration keeps
 * its own address, as before this file existed. A libcuda.so.1 that is not the stand-in (NVIDIA's) has
 * no contract and is left alone: its device memory cannot be reached from the host, and a registration
 * of it keeps its address, which the agent would fault on, as it always would have.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>

#include "device.h"
#include "../gpu/srdsim_gpu_contract.h"

static const struct srdsim_gpu_contract_v1 *contract(void)
{
	/* read and set from any registering thread; a race only repeats the lookup, which finds the same */
	static const struct srdsim_gpu_contract_v1 *found;
	static int refused;
	const struct srdsim_gpu_contract_v1 *c;
	void *h;

#ifdef SD_MUTATION_NO_GPU_CONTRACT
	/* Wrong on purpose, for the CI's control: GPU memory is registered by its device address, which the
	 * host cannot touch, so a run on GPU memory must fail. */
	return NULL;
#endif
	if ((c = __atomic_load_n(&found, __ATOMIC_ACQUIRE)) || __atomic_load_n(&refused, __ATOMIC_RELAXED))
		return c;
	h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
	if (!h)
		return NULL;	/* not loaded yet: look again at the next registration */
	c = dlsym(h, SRDSIM_GPU_CONTRACT_SYMBOL);
	dlclose(h);
	if (!c)
		return NULL;
	if (c->abi != SRDSIM_GPU_CONTRACT_ABI || c->size != sizeof(*c)) {
		sd_log("the GPU stand-in's contract is ABI %u size %u, this device stand-in needs ABI %u size %zu; "
		       "GPU memory is not reachable", c->abi, c->size, SRDSIM_GPU_CONTRACT_ABI, sizeof(*c));
		__atomic_store_n(&refused, 1, __ATOMIC_RELAXED);
		return NULL;
	}
	sd_log("GPU stand-in found: registrations of its device memory go through its contract");
	__atomic_store_n(&found, c, __ATOMIC_RELEASE);
	return c;
}

unsigned char *sd_gpu_pin_va(void *addr, size_t len, int *pinned)
{
	const struct srdsim_gpu_contract_v1 *c = contract();
	void *host;
	int r;

	*pinned = 0;
	if (!c)
		return addr;
	r = c->pin_va(addr, len, &host);
	if (r == ENOENT)
		return addr;
	if (r) {
		errno = r;
		return NULL;
	}
	*pinned = 1;
	return host;
}

unsigned char *sd_gpu_pin_dmabuf(int fd, uint64_t offset, size_t len)
{
	const struct srdsim_gpu_contract_v1 *c = contract();
	void *host;
	int r;

	if (!c) {
		errno = EOPNOTSUPP;
		return NULL;
	}
	r = c->pin_dmabuf(fd, offset, len, &host);
	if (r) {
		errno = r == ENOENT ? EOPNOTSUPP : r;
		return NULL;
	}
	return host;
}

void sd_gpu_unpin(unsigned char *host)
{
	const struct srdsim_gpu_contract_v1 *c = contract();

	if (c)
		c->unpin(host);
}
