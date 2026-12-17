/* SPDX-License-Identifier: Apache-2.0 */
/*
 * How the device stand-in reaches GPU memory: through the GPU stand-in's contract
 * (src/gpu/srdsim_gpu_contract.h), looked up in a libcuda.so.1 that is already loaded. The device
 * stand-in never loads one itself, so in a process without any libcuda.so.1 every registration keeps
 * its own address, as before this file existed. A libcuda.so.1 that is not the stand-in (NVIDIA's) has
 * no contract. Its device memory cannot be reached from the host, so a registration of it is refused with
 * EFAULT, as the kernel refuses device memory without a peer-memory or DMA-BUF path; host memory, including
 * memory NVIDIA's driver allocated as pinned host memory, keeps its own address.
 *
 * Refusing at registration, rather than accepting the device address and faulting on it later, is what lets a
 * caller choose another path: libfabric's efa provider registers a CUDA buffer once at start-up to learn
 * whether the device reaches GPU memory (efa_hmem_info_check_p2p_support_cuda), and only a refusal there tells
 * it, and the plugins above it, that it does not.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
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

/*
 * Whether addr is device memory of NVIDIA's driver: a libcuda.so.1 that is loaded and is not the GPU stand-in
 * (it has no contract) says so through cuPointerGetAttribute. Never loads a libcuda.so.1 itself.
 */
static int nvidia_device_memory(const void *addr)
{
	typedef int (*get_attr_fn)(void *data, int attribute, unsigned long long ptr);
	enum { CU_POINTER_ATTRIBUTE_MEMORY_TYPE = 2, CU_MEMORYTYPE_DEVICE = 2 };	/* cuda.h */
	static get_attr_fn get_attr;
	static int not_nvidia;
	unsigned int type = 0;
	get_attr_fn f;
	void *h;

#ifdef SD_MUTATION_ACCEPT_NVIDIA_MEMORY
	/* Wrong on purpose, for the CI's control: accepts NVIDIA's device memory by its address, as before. */
	(void)addr; (void)get_attr; (void)not_nvidia; (void)type; (void)f; (void)h;
	return 0;
#endif
	if (__atomic_load_n(&not_nvidia, __ATOMIC_RELAXED))
		return 0;
	if (!(f = __atomic_load_n(&get_attr, __ATOMIC_ACQUIRE))) {
		h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
		if (!h)
			return 0;	/* not loaded yet: look again at the next registration */
		if (dlsym(h, SRDSIM_GPU_CONTRACT_SYMBOL)) {
			dlclose(h);	/* the stand-in, whose contract is the only way its memory is reached */
			__atomic_store_n(&not_nvidia, 1, __ATOMIC_RELAXED);
			return 0;
		}
		f = (get_attr_fn)dlsym(h, "cuPointerGetAttribute");
		dlclose(h);
		if (!f) {
			__atomic_store_n(&not_nvidia, 1, __ATOMIC_RELAXED);
			return 0;
		}
		__atomic_store_n(&get_attr, f, __ATOMIC_RELEASE);
	}
	/* fails for memory the driver does not know, which is host memory */
	return f(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, (unsigned long long)(uintptr_t)addr) == 0 &&
	       type == CU_MEMORYTYPE_DEVICE;
}

unsigned char *sd_gpu_pin_va(void *addr, size_t len, int *pinned)
{
	const struct srdsim_gpu_contract_v1 *c = contract();
	void *host;
	int r;

	*pinned = 0;
	if (!c) {
		if (nvidia_device_memory(addr)) {
			sd_log("refusing to register %p+%zu: it is device memory of NVIDIA's driver, which this stand-in "
			       "cannot reach (it reaches GPU memory only through the GPU stand-in, src/gpu)", addr, len);
			errno = EFAULT;
			return NULL;
		}
		return addr;
	}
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
