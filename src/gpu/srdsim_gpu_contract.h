/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The one boundary between the GPU stand-in (src/gpu, libcuda.so.1) and the device stand-in (src/device).
 *
 * The GPU stand-in's device memory is not addressable by host code: a device pointer is an address in a
 * PROT_NONE reservation, as it is to host code on a real machine without coherent GPU memory. What the
 * device stand-in does with a registered device range is what a NIC does with GPU memory through
 * peer-memory or DMA-BUF: it reaches the memory behind the address. This contract is how it gets there.
 *
 * The device stand-in looks the contract up in an already loaded libcuda.so.1 (dlopen RTLD_NOLOAD, then
 * dlsym SRDSIM_GPU_CONTRACT_SYMBOL). It never loads libcuda itself, so a process that has no GPU
 * stand-in behaves exactly as before. A contract whose abi or size does not match is refused, never
 * used in part.
 */
#ifndef SRDSIM_GPU_CONTRACT_H
#define SRDSIM_GPU_CONTRACT_H

#include <stddef.h>
#include <stdint.h>

#define SRDSIM_GPU_CONTRACT_SYMBOL "srdsim_gpu_contract_v1"
#define SRDSIM_GPU_CONTRACT_ABI 1

struct srdsim_gpu_contract_v1 {
	uint32_t abi;		/* SRDSIM_GPU_CONTRACT_ABI */
	uint32_t size;		/* sizeof(struct srdsim_gpu_contract_v1) */
	/*
	 * The host address at which [addr, addr + len) of GPU memory can be read and written, and a pin on
	 * the allocation that lasts until unpin. Returns 0, ENOENT when addr is not GPU device memory (the
	 * caller then uses addr itself), or EFAULT when the range is partly outside one allocation.
	 */
	int (*pin_va)(const void *addr, size_t len, void **host);
	/*
	 * The same for a DMA-BUF file descriptor that cuMemGetHandleForAddressRange returned and that is
	 * still open: the host address of byte offset of it. ENOENT when fd is no such descriptor.
	 */
	int (*pin_dmabuf)(int fd, uint64_t offset, size_t len, void **host);
	/* Ends one pin taken by pin_va or pin_dmabuf, given the host address it returned. */
	void (*unpin)(void *host);
};

#endif
