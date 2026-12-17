/* SPDX-License-Identifier: Apache-2.0 */
/*
 * A libcuda.so.1 with only what tests/device/nvidia_memory.c needs from NVIDIA's driver: cuPointerGetAttribute,
 * answering CU_MEMORYTYPE_DEVICE for one range the test names, and failing for every other address, as the
 * driver fails for memory it does not know. It has no GPU stand-in contract, which is what tells the device
 * stand-in that this is NVIDIA's driver rather than src/gpu.
 */
#include <stdint.h>

#define EXPORT __attribute__((visibility("default")))

static uintptr_t dev_base, dev_len;

EXPORT void fake_nvidia_set_device_range(const void *base, uintptr_t len)
{
	dev_base = (uintptr_t)base;
	dev_len = len;
}

EXPORT int cuPointerGetAttribute(void *data, int attribute, unsigned long long ptr)
{
	enum { CU_POINTER_ATTRIBUTE_MEMORY_TYPE = 2, CU_MEMORYTYPE_DEVICE = 2, CUDA_ERROR_INVALID_VALUE = 1 };

	if (attribute != CU_POINTER_ATTRIBUTE_MEMORY_TYPE || ptr < dev_base || ptr - dev_base >= dev_len)
		return CUDA_ERROR_INVALID_VALUE;
	*(unsigned int *)data = CU_MEMORYTYPE_DEVICE;
	return 0;
}
