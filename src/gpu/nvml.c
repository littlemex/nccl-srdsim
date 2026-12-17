/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The GPU stand-in's libnvidia-ml.so.1: the NVML calls libfabric makes (hmem_cuda.c counts the devices
 * through it). The device count is the driver's, read through libcuda.so.1, so the two never disagree.
 * The return codes are NVML's: NVML_SUCCESS 0, NVML_ERROR_UNINITIALIZED 1, NVML_ERROR_INVALID_ARGUMENT 2,
 * NVML_ERROR_DRIVER_NOT_LOADED 9.
 */
#include <cuda.h>

#define EXPORT __attribute__((visibility("default")))

static int initialized;

EXPORT int nvmlInit_v2(void)
{
	if (cuInit(0))
		return 9;
	initialized++;
	return 0;
}

EXPORT int nvmlShutdown(void)
{
	if (!initialized)
		return 1;
	initialized--;
	return 0;
}

EXPORT int nvmlDeviceGetCount_v2(unsigned int *n)
{
	int c;

	if (!n)
		return 2;
	if (!initialized)
		return 1;
	if (cuDeviceGetCount(&c))
		return 9;
	*n = (unsigned int)c;
	return 0;
}

EXPORT const char *nvmlErrorString(int r)
{
	switch (r) {
	case 0: return "Success";
	case 1: return "Uninitialized";
	case 2: return "Invalid Argument";
	case 9: return "Driver Not Loaded";
	default: return "Unknown Error";
	}
}
