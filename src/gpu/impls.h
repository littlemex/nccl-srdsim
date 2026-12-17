/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The driver entry points the GPU stand-in implements: I(API name, ABI version, C function). The ABI
 * version is the one of cudaTypedefs.h's PFN_<API name>_v<version> the function has; driver.c checks
 * the type, and cuGetProcAddress gives the function only to callers that ask for that version or a
 * newer one with no newer ABI. Adding an entry point is adding a line here and its implementation.
 */
#define SG_IMPLS(I) \
	I(cuInit, 2000, cuInit) \
	I(cuDriverGetVersion, 2020, cuDriverGetVersion) \
	I(cuGetErrorName, 6000, cuGetErrorName) \
	I(cuGetErrorString, 6000, cuGetErrorString) \
	I(cuGetExportTable, 3000, cuGetExportTable) \
	I(cuGetProcAddress, 11030, cuGetProcAddress_v1) \
	I(cuGetProcAddress, 12000, cuGetProcAddress_v2) \
	I(cuDeviceGet, 2000, cuDeviceGet) \
	I(cuDeviceGetCount, 2000, cuDeviceGetCount) \
	I(cuDeviceGetName, 2000, cuDeviceGetName) \
	I(cuDeviceTotalMem, 3020, cuDeviceTotalMem) \
	I(cuDeviceGetUuid, 11040, cuDeviceGetUuid) \
	I(cuDeviceGetPCIBusId, 4010, cuDeviceGetPCIBusId) \
	I(cuDeviceGetByPCIBusId, 4010, cuDeviceGetByPCIBusId) \
	I(cuDeviceCanAccessPeer, 4000, cuDeviceCanAccessPeer) \
	I(cuDeviceGetAttribute, 2000, cuDeviceGetAttribute) \
	I(cuDevicePrimaryCtxRetain, 7000, cuDevicePrimaryCtxRetain) \
	I(cuDevicePrimaryCtxRelease, 11000, cuDevicePrimaryCtxRelease) \
	I(cuDevicePrimaryCtxGetState, 7000, cuDevicePrimaryCtxGetState) \
	I(cuDevicePrimaryCtxSetFlags, 11000, cuDevicePrimaryCtxSetFlags) \
	I(cuCtxCreate, 3020, cuCtxCreate_v2) \
	I(cuCtxDestroy, 4000, cuCtxDestroy) \
	I(cuCtxGetCurrent, 4000, cuCtxGetCurrent) \
	I(cuCtxSetCurrent, 4000, cuCtxSetCurrent) \
	I(cuCtxPushCurrent, 4000, cuCtxPushCurrent) \
	I(cuCtxPopCurrent, 4000, cuCtxPopCurrent) \
	I(cuCtxGetDevice, 2000, cuCtxGetDevice) \
	I(cuCtxGetFlags, 7000, cuCtxGetFlags) \
	I(cuCtxSynchronize, 2000, cuCtxSynchronize) \
	I(cuThreadExchangeStreamCaptureMode, 10010, cuThreadExchangeStreamCaptureMode) \
	I(cuMemAlloc, 3020, cuMemAlloc) \
	I(cuMemFree, 3020, cuMemFree) \
	I(cuMemGetAddressRange, 3020, cuMemGetAddressRange) \
	I(cuMemsetD8, 3020, cuMemsetD8) \
	I(cuMemsetD8Async, 3020, cuMemsetD8Async) \
	I(cuMemcpy, 4000, cuMemcpy) \
	I(cuMemcpyAsync, 4000, cuMemcpyAsync) \
	I(cuMemcpyHtoD, 3020, cuMemcpyHtoD) \
	I(cuMemcpyDtoH, 3020, cuMemcpyDtoH) \
	I(cuMemcpyDtoD, 3020, cuMemcpyDtoD) \
	I(cuMemcpyHtoDAsync, 3020, cuMemcpyHtoDAsync) \
	I(cuMemcpyDtoHAsync, 3020, cuMemcpyDtoHAsync) \
	I(cuMemcpyDtoDAsync, 3020, cuMemcpyDtoDAsync) \
	I(cuMemHostAlloc, 2020, cuMemHostAlloc) \
	I(cuMemFreeHost, 2000, cuMemFreeHost) \
	I(cuMemHostRegister, 6050, cuMemHostRegister) \
	I(cuMemHostUnregister, 4000, cuMemHostUnregister) \
	I(cuMemHostGetDevicePointer, 3020, cuMemHostGetDevicePointer) \
	I(cuPointerGetAttribute, 4000, cuPointerGetAttribute) \
	I(cuPointerGetAttributes, 7000, cuPointerGetAttributes) \
	I(cuPointerSetAttribute, 6000, cuPointerSetAttribute) \
	I(cuMemGetHandleForAddressRange, 11070, cuMemGetHandleForAddressRange) \
	I(cuMemCreate, 10020, cuMemCreate) \
	I(cuMemRelease, 10020, cuMemRelease) \
	I(cuMemAddressReserve, 10020, cuMemAddressReserve) \
	I(cuMemAddressFree, 10020, cuMemAddressFree) \
	I(cuMemMap, 10020, cuMemMap) \
	I(cuMemUnmap, 10020, cuMemUnmap) \
	I(cuMemSetAccess, 10020, cuMemSetAccess) \
	I(cuMemGetAllocationGranularity, 10020, cuMemGetAllocationGranularity) \
	I(cuMemRetainAllocationHandle, 11000, cuMemRetainAllocationHandle) \
	I(cuMemGetAllocationPropertiesFromHandle, 10020, cuMemGetAllocationPropertiesFromHandle) \
	I(cuStreamCreate, 2000, cuStreamCreate) \
	I(cuStreamDestroy, 4000, cuStreamDestroy) \
	I(cuStreamSynchronize, 2000, cuStreamSynchronize) \
	I(cuStreamQuery, 2000, cuStreamQuery) \
	I(cuEventCreate, 2000, cuEventCreate) \
	I(cuEventDestroy, 4000, cuEventDestroy) \
	I(cuEventRecord, 2000, cuEventRecord) \
	I(cuEventSynchronize, 2000, cuEventSynchronize) \
	I(cuEventQuery, 2000, cuEventQuery) \
	I(cuFlushGPUDirectRDMAWrites, 11030, cuFlushGPUDirectRDMAWrites)
