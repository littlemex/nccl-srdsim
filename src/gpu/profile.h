/* SPDX-License-Identifier: Apache-2.0 */
/*
 * What the GPU stand-in reports a device to be: an NVIDIA B200 as a p6-b200.48xlarge has it.
 *
 * Each value is tagged as the device stand-in's profile.h tags its own: "documented" when NVIDIA's
 * documentation states it for this GPU, "observed" when read on the real machine (profiles/), and
 * "assumed" when neither, to be replaced from a recorded trace (#81). A test whose result depends on an
 * assumed value checks the stand-in's choice, not the GPU's.
 */
#ifndef SRDSIM_GPU_PROFILE_H
#define SRDSIM_GPU_PROFILE_H

#define SG_NAME			"NVIDIA B200 (srdsim GPU stand-in)"
#define SG_PCI_DEVICE_ID	0x2901		/* observed: profiles/p6-b200.48xlarge.toml */
#define SG_CC_MAJOR		10		/* documented: B200 is sm_100 */
#define SG_CC_MINOR		0		/* documented */
#define SG_SM_COUNT		148		/* documented */
#define SG_TOTAL_MEM		(183359ULL << 20)	/* assumed: nvidia-smi's 183359 MiB, not recorded here */
#define SG_WARP_SIZE		32		/* documented */
#define SG_MAX_THREADS_PER_BLOCK 1024		/* documented */
#define SG_SHARED_PER_BLOCK	49152		/* documented */
#define SG_SHARED_PER_BLOCK_OPTIN 232448	/* assumed */
#define SG_CLOCK_KHZ		1965000		/* assumed */
#define SG_MEM_CLOCK_KHZ	3996000		/* assumed */
#define SG_BUS_WIDTH		8192		/* assumed */
#define SG_L2_BYTES		(126u << 20)	/* assumed */
/* GPUDirect RDMA: supported, flushable from the host (CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST), no
 * ordering guarantee of remote writes to device memory without a flush. */
#define SG_GDR_SUPPORTED	1		/* assumed */
#define SG_GDR_FLUSH_OPTIONS	1		/* assumed: OPTION_HOST only */
#define SG_GDR_WRITES_ORDERING	0		/* assumed: CU_GPU_DIRECT_RDMA_WRITES_ORDERING_NONE */
#define SG_GDR_WITH_VMM		1		/* assumed */
#define SG_DMA_BUF_SUPPORTED	1		/* assumed; SRDSIM_GPU_DMABUF=0 reports 0 */
/* Granularity of cuMemCreate and of cuMemAlloc's alignment. */
#define SG_GRANULARITY		(2ULL << 20)	/* assumed */
/* The GPU page: memory is backed and pinned for peer access in whole pages of this size (GDRCopy's GPU_PAGE_SIZE,
 * the NVIDIA peer-to-peer page), so cuMemAlloc backs every allocation in whole pages, and a pin of the page that
 * holds a small allocation, which GDRCopy's callers round to, stays inside it.
 * https://github.com/NVIDIA/gdrcopy/blob/c91ad9f178e5fb729fc5b6dc62a77c3bb364d6c9/include/gdrapi.h#L41-L42 */
#define SG_GPU_PAGE_SIZE	(64ULL << 10)	/* documented */

#endif
