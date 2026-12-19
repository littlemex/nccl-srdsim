/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Device attributes the stand-in reports.
 *
 * Values marked "observed" were read with ibv_devinfo on an EFA device
 * (vendor part 0xefa1). Values marked "assumed" have no hardware record yet
 * and are to be replaced from a recorded hardware profile (#81).
 * SRDSIM_EFA_DEVICE_CAPS overrides SD_EFA_DEVICE_CAPS at run time.
 */
#ifndef SRDSIM_DEVICE_PROFILE_H
#define SRDSIM_DEVICE_PROFILE_H

#define SD_VENDOR_ID		0x1d0f		/* observed */
#define SD_VENDOR_PART_ID	0xefa1		/* observed */
#define SD_HW_VER		0xefa1		/* observed */
#define SD_MAX_MR_SIZE		0x1800000000ULL	/* observed */
#define SD_PAGE_SIZE_CAP	0xfffff000ULL	/* observed */
#define SD_MAX_QP		256		/* observed */
#define SD_MAX_QP_WR		4096		/* observed */
#define SD_MAX_SGE		2		/* observed */
#define SD_MAX_SGE_RD		1		/* observed */
#define SD_MAX_CQ		512		/* observed */
#define SD_MAX_CQE		32768		/* observed */
#define SD_MAX_MR		262144		/* observed */
#define SD_MAX_PD		256		/* observed */
#define SD_MAX_AH		8192		/* observed */
#define SD_NUM_COMP_VECTORS	8		/* observed */
#define SD_VERBS_ABI_VERSION	"6"		/* assumed */
#define SD_PORT_MAX_MSG_SZ	0x22e0		/* observed */

#define SD_EFA_MAX_SQ_WR	4096		/* assumed */
#define SD_EFA_MAX_RQ_WR	32768		/* assumed */
#define SD_EFA_MAX_SQ_SGE	2		/* assumed */
#define SD_EFA_MAX_RQ_SGE	3		/* assumed */
#define SD_EFA_INLINE_BUF_SIZE	32		/* assumed */
#define SD_EFA_MAX_RDMA_SIZE	1073741824u	/* assumed */
/*
 * Capability bits, by value so that older efadv headers that lack the names
 * still build: RDMA_READ (1 << 0), RNR_RETRY (1 << 1), CQ_WITH_SGID (1 << 2),
 * RDMA_WRITE (1 << 3), UNSOLICITED_WRITE_RECV (1 << 4).
 */
#define SD_EFA_DEVICE_CAPS	0x1fu		/* assumed */

/*
 * IBV_QP_RNR_RETRY of 7 resends a message that finds no posted receive without limit; below 7 the requester's
 * send completes with REMOTE_ERROR_RNR (10) once its resends are used up. The stand-in does not resend; it holds
 * a message from a limited requester for as long as those resends take, SD_RNR_HOLD_US, delivers it if a receive
 * is posted meanwhile, and answers RNR otherwise. Recorded on p6-b200 (EFA installer 1.52.0, tests/device/
 * rnr_time.c, #81): after the first send to a peer, the send completes with RNR in a median of 0.084 to 0.113 ms
 * for rnr_retry 0 to 6, growing by about 5 us per resend, so the hold does not depend on rnr_retry here.
 * The first send of a QP to a destination takes much longer to be answered: 33.1 to 40.2 ms, median 38.9 ms,
 * in the first round of each of 8 runs (rnr_retry 0 to 6 and 3 again, each a new process and endpoint pair,
 * #81). So a QP holds the messages of a requester for SD_RNR_FIRST_HOLD_US until it has answered that requester
 * with RNR once. Whether the long first answer belongs to the requester QP, to the pair or to the destination is
 * not recorded; the stand-in keys it on the pair.
 */
#define SD_RNR_RETRY_INFINITE	7
#define SD_RNR_HOLD_US		80
#define SD_RNR_FIRST_HOLD_US	38900

/*
 * How long each control verb takes on a real EFA device, as quantiles (p10, median, p90) in microseconds.
 * Recorded on p6-b200 (rdma-core 65.0, libfabric 2.7.0amzn4.0, tests/device/verbprobe.c, 200 rounds of 1 MiB),
 * on rdmap79s0, the device on the GPU's NUMA node. Registration of GPU memory, by address or by DMA-BUF, takes
 * about what host memory takes. The stand-in waits for a time drawn from these quantiles before it does the verb,
 * so that a verb's effect is seen no earlier than on the device (SRDSIM_VERB_TIME, device.c). Where in the call the
 * device's effect lands is not recorded.
 */
enum sd_verb {
	SD_VERB_CREATE_CQ,
	SD_VERB_CREATE_QP,
	SD_VERB_MODIFY_QP_INIT,
	SD_VERB_MODIFY_QP_RTR,
	SD_VERB_MODIFY_QP_RTS,
	SD_VERB_REG_MR,
	SD_VERB_REG_DMABUF_MR,
	SD_VERB_DEREG_MR,
	SD_VERB_DESTROY_QP,
	SD_VERB_DESTROY_CQ,
	SD_VERB_N
};
#define SD_VERB_TIME_US { \
	[SD_VERB_CREATE_CQ]	 = { 214.2, 264.8, 286.6 },	/* observed */ \
	[SD_VERB_CREATE_QP]	 = { 352.3, 383.7, 429.6 },	/* observed */ \
	[SD_VERB_MODIFY_QP_INIT] = { 270.6, 331.6, 352.7 },	/* observed */ \
	[SD_VERB_MODIFY_QP_RTR]	 = { 275.6, 287.4, 348.3 },	/* observed */ \
	[SD_VERB_MODIFY_QP_RTS]	 = { 274.3, 286.7, 338.2 },	/* observed */ \
	[SD_VERB_REG_MR]	 = { 287.2, 348.3, 379.4 },	/* observed */ \
	[SD_VERB_REG_DMABUF_MR]	 = { 294.6, 315.9, 338.2 },	/* observed */ \
	[SD_VERB_DEREG_MR]	 = { 282.7, 300.7, 361.7 },	/* observed */ \
	[SD_VERB_DESTROY_QP]	 = { 390.6, 444.1, 494.0 },	/* observed */ \
	[SD_VERB_DESTROY_CQ]	 = { 200.4, 261.3, 283.0 },	/* observed */ \
}

#endif
