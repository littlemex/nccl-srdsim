/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The images nvcc embeds in a binary (.nv_fatbin) and hands to __cudaRegisterFatBinary: a container of PTX and
 * ELF (SASS) entries, each possibly compressed. The engine reads the PTX entries; nothing here runs code.
 */
#ifndef SRDSIM_GPUEXEC_FATBIN_H
#define SRDSIM_GPUEXEC_FATBIN_H

#include <stddef.h>
#include <stdint.h>

#define GX_FATBIN_MAGIC		0xBA55ED50u	/* an image */
#define GX_FATBIN_WRAPPER_MAGIC	0x466243B1u	/* what __cudaRegisterFatBinary receives, pointing at an image */

/* The largest uncompressed entry accepted; NCCL 2.32's largest PTX entry is about 21 MB. */
#define GX_FATBIN_MAX_ENTRY	(1ull << 32)

enum gx_entry_kind { GX_ENTRY_PTX = 1, GX_ENTRY_ELF = 2 };
enum gx_compression { GX_COMP_NONE, GX_COMP_LZ4, GX_COMP_ZSTD };

struct gx_fatbin_entry {
	enum gx_entry_kind kind;
	unsigned arch;			/* 90 for sm_90 / compute_90 */
	uint64_t flags;
	enum gx_compression comp;
	const unsigned char *payload;	/* as stored, inside the image */
	size_t stored_size;
	size_t size;			/* uncompressed */
};

/* An image's length from its header, or 0 when buf does not start with one that fits in len. */
size_t gx_fatbin_image_size(const void *buf, size_t len);

/*
 * Calls fn for each entry of the image at buf, in order; stops at the first non-zero return and returns it.
 * Returns -1 with *why set when the image is malformed: an entry that does not fit, an unknown kind or
 * compression. Never skips an entry it cannot read.
 */
int gx_fatbin_entries(const void *buf, size_t len, int (*fn)(const struct gx_fatbin_entry *, void *), void *arg,
		      const char **why);

/*
 * The entry's contents, uncompressed, in a new buffer of e->size bytes (plus a NUL), or NULL with *why set when
 * the stored bytes do not decompress to exactly e->size.
 */
unsigned char *gx_fatbin_payload(const struct gx_fatbin_entry *e, const char **why);

#endif
