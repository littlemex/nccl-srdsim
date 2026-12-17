/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The fatbinary layout is not documented by NVIDIA. It is read here as the CUDA toolkit's own cuobjdump reads
 * it, which CI checks: tests/gpuexec/fatbin_check.sh compares every PTX entry this code extracts with what
 * cuobjdump -xptx extracts, byte for byte, for each compression nvcc writes.
 *
 *   image:  u32 magic (GX_FATBIN_MAGIC), u16 version, u16 header size, u64 size of the entries that follow
 *   entry:  u16 kind, u16 version, u32 header size, u64 padded payload size, u32 compressed size,
 *           u32, u32, u32 arch, u32 address width, u32, u64 flags, u64, u64 uncompressed size;
 *           the payload follows the entry header, and the next entry follows the padded payload
 *
 * A compressed payload is an LZ4 block (flag GX_FLAG_LZ4) or a zstd frame (flag GX_FLAG_ZSTD).
 */
#include <lz4.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>

#include "fatbin.h"

#define GX_FLAG_LZ4	0x0000000000002000ull
#define GX_FLAG_ZSTD	0x0000000000008000ull

static uint16_t rd16(const unsigned char *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static uint32_t rd32(const unsigned char *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const unsigned char *p) { uint64_t v; memcpy(&v, p, 8); return v; }

size_t gx_fatbin_image_size(const void *buf, size_t len)
{
	const unsigned char *p = buf;
	uint64_t hdr, size;

	if (len < 16 || rd32(p) != GX_FATBIN_MAGIC)
		return 0;
	hdr = rd16(p + 6);
	size = rd64(p + 8);
	if (hdr < 16 || hdr > len || size > len - hdr)
		return 0;
	return (size_t)(hdr + size);
}

int gx_fatbin_entries(const void *buf, size_t len, int (*fn)(const struct gx_fatbin_entry *, void *), void *arg,
		      const char **why)
{
	const unsigned char *p = buf, *end;
	size_t total = gx_fatbin_image_size(buf, len);

	if (!total) {
		*why = "not a fatbinary image";
		return -1;
	}
	end = p + total;
	p += rd16(p + 6);
	while (p < end) {
		struct gx_fatbin_entry e;
		uint32_t hdr;
		uint64_t padded;
		int r;

		if ((size_t)(end - p) < 64) {
			*why = "an entry header that does not fit in the image";
			return -1;
		}
		hdr = rd32(p + 4);
		padded = rd64(p + 8);
		if (hdr < 64 || hdr > (size_t)(end - p) || padded > (size_t)(end - p) - hdr) {
			*why = "an entry that does not fit in the image";
			return -1;
		}
		memset(&e, 0, sizeof(e));
		e.kind = rd16(p);
		if (e.kind != GX_ENTRY_PTX && e.kind != GX_ENTRY_ELF) {
			*why = "an entry of unknown kind";
			return -1;
		}
		e.arch = rd32(p + 28);
		e.flags = rd64(p + 40);
		e.payload = p + hdr;
		if (e.flags & GX_FLAG_ZSTD)
			e.comp = GX_COMP_ZSTD;
		else if (e.flags & GX_FLAG_LZ4)
			e.comp = GX_COMP_LZ4;
		else
			e.comp = GX_COMP_NONE;
		if ((e.flags & GX_FLAG_ZSTD) && (e.flags & GX_FLAG_LZ4)) {
			*why = "an entry flagged with two compressions";
			return -1;
		}
		e.stored_size = e.comp == GX_COMP_NONE ? padded : rd32(p + 16);
		e.size = e.comp == GX_COMP_NONE ? padded : rd64(p + 56);
		/* bounds what gx_fatbin_payload allocates from a header it cannot otherwise check */
		if (e.size > GX_FATBIN_MAX_ENTRY) {
			*why = "an entry whose stated size is beyond GX_FATBIN_MAX_ENTRY";
			return -1;
		}
		if (e.stored_size > padded) {
			*why = "a compressed size beyond the entry";
			return -1;
		}
		r = fn(&e, arg);
		if (r)
			return r;
		p += hdr + padded;
	}
	return 0;
}

unsigned char *gx_fatbin_payload(const struct gx_fatbin_entry *e, const char **why)
{
	unsigned char *out = malloc(e->size + 1);

	if (!out) {
		*why = "out of memory";
		return NULL;
	}
	switch (e->comp) {
	case GX_COMP_NONE:
		memcpy(out, e->payload, e->size);
		break;
	case GX_COMP_LZ4:
		if (e->size > INT32_MAX || e->stored_size > INT32_MAX ||
		    LZ4_decompress_safe((const char *)e->payload, (char *)out, (int)e->stored_size, (int)e->size) !=
			    (int)e->size) {
			free(out);
			*why = "an LZ4 payload that does not decompress to its stated size";
			return NULL;
		}
		break;
	case GX_COMP_ZSTD: {
		size_t n = ZSTD_decompress(out, e->size, e->payload, e->stored_size);

		if (ZSTD_isError(n) || n != e->size) {
			free(out);
			*why = "a zstd payload that does not decompress to its stated size";
			return NULL;
		}
		break;
	}
	}
	out[e->size] = 0;
	return out;
}
