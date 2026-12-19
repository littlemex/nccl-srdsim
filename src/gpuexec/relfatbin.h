/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The relocatable device code a device-linked ELF binary carries: the fatbinary images of its __nv_relfatbin
 * section, one per object file nvcc -rdc compiled, in link order, and the PTX of one architecture from each.
 * nvlink links these modules at load time; the engine links the same modules (ptxindex.h).
 */
#ifndef SRDSIM_GPUEXEC_RELFATBIN_H
#define SRDSIM_GPUEXEC_RELFATBIN_H

#include <stddef.h>

/* Return codes, also gx-index's exit status. */
#define GX_RELFATBIN_NO_PTX	2	/* no section, no image, or an image without PTX of the architecture */
#define GX_RELFATBIN_FATBIN	3	/* an image that cannot be read */

struct gx_relfatbin_module {
	const unsigned char *image;	/* in the caller's mapping of the file */
	size_t image_size;
	char *ptx;			/* uncompressed and NUL-terminated, owned */
	size_t ptx_len;
	unsigned arch;			/* compute_<arch> */
};

/*
 * Reads every image of the section in the ELF file at elf (len bytes) and the PTX of arch from each (arch 0:
 * the only architecture present; refused when an image carries several, or when two images carry different
 * ones). Returns 0 with *mods (to free with gx_relfatbin_free) and *n set, or a GX_RELFATBIN_* code with *why
 * set to a message owned by the call's thread.
 */
int gx_relfatbin_read(const void *elf, size_t len, unsigned arch, struct gx_relfatbin_module **mods, unsigned *n,
		      const char **why);
void gx_relfatbin_free(struct gx_relfatbin_module *mods, unsigned n);

/* A PTX architecture as the tools take it (90, sm_90, compute_90): its number, 0 when s is not one. */
unsigned gx_arch_parse(const char *s);

#endif
