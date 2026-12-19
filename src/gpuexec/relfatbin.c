/* SPDX-License-Identifier: Apache-2.0 */
/* The relocatable device code of an ELF binary; see relfatbin.h. */
#define _GNU_SOURCE
#include <elf.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>

#include "fatbin.h"
#include "relfatbin.h"

static __thread char msg[256];

static int fail(const char **why, int rc, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static int fail(const char **why, int rc, const char *fmt, ...)
{
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(msg, sizeof(msg), fmt, ap);
	va_end(ap);
	*why = msg;
	return rc;
}

static const unsigned char *section(const unsigned char *m, size_t len, const char *want, size_t *size)
{
	const Elf64_Ehdr *eh = (const Elf64_Ehdr *)m;
	const Elf64_Shdr *sh, *names_sh;
	const char *names;

	if (len < sizeof(*eh) || memcmp(eh->e_ident, ELFMAG, SELFMAG) || eh->e_ident[EI_CLASS] != ELFCLASS64 ||
	    eh->e_shoff > len || (uint64_t)eh->e_shnum * sizeof(*sh) > len - eh->e_shoff ||
	    eh->e_shstrndx >= eh->e_shnum)
		return NULL;
	sh = (const Elf64_Shdr *)(m + eh->e_shoff);
	names_sh = &sh[eh->e_shstrndx];
	if (names_sh->sh_offset > len || names_sh->sh_size > len - names_sh->sh_offset)
		return NULL;
	names = (const char *)m + names_sh->sh_offset;
	for (int i = 0; i < eh->e_shnum; i++) {
		if (sh[i].sh_name >= names_sh->sh_size || sh[i].sh_type == SHT_NOBITS ||
		    strncmp(names + sh[i].sh_name, want, names_sh->sh_size - sh[i].sh_name))
			continue;
		if (sh[i].sh_offset > len || sh[i].sh_size > len - sh[i].sh_offset)
			return NULL;
		*size = sh[i].sh_size;
		return m + sh[i].sh_offset;
	}
	return NULL;
}

struct pick {
	unsigned arch;		/* 0: any */
	struct gx_relfatbin_module *m;
	unsigned archs[16], narchs;
	const char *why;
};

static int entry_fn(const struct gx_fatbin_entry *e, void *arg)
{
	struct pick *p = arg;
	unsigned i;

	if (e->kind != GX_ENTRY_PTX)
		return 0;

	for (i = 0; i < p->narchs && p->archs[i] != e->arch; i++)
		;
	if (i == p->narchs && p->narchs < sizeof(p->archs) / sizeof(p->archs[0]))
		p->archs[p->narchs++] = e->arch;
	if (p->arch && e->arch != p->arch)
		return 0;
	if (p->m->ptx) {
		if (p->m->arch == e->arch)
			return fail(&p->why, GX_RELFATBIN_FATBIN, "GX_E_FATBIN: an image carries two PTX entries for "
				    "compute_%u", e->arch);
		return 0;	/* another architecture; refused by the caller when none was chosen */
	}
	p->m->ptx = (char *)gx_fatbin_payload(e, &p->why);
	if (!p->m->ptx)
		return -1;	/* p->why is the payload's reason */
	p->m->ptx_len = strnlen(p->m->ptx, e->size);
	p->m->arch = e->arch;
	return 0;
}

int gx_relfatbin_read(const void *elf, size_t len, unsigned arch, struct gx_relfatbin_module **mods, unsigned *n,
		      const char **why)
{
	const unsigned char *start, *p, *end;
	struct gx_relfatbin_module *m = NULL;
	unsigned nm = 0, cap = 0;
	size_t secsize = 0;
	int rc = 0;

	*mods = NULL;
	*n = 0;
	start = p = section(elf, len, "__nv_relfatbin", &secsize);
	if (!p)
		return fail(why, GX_RELFATBIN_NO_PTX, "GX_E_NO_PTX: no __nv_relfatbin section");
	end = p + secsize;
	/* images follow each other, each aligned to 8 bytes; what is between them is padding of zeros */
	while (end - p >= 16) {
		size_t size = gx_fatbin_image_size(p, (size_t)(end - p));
		struct pick pk = { .arch = arch };
		int r;

		if (!size) {
			uint64_t z;

			memcpy(&z, p, 8);
			if (!z) {
				p += 8;
				continue;
			}
			rc = fail(why, GX_RELFATBIN_FATBIN, "GX_E_FATBIN at section offset %zu: not an image",
				  (size_t)(p - start));
			goto out;
		}
		if (nm == cap) {
			cap = cap ? 2 * cap : 256;
			m = realloc(m, cap * sizeof(*m));
			if (!m)
				abort();
		}
		memset(&m[nm], 0, sizeof(*m));
		m[nm].image = p;
		m[nm].image_size = size;
		pk.m = &m[nm++];
		r = gx_fatbin_entries(p, size, entry_fn, &pk, &pk.why);
		if (r < 0) {
			rc = fail(why, GX_RELFATBIN_FATBIN, "GX_E_FATBIN module %u: %s", nm - 1, pk.why);
			goto out;
		}
		if (r) {	/* entry_fn's own message, already formatted */
			*why = pk.why;
			rc = r;
			goto out;
		}
		if (!arch && pk.narchs > 1) {
			rc = fail(why, GX_RELFATBIN_NO_PTX, "GX_E_NO_PTX: module %u carries PTX for %u architectures; "
				  "choose one", nm - 1, pk.narchs);
			goto out;
		}
		if (!m[nm - 1].ptx) {
			rc = fail(why, GX_RELFATBIN_NO_PTX, "GX_E_NO_PTX: module %u carries no PTX%s", nm - 1,
				  arch ? " of the architecture chosen" : "");
			goto out;
		}
		if (m[nm - 1].arch != m[0].arch) {
			rc = fail(why, GX_RELFATBIN_NO_PTX, "GX_E_NO_PTX: module %u carries compute_%u, module 0 "
				  "compute_%u; choose one", nm - 1, m[nm - 1].arch, m[0].arch);
			goto out;
		}
		p += (size + 7) & ~(size_t)7;
		if (p > end)
			break;
	}
	if (!nm) {
		rc = fail(why, GX_RELFATBIN_NO_PTX, "GX_E_NO_PTX: __nv_relfatbin holds no image");
		goto out;
	}
	*mods = m;
	*n = nm;
	return 0;
out:
	gx_relfatbin_free(m, nm);
	return rc;
}

void gx_relfatbin_free(struct gx_relfatbin_module *mods, unsigned n)
{
	for (unsigned i = 0; i < n; i++)
		free(mods[i].ptx);
	free(mods);
}

unsigned gx_arch_parse(const char *s)
{
	char *end;
	unsigned long v;

	if (!strncmp(s, "compute_", 8))
		s += 8;
	else if (!strncmp(s, "sm_", 3))
		s += 3;
	errno = 0;
	v = strtoul(s, &end, 10);
	return *s >= '0' && *s <= '9' && !*end && !errno && v && v < 10000 ? (unsigned)v : 0;
}
