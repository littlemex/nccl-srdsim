/* SPDX-License-Identifier: Apache-2.0 */
/*
 * gx-index: reads the relocatable fatbinaries of an ELF binary's __nv_relfatbin section (the per-object device
 * code a device-linked library carries), indexes their PTX for one architecture, links it, and prints the
 * census of a closure.
 *
 *   gx-index [-a ARCH] [-m] [-x DIR] FILE
 *   gx-index [-a ARCH] -e ENTRY [-e ENTRY...] [-t TABLE -f ERE] FILE
 *   gx-index [-a ARCH] -E [-t TABLE -f ERE] FILE
 *
 *   -a ARCH   the PTX architecture to read, as 120, compute_120 or sm_120 (default: the only one present;
 *             refused when there are several)
 *   -m        one line per module: index, size of its fatbinary image, FNV-1a of the image, PTX bytes
 *   -x DIR    writes each module's PTX as DIR/<index>.ptx
 *   -e ENTRY  a root of the closure: a symbol name, or a substring that matches exactly one .entry
 *   -E        every defined .entry is a root: the census of all the code a launch can reach
 *   -t TABLE  a variable whose initializer lists functions (NCCL: ncclDevFuncTable); of those, follow only
 *   -f ERE    the names that match this POSIX extended regular expression
 *
 * Exit status 0; 2 when the section is absent or holds no PTX of ARCH (GX_E_NO_PTX); 3 when an image cannot be
 * read (GX_E_FATBIN); 4 when the PTX cannot be indexed (GX_E_PTX) or links with errors (GX_E_LINK); 5 when the
 * closure uses a name that resolves to nothing (GX_E_UNRESOLVED); 1 for usage and I/O errors.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <regex.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ptxindex.h"
#include "relfatbin.h"

static uint64_t fnv64(const void *p, size_t n)
{
	const unsigned char *b = p;
	uint64_t h = 1469598103934665603ull;

	for (size_t i = 0; i < n; i++) {
		h ^= b[i];
		h *= 1099511628211ull;
	}
	return h;
}

static int keep(const char *name, void *arg)
{
	return !regexec(arg, name, 0, NULL, 0);
}

/* 120, compute_120 or sm_120; 0 when s is none of them. */
static const char *kind_name(enum gx_sym_kind k)
{
	static const char *const n[] = { "entry", "func", "global", "shared", "const", "local" };

	return n[k];
}

int main(int argc, char **argv)
{
	const char *table = NULL, *filter = NULL, *why = NULL, *dir = NULL, *entries[64];
	unsigned arch = 0, nentries = 0, nmods = 0;
	int c, fd, list = 0, rc = 0, every = 0;
	struct gx_relfatbin_module *mods;
	struct gx_ptx_module *pm;
	struct gx_ptx_index *ix;
	const unsigned char *m;
	struct stat st;

	while ((c = getopt(argc, argv, "a:me:Et:f:x:")) != -1) {
		if (c == 'a' && (arch = gx_arch_parse(optarg)))
			continue;
		if (c == 'm')
			list = 1;
		else if (c == 'e' && nentries < sizeof(entries) / sizeof(entries[0]))
			entries[nentries++] = optarg;
		else if (c == 'E')
			every = 1;
		else if (c == 't')
			table = optarg;
		else if (c == 'f')
			filter = optarg;
		else if (c == 'x')
			dir = optarg;
		else
			optind = argc + 1;	/* usage */
	}
	if (optind != argc - 1 || (!table != !filter) || (every && nentries)) {
		fprintf(stderr, "usage: gx-index [-a ARCH] [-m] [-x DIR] [-e ENTRY... | -E] [-t TABLE -f ERE] FILE\n");
		return 1;
	}
	fd = open(argv[optind], O_RDONLY);
	if (fd < 0 || fstat(fd, &st)) {
		perror(argv[optind]);
		return 1;
	}
	m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	if (m == MAP_FAILED) {
		perror("mmap");
		return 1;
	}
	rc = gx_relfatbin_read(m, (size_t)st.st_size, arch, &mods, &nmods, &why);
	if (rc) {
		fprintf(stderr, "%s: %s\n", argv[optind], why);
		return rc;
	}
	pm = calloc(nmods, sizeof(*pm));
	if (!pm)
		abort();
	for (unsigned i = 0; i < nmods; i++) {
		pm[i].text = mods[i].ptx;
		pm[i].len = mods[i].ptx_len;
	}
	ix = gx_ptx_index_build(pm, nmods, &why);
	if (!ix) {
		fprintf(stderr, "%s\n", why);
		return 4;
	}
	{
		size_t count[6] = { 0 }, defined = 0;

		for (size_t i = 0; i < gx_ptx_nsyms(ix); i++) {
			count[gx_ptx_sym_at(ix, i)->kind]++;
			defined += gx_ptx_sym_at(ix, i)->defined;
		}
		printf("modules %u arch %u version %u.%u target %s symbols %zu defined %zu entry %zu func %zu global %zu "
		       "shared %zu const %zu local %zu\n", nmods, mods[0].arch, gx_ptx_module_at(ix, 0)->version_major,
		       gx_ptx_module_at(ix, 0)->version_minor, gx_ptx_module_at(ix, 0)->target, gx_ptx_nsyms(ix), defined,
		       count[0], count[1], count[2], count[3], count[4], count[5]);
	}
	for (unsigned i = 0; gx_ptx_link_error(ix, i); i++) {
		fprintf(stderr, "%s\n", gx_ptx_link_error(ix, i));
		rc = 4;
	}
	if (list)
		for (unsigned i = 0; i < nmods; i++)
			printf("module %u %zu %016llx ptx %zu\n", i, mods[i].image_size,
			       (unsigned long long)fnv64(mods[i].image, mods[i].image_size), mods[i].ptx_len);
	for (unsigned i = 0; dir && i < nmods; i++) {
		char path[4096];
		FILE *f;

		snprintf(path, sizeof(path), "%s/%u.ptx", dir, i);
		f = fopen(path, "w");
		if (!f || fwrite(mods[i].ptx, 1, mods[i].ptx_len, f) != mods[i].ptx_len || fclose(f)) {
			fprintf(stderr, "%s: %s\n", path, strerror(errno));
			return 1;
		}
	}
	if (nentries || every) {
		long *roots = calloc(gx_ptx_nsyms(ix) + 1, sizeof(*roots));

		if (!roots)
			abort();
		regex_t re;
		struct gx_closure cl;

		for (unsigned e = 0; e < nentries; e++) {
			long found = gx_ptx_resolve(ix, 0, entries[e], strlen(entries[e]));

			if (found < 0 || gx_ptx_sym_at(ix, (size_t)found)->kind != GX_SYM_ENTRY) {
				found = -1;
				for (size_t i = 0; i < gx_ptx_nsyms(ix); i++) {
					const struct gx_ptx_sym *s = gx_ptx_sym_at(ix, i);

					if (s->kind != GX_SYM_ENTRY || !s->defined || !strstr(s->name, entries[e]))
						continue;
					if (found >= 0 && strcmp(gx_ptx_sym_at(ix, (size_t)found)->name, s->name)) {
						fprintf(stderr, "gx-index: -e %s matches more than one entry\n", entries[e]);
						return 1;
					}
					if (found < 0)
						found = gx_ptx_resolve(ix, s->module, s->name, strlen(s->name));
				}
			}
			if (found < 0) {
				fprintf(stderr, "gx-index: no entry matches %s\n", entries[e]);
				return 1;
			}
			roots[e] = found;
		}
		for (size_t i = 0; every && i < gx_ptx_nsyms(ix); i++)
			if (gx_ptx_sym_at(ix, i)->kind == GX_SYM_ENTRY && gx_ptx_sym_at(ix, i)->defined)
				roots[nentries++] = (long)i;
		if (filter && regcomp(&re, filter, REG_EXTENDED | REG_NOSUB)) {
			fprintf(stderr, "gx-index: -f %s is not an extended regular expression\n", filter);
			return 1;
		}
		if (gx_ptx_closure(ix, roots, nentries, table, filter ? keep : NULL, filter ? &re : NULL, &cl, &why)) {
			fprintf(stderr, "%s\n", why);
			return 4;
		}
		printf("closure functions %zu variables %zu instructions %lu forms %zu direct-calls %lu indirect-calls %lu "
		       "table-entries %zu table-kept %zu builtins %zu unresolved %zu\n", cl.nfuncs, cl.nvars,
		       cl.instructions, cl.nforms, cl.direct_calls, cl.indirect_calls, cl.table_entries, cl.table_kept,
		       cl.nbuiltins, cl.nunresolved);
		for (size_t i = 0; i < cl.nfuncs; i++) {
			const struct gx_ptx_sym *s = gx_ptx_sym_at(ix, (size_t)cl.funcs[i]);

			printf("function %s module %u %s\n", kind_name(s->kind), s->module, s->name);
		}
		for (size_t i = 0; i < cl.nvars; i++) {
			const struct gx_ptx_sym *s = gx_ptx_sym_at(ix, (size_t)cl.vars[i]);

			printf("variable %s module %u bytes %zu %s\n", kind_name(s->kind), s->module, s->bytes, s->name);
		}
		for (size_t i = 0; i < cl.nforms; i++)
			printf("form %s %lu\n", cl.forms[i].form, cl.forms[i].count);
		for (size_t i = 0; i < cl.nspecial; i++)
			printf("special %s\n", cl.special_regs[i]);
		for (size_t i = 0; i < cl.nbuiltins; i++)
			printf("builtin %s\n", cl.builtins[i]);
		for (size_t i = 0; i < cl.nunresolved; i++)
			fprintf(stderr, "GX_E_UNRESOLVED %s\n", cl.unresolved[i]);
		if (cl.nunresolved && !rc)
			rc = 5;
		gx_closure_free(&cl);
		free(roots);
		if (filter)
			regfree(&re);
	}
	gx_ptx_index_free(ix);
	gx_relfatbin_free(mods, nmods);
	free(pm);
	return rc;
}
