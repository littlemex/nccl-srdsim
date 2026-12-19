/* SPDX-License-Identifier: Apache-2.0 */
/*
 * gx-check: decodes every defined function of every module, as the engine would before running any of them,
 * and reports what it could not decode and how many instructions of each form status the modules use.
 *
 *   gx-check [-a ARCH] [-f] FILE           the PTX of FILE's __nv_relfatbin section (a device-linked library)
 *   gx-check [-f] MODULE.ptx...            PTX modules, linked in the order given
 *
 *   -a ARCH   the PTX architecture to read, as for gx-index
 *   -f        also prints "form <form> <status> <instructions>" for every form the modules use
 *
 * Prints one line per function that did not decode, then "checked modules M functions F instructions I operands O
 * registers R exec E trap T decode-only D": the instructions of the functions that decoded, by the status of
 * their form's row. Exit status 0 when every function decoded; 6 (GX_E_UNKNOWN_FORM) when the only failures are
 * instructions whose form has no row (a function is read to its end past one, so another failure in it is
 * not hidden); 4 (GX_E_PTX) for any other failure, or when the modules do not index or link; 2 and 3 as
 * gx-index; 1 for usage and I/O errors.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ptxdecode.h"
#include "ptxindex.h"
#include "relfatbin.h"

static const void *map_file(const char *path, size_t *len)
{
	struct stat st;
	void *m;
	int fd = open(path, O_RDONLY);

	if (fd < 0 || fstat(fd, &st)) {
		perror(path);
		exit(1);
	}
	*len = (size_t)st.st_size;
	m = mmap(NULL, *len ? *len : 1, PROT_READ, MAP_PRIVATE, fd, 0);
	if (m == MAP_FAILED) {
		perror("mmap");
		exit(1);
	}
	close(fd);
	return m;
}

static int is_ptx(const char *path)
{
	size_t n = strlen(path);

	return n > 4 && !strcmp(path + n - 4, ".ptx");
}

int main(int argc, char **argv)
{
	const char *why = NULL;
	unsigned arch = 0, nmods = 0;
	int c, forms = 0, rc = 0, bad_ptx = 0, bad_form = 0;
	struct gx_relfatbin_module *mods = NULL;
	struct gx_ptx_module *pm;
	struct gx_ptx_index *ix;
	unsigned long *uses;
	unsigned long nfuncs = 0, ninsns = 0, nops = 0, nregs = 0, by_status[GX_FS_DECODE + 1] = { 0 };

	while ((c = getopt(argc, argv, "a:f")) != -1) {
		if (c == 'a' && (arch = gx_arch_parse(optarg)))
			continue;
		if (c == 'f')
			forms = 1;
		else
			optind = argc + 1;
	}
	if (optind >= argc || (!is_ptx(argv[optind]) && optind != argc - 1)) {
		fprintf(stderr, "usage: gx-check [-a ARCH] [-f] FILE | gx-check [-f] MODULE.ptx...\n");
		return 1;
	}
	if (is_ptx(argv[optind])) {
		nmods = (unsigned)(argc - optind);
		pm = calloc(nmods, sizeof(*pm));
		if (!pm)
			abort();
		for (unsigned i = 0; i < nmods; i++)
			pm[i].text = map_file(argv[optind + i], &pm[i].len);
	} else {
		size_t len;
		const void *m = map_file(argv[optind], &len);

		rc = gx_relfatbin_read(m, len, arch, &mods, &nmods, &why);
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
	}
	ix = gx_ptx_index_build(pm, nmods, &why);
	if (!ix) {
		fprintf(stderr, "%s\n", why);
		return 4;
	}
	for (unsigned i = 0; gx_ptx_link_error(ix, i); i++) {
		fprintf(stderr, "%s\n", gx_ptx_link_error(ix, i));
		bad_ptx = 1;
	}
	uses = calloc(gx_nforms() + 1, sizeof(*uses));
	if (!uses)
		abort();
	for (size_t s = 0; s < gx_ptx_nsyms(ix); s++) {
		const struct gx_ptx_sym *sym = gx_ptx_sym_at(ix, s);
		struct gx_dfunc d;

		if ((sym->kind != GX_SYM_ENTRY && sym->kind != GX_SYM_FUNC) || !sym->defined)
			continue;
		nfuncs++;
		switch (gx_decode(ix, (long)s, &d, &why)) {
		case GX_DECODE_OK:
			break;
		case GX_DECODE_UNKNOWN_FORM:
			printf("%s\n", why);
			bad_form = 1;
			continue;
		default:
			printf("%s\n", why);
			bad_ptx = 1;
			continue;
		}
		ninsns += d.ninsns;
		nops += d.nops;
		nregs += d.nregs;
		for (size_t i = 0; i < d.ninsns; i++) {
			by_status[d.insns[i].form->status]++;
			uses[d.insns[i].form - gx_form_at(0)]++;
		}
		gx_dfunc_free(&d);
	}
	printf("checked modules %u functions %lu instructions %lu operands %lu registers %lu exec %lu trap %lu "
	       "decode-only %lu\n", nmods, nfuncs, ninsns, nops, nregs, by_status[GX_FS_EXEC], by_status[GX_FS_TRAP],
	       by_status[GX_FS_DECODE]);
	if (forms) {
		static const char *const status[GX_FS_DECODE + 1] = { "exec", "trap", "decode" };

		for (size_t i = 0; i < gx_nforms(); i++)
			if (uses[i])
				printf("form %s %s %lu\n", gx_form_at(i)->form, status[gx_form_at(i)->status], uses[i]);
	}
	free(uses);
	gx_ptx_index_free(ix);
	if (mods)
		gx_relfatbin_free(mods, nmods);
	free(pm);
	return bad_ptx ? GX_DECODE_PTX : bad_form ? GX_DECODE_UNKNOWN_FORM : 0;
}
