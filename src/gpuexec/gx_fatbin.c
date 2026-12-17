/* SPDX-License-Identifier: Apache-2.0 */
/*
 * gx-fatbin: lists, or extracts, the fatbinary entries of an ELF binary's .nv_fatbin section.
 *
 *   gx-fatbin [-r] FILE            one line per entry: image, entry, kind, arch, compression, sizes (-r: header words)
 *   gx-fatbin -x DIR FILE          writes each PTX entry, uncompressed, as DIR/<image>.<entry>.compute_<arch>.ptx
 *
 * Exit status 0; 2 when the binary has no .nv_fatbin section or the section holds no PTX entry (GX_E_NO_PTX);
 * 3 when an image or an entry cannot be read (GX_E_FATBIN).
 */
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "fatbin.h"

struct walk {
	int image, entry, ptx, raw;
	const char *dir;
};

static int one(const struct gx_fatbin_entry *e, void *arg)
{
	struct walk *w = arg;
	static const char *comp[] = { "none", "lz4", "zstd" };

	printf("image %d entry %d %s arch %u flags 0x%llx %s stored %zu size %zu\n", w->image, w->entry,
	       e->kind == GX_ENTRY_PTX ? "ptx" : "elf", e->arch, (unsigned long long)e->flags, comp[e->comp],
	       e->stored_size, e->size);
	if (w->raw) {
		const unsigned char *h = e->payload - 64;

		for (int i = 0; i < 64; i += 4)
			printf("%s%08x", i ? " " : "  raw ", *(const unsigned *)(h + i));
		printf("\n");
	}
	if (e->kind == GX_ENTRY_PTX) {
		w->ptx++;
		if (w->dir) {
			const char *why = NULL;
			unsigned char *b = gx_fatbin_payload(e, &why);
			char path[4096];
			size_t n;
			FILE *f;

			if (!b) {
				fprintf(stderr, "GX_E_FATBIN image %d entry %d: %s\n", w->image, w->entry, why);
				return 3;
			}
			n = strnlen((const char *)b, e->size);	/* PTX is text; the padding after it is NULs */
			snprintf(path, sizeof(path), "%s/%d.%d.compute_%u.ptx", w->dir, w->image, w->entry, e->arch);
			f = fopen(path, "w");
			if (!f || fwrite(b, 1, n, f) != n || fclose(f)) {
				fprintf(stderr, "%s: %s\n", path, strerror(errno));
				free(b);
				return 1;
			}
			free(b);
		}
	}
	w->entry++;
	return 0;
}

int main(int argc, char **argv)
{
	struct walk w = { 0 };
	int c, fd, r = 0;
	struct stat st;
	const unsigned char *m;
	const Elf64_Ehdr *eh;
	const Elf64_Shdr *sh;
	const char *names;

	while ((c = getopt(argc, argv, "rx:")) != -1) {
		if (c == 'r')
			w.raw = 1;
		else if (c == 'x')
			w.dir = optarg;
		else
			return 1;
	}
	if (optind != argc - 1) {
		fprintf(stderr, "usage: gx-fatbin [-r] [-x DIR] FILE\n");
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
	eh = (const Elf64_Ehdr *)m;
	if ((size_t)st.st_size < sizeof(*eh) || memcmp(eh->e_ident, ELFMAG, SELFMAG) || eh->e_ident[EI_CLASS] != ELFCLASS64 ||
	    eh->e_shoff + (uint64_t)eh->e_shnum * sizeof(*sh) > (uint64_t)st.st_size || eh->e_shstrndx >= eh->e_shnum) {
		fprintf(stderr, "%s: not a 64-bit ELF file\n", argv[optind]);
		return 1;
	}
	sh = (const Elf64_Shdr *)(m + eh->e_shoff);
	if (sh[eh->e_shstrndx].sh_offset + sh[eh->e_shstrndx].sh_size > (uint64_t)st.st_size) {
		fprintf(stderr, "%s: section names beyond the file\n", argv[optind]);
		return 1;
	}
	names = (const char *)m + sh[eh->e_shstrndx].sh_offset;
	for (int i = 0; i < eh->e_shnum && !r; i++) {
		const unsigned char *p, *end;

		if (sh[i].sh_name >= sh[eh->e_shstrndx].sh_size ||
		    strncmp(names + sh[i].sh_name, ".nv_fatbin", sh[eh->e_shstrndx].sh_size - sh[i].sh_name) ||
		    sh[i].sh_type == SHT_NOBITS)
			continue;
		if (sh[i].sh_offset + sh[i].sh_size > (uint64_t)st.st_size) {
			fprintf(stderr, "GX_E_FATBIN: .nv_fatbin beyond the file\n");
			return 3;
		}
		p = m + sh[i].sh_offset;
		end = p + sh[i].sh_size;
		/* images follow each other, each aligned to 8 bytes; what is between them is padding of zeros */
		while (p + 16 <= end && !r) {
			size_t n = gx_fatbin_image_size(p, (size_t)(end - p));
			const char *why = NULL;

			if (!n) {
				if (*(const uint64_t *)p == 0) {
					p += 8;
					continue;
				}
				fprintf(stderr, "GX_E_FATBIN at section offset %zu: not an image\n",
					(size_t)(p - (m + sh[i].sh_offset)));
				return 3;
			}
			w.entry = 0;
			r = gx_fatbin_entries(p, n, one, &w, &why);
			if (r < 0) {
				fprintf(stderr, "GX_E_FATBIN image %d: %s\n", w.image, why);
				return 3;
			}
			w.image++;
			p += (n + 7) & ~(size_t)7;
		}
	}
	if (r)
		return r;
	if (!w.ptx) {
		fprintf(stderr, "GX_E_NO_PTX: %s carries %d fatbinary images and no PTX entry\n", argv[optind], w.image);
		return 2;
	}
	printf("images %d ptx %d\n", w.image, w.ptx);
	return 0;
}
