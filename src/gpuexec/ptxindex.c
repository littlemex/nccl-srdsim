/* SPDX-License-Identifier: Apache-2.0 */
/* The declaration-level index and link of relocatable PTX modules; see ptxindex.h. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ptxindex.h"
#include "ptxlex.h"

struct gx_ptx_index {
	struct gx_ptx_module *modules;
	unsigned nmodules;
	struct gx_ptx_sym *syms;
	size_t nsyms, cap;
	char *names;			/* every symbol name, NUL-separated */
	size_t names_len, names_cap;
	size_t *name_off;		/* per symbol, into names (pointers are set once building ends) */
	/* name hash: heads[h] is the first symbol with that hash, next[i] the next one */
	long *heads, *next, *chosen;	/* chosen[i]: the program-wide definition of symbol i's name, or -1 */
	size_t nheads;
	char **errors;
	unsigned nerrors;
	char why[256];
};

static uint64_t hash(const char *s, size_t n)
{
	uint64_t h = 1469598103934665603ull;

	for (size_t i = 0; i < n; i++) {
		h ^= (unsigned char)s[i];
		h *= 1099511628211ull;
	}
	return h;
}

static void *xrealloc(void *p, size_t n)
{
	void *q = realloc(p, n ? n : 1);

	if (!q) {
		fprintf(stderr, "gpuexec: out of memory\n");
		abort();
	}
	return q;
}

static void add_sym(struct gx_ptx_index *ix, const char *name, size_t n, const struct gx_ptx_sym *proto)
{
	if (ix->nsyms == ix->cap) {
		ix->cap = ix->cap ? 2 * ix->cap : 1024;
		ix->syms = xrealloc(ix->syms, ix->cap * sizeof(*ix->syms));
		ix->name_off = xrealloc(ix->name_off, ix->cap * sizeof(*ix->name_off));
	}
	if (ix->names_len + n + 1 > ix->names_cap) {
		while (ix->names_len + n + 1 > ix->names_cap)
			ix->names_cap = ix->names_cap ? 2 * ix->names_cap : 1 << 16;
		ix->names = xrealloc(ix->names, ix->names_cap);
	}
	memcpy(ix->names + ix->names_len, name, n);
	ix->names[ix->names_len + n] = 0;
	ix->name_off[ix->nsyms] = ix->names_len;
	ix->names_len += n + 1;
	ix->syms[ix->nsyms++] = *proto;
}

static int fail(struct gx_ptx_index *ix, const char **why, unsigned m, size_t at, const char *what)
{
	const struct gx_ptx_module *mod = &ix->modules[m];
	unsigned line = 1;

	for (size_t i = 0; i < at && i < mod->len; i++)
		line += mod->text[i] == '\n';
	snprintf(ix->why, sizeof(ix->why), "GX_E_PTX module %u line %u: %s", m, line, what);
	*why = ix->why;
	return -1;
}

/* The size in bytes of a PTX fundamental type token (.b32, .f16x2, ...), 0 when it is not one. */
static size_t type_bytes(const char *w, size_t n)
{
	static const struct { const char *t; size_t b; } T[] = {
		{ ".b8", 1 }, { ".u8", 1 }, { ".s8", 1 }, { ".b16", 2 }, { ".u16", 2 }, { ".s16", 2 }, { ".f16", 2 },
		{ ".bf16", 2 }, { ".b32", 4 }, { ".u32", 4 }, { ".s32", 4 }, { ".f32", 4 }, { ".f16x2", 4 },
		{ ".bf16x2", 4 }, { ".b64", 8 }, { ".u64", 8 }, { ".s64", 8 }, { ".f64", 8 }, { ".b128", 16 },
	};

	for (size_t i = 0; i < sizeof(T) / sizeof(T[0]); i++)
		if (strlen(T[i].t) == n && !memcmp(T[i].t, w, n))
			return T[i].b;
	return 0;
}

/* After .entry or .func: [ (returns) ] name [ (params) ] [performance directives] then '{' body '}' or ';'. */
static int function(struct gx_ptx_index *ix, struct gx_lex *l, unsigned m, enum gx_sym_kind kind,
		    enum gx_linkage link, const char **why)
{
	struct gx_ptx_sym s = { .module = m, .kind = kind, .linkage = link };
	size_t name_at, name_n;

	s.hoff = l->pos;	/* the return parameters, the name and the parameters are the body's own names */
	gx_next(l);
	if (gx_punct(l, '(')) {
		if (gx_skip_balanced(l, '(', ')'))
			return fail(ix, why, m, l->at, "unterminated return parameters");
		gx_next(l);
	}
	if (l->t != GX_T_WORD || memchr(l->s + l->at, '.', l->n) || l->s[l->at] == '%')
		return fail(ix, why, m, l->at, "a function without a name (a PTX identifier has no '.' and no '%')");
	name_at = l->at;
	name_n = l->n;
	for (;;) {
		gx_next(l);
		if (l->t == GX_T_END)
			return fail(ix, why, m, l->at, "a function header without '{' or ';'");
		if (gx_punct(l, '(')) {
			if (gx_skip_balanced(l, '(', ')'))
				return fail(ix, why, m, l->at, "unterminated parameters");
		} else if (gx_punct(l, ';')) {
			s.hlen = l->at - s.hoff;
			break;
		} else if (gx_punct(l, '{')) {
			s.hlen = l->at - s.hoff;
			s.off = l->pos;
			if (gx_skip_balanced(l, '{', '}'))
				return fail(ix, why, m, s.off, "unterminated function body");
			s.len = l->at - s.off;
			s.defined = 1;
			break;
		}
	}
	if (link == GX_LINK_EXTERN && s.defined)
		return fail(ix, why, m, name_at, ".extern function with a body");
	add_sym(ix, l->s + name_at, name_n, &s);
	return 0;
}

/* After a state space (.global, .shared, .const, .local): declarators up to ';'. */
static int variable(struct gx_ptx_index *ix, struct gx_lex *l, unsigned m, enum gx_sym_kind kind,
		    enum gx_linkage link, const char **why)
{
	size_t elem = 0, vec = 1;

	for (;;) {
		struct gx_ptx_sym s = { .module = m, .kind = kind, .linkage = link, .defined = link != GX_LINK_EXTERN };
		size_t name_at = 0, name_n = 0, count = 1;
		int unsized = 0;

		for (;;) {
			gx_next(l);
			if (l->t == GX_T_END)
				return fail(ix, why, m, l->at, "a variable without ';'");
			if (l->t == GX_T_WORD && l->s[l->at] == '.') {
				size_t b = type_bytes(l->s + l->at, l->n);

				if (b)
					elem = b;
				else if (gx_is(l, ".v2"))
					vec = 2;
				else if (gx_is(l, ".v4"))
					vec = 4;
				else if (gx_is(l, ".v8"))
					vec = 8;
				continue;
			}
			if (l->t == GX_T_WORD && !name_n) {
				name_at = l->at;
				name_n = l->n;
				continue;
			}
			if (gx_punct(l, '(')) {	/* .attribute(...) */
				if (gx_skip_balanced(l, '(', ')'))
					return fail(ix, why, m, l->at, "unterminated attribute");
				continue;
			}
			if (gx_punct(l, '[') && name_n) {
				gx_next(l);
				if (gx_punct(l, ']')) {
					unsized = 1;
					continue;
				}
				if (l->t != GX_T_NUM)
					return fail(ix, why, m, l->at, "an array dimension that is not a number");
				count *= strtoull(l->s + l->at, NULL, 0);
				gx_next(l);
				if (!gx_punct(l, ']'))
					return fail(ix, why, m, l->at, "an array dimension without ']'");
				continue;
			}
			if (gx_punct(l, '=') || gx_punct(l, ',') || gx_punct(l, ';'))
				break;
			if (gx_punct(l, '<')) {	/* parameterized names are register-only; never at top level */
				return fail(ix, why, m, l->at, "a parameterized variable name");
			}
		}
		if (!name_n)
			return fail(ix, why, m, l->at, "a variable without a name");
		s.bytes = unsized ? 0 : elem * vec * count;
		if (gx_punct(l, '=')) {
			int depth = 0;

			s.off = l->pos;
			for (;;) {
				gx_next(l);
				if (l->t == GX_T_END)
					return fail(ix, why, m, s.off, "an initializer without ';'");
				if (gx_punct(l, '{'))
					depth++;
				else if (gx_punct(l, '}'))
					depth--;
				else if (!depth && (gx_punct(l, ',') || gx_punct(l, ';')))
					break;
			}
			s.len = l->at - s.off;
		}
		add_sym(ix, l->s + name_at, name_n, &s);
		if (gx_punct(l, ';'))
			return 0;
	}
}

static int number_pair(const char *s, size_t n, unsigned *a, unsigned *b)
{
	char buf[32];

	if (n >= sizeof(buf))
		return -1;
	memcpy(buf, s, n);
	buf[n] = 0;
	return sscanf(buf, "%u.%u", a, b) == 2 ? 0 : -1;
}

static int scan_module(struct gx_ptx_index *ix, unsigned m, const char **why)
{
	struct gx_ptx_module *mod = &ix->modules[m];
	struct gx_lex l = { .s = mod->text, .end = mod->len };

	while (gx_next(&l) != GX_T_END) {
		enum gx_linkage link = GX_LINK_MODULE;

		if (gx_is(&l, ".version")) {
			if (gx_next(&l) != GX_T_NUM || number_pair(l.s + l.at, l.n, &mod->version_major, &mod->version_minor))
				return fail(ix, why, m, l.at, "a .version that is not major.minor");
			continue;
		}
		if (gx_is(&l, ".target")) {
			size_t used = 0;

			do {
				if (gx_next(&l) != GX_T_WORD)
					return fail(ix, why, m, l.at, "a .target without a name");
				if (used + l.n + 2 > sizeof(mod->target))
					return fail(ix, why, m, l.at, "a .target too long");
				if (used)
					mod->target[used++] = ',';
				memcpy(mod->target + used, l.s + l.at, l.n);
				used += l.n;
				mod->target[used] = 0;
				gx_next(&l);
			} while (gx_punct(&l, ','));
			l.pos = l.at;	/* the token after the list belongs to the next statement */
			continue;
		}
		if (gx_is(&l, ".address_size")) {
			if (gx_next(&l) != GX_T_NUM)
				return fail(ix, why, m, l.at, "an .address_size that is not a number");
			mod->address_size = (unsigned)strtoul(l.s + l.at, NULL, 10);
			continue;
		}
		if (gx_is(&l, ".file")) {	/* .file N "name" [, timestamp, size] */
			gx_next(&l);
			gx_next(&l);
			gx_next(&l);
			while (gx_punct(&l, ',')) {
				gx_next(&l);
				gx_next(&l);
			}
			l.pos = l.at;
			continue;
		}
		if (gx_is(&l, ".section")) {
			gx_next(&l);
			gx_next(&l);
			if (!gx_punct(&l, '{') || gx_skip_balanced(&l, '{', '}'))
				return fail(ix, why, m, l.at, "a .section without a body");
			continue;
		}
		if (gx_is(&l, ".pragma")) {
			while (gx_next(&l) != GX_T_END && !gx_punct(&l, ';'))
				;
			continue;
		}
		for (;;) {
			if (gx_is(&l, ".visible"))
				link = GX_LINK_VISIBLE;
			else if (gx_is(&l, ".weak"))
				link = GX_LINK_WEAK;
			else if (gx_is(&l, ".common"))
				link = GX_LINK_COMMON;
			else if (gx_is(&l, ".extern"))
				link = GX_LINK_EXTERN;
			else
				break;
			gx_next(&l);
		}
		if (gx_is(&l, ".entry") || gx_is(&l, ".func")) {
			if (function(ix, &l, m, gx_is(&l, ".entry") ? GX_SYM_ENTRY : GX_SYM_FUNC, link, why))
				return -1;
		} else if (gx_is(&l, ".global") || gx_is(&l, ".shared") || gx_is(&l, ".const") || gx_is(&l, ".local")) {
			enum gx_sym_kind k = gx_is(&l, ".global") ? GX_SYM_GLOBAL :
					     gx_is(&l, ".shared") ? GX_SYM_SHARED :
					     gx_is(&l, ".const") ? GX_SYM_CONST : GX_SYM_LOCAL;

			if (variable(ix, &l, m, k, link, why))
				return -1;
		} else {
			char what[96];

			snprintf(what, sizeof(what), "a top-level statement this reader does not know: %.*s",
				 (int)(l.n < 40 ? l.n : 40), l.s + l.at);
			return fail(ix, why, m, l.at, what);
		}
	}
	if (!mod->version_major || !mod->target[0])
		return fail(ix, why, m, 0, "a module without .version or .target");
	return 0;
}

static void add_error(struct gx_ptx_index *ix, const char *msg)
{
	ix->errors = xrealloc(ix->errors, (ix->nerrors + 1) * sizeof(*ix->errors));
	ix->errors[ix->nerrors] = strdup(msg);
	if (!ix->errors[ix->nerrors])
		abort();
	ix->nerrors++;
}

/* Names, the hash, and the program-wide definition of each name. */
static void finish(struct gx_ptx_index *ix)
{
	ix->nheads = 1;
	while (ix->nheads < 2 * ix->nsyms + 1)
		ix->nheads *= 2;
	ix->heads = xrealloc(NULL, ix->nheads * sizeof(*ix->heads));
	ix->next = xrealloc(NULL, ix->nsyms * sizeof(*ix->next));
	ix->chosen = xrealloc(NULL, ix->nsyms * sizeof(*ix->chosen));
	for (size_t i = 0; i < ix->nheads; i++)
		ix->heads[i] = -1;
	for (size_t i = ix->nsyms; i-- > 0;) {
		size_t h;

		ix->syms[i].name = ix->names + ix->name_off[i];
		h = hash(ix->syms[i].name, strlen(ix->syms[i].name)) & (ix->nheads - 1);
		ix->next[i] = ix->heads[h];
		ix->heads[h] = (long)i;
		ix->chosen[i] = -2;	/* not computed */
	}
	for (size_t i = 0; i < ix->nsyms; i++) {
		long vis = -1, weak = -1, common = -1;
		size_t h;

		if (ix->chosen[i] != -2)
			continue;
		h = hash(ix->syms[i].name, strlen(ix->syms[i].name)) & (ix->nheads - 1);
		for (long j = ix->heads[h]; j >= 0; j = ix->next[j]) {
			const struct gx_ptx_sym *s = &ix->syms[j];

			if (strcmp(s->name, ix->syms[i].name) || !s->defined)
				continue;
			if (s->linkage == GX_LINK_VISIBLE) {
				if (vis >= 0) {
					char msg[512];

					snprintf(msg, sizeof(msg), "GX_E_LINK %s: .visible in modules %u and %u", s->name,
						 ix->syms[vis].module, s->module);
					add_error(ix, msg);
				} else {
					vis = j;
				}
			} else if (s->linkage == GX_LINK_WEAK && weak < 0) {
				weak = j;
			} else if (s->linkage == GX_LINK_COMMON &&
				   (common < 0 || s->bytes > ix->syms[common].bytes ||
				    (s->bytes == ix->syms[common].bytes && s->len && !ix->syms[common].len))) {
				/* the largest; of equal sizes, the first with an initializer */
				common = j;
			}
		}
		long c = vis >= 0 ? vis : weak >= 0 ? weak : common;

		for (long j = ix->heads[h]; j >= 0; j = ix->next[j])
			if (!strcmp(ix->syms[j].name, ix->syms[i].name))
				ix->chosen[j] = c;
	}
}

/* The engine reads one ISA for one target: modules that differ from module 0 in either are refused. */
static int mixed(struct gx_ptx_index *ix, unsigned m, const char **why)
{
	const struct gx_ptx_module *a = &ix->modules[0], *b = &ix->modules[m];

	if (a->version_major == b->version_major && a->version_minor == b->version_minor &&
	    a->address_size == b->address_size && !strcmp(a->target, b->target))
		return 0;
	snprintf(ix->why, sizeof(ix->why), "GX_E_PTX module %u: .version %u.%u .target %.40s .address_size %u, "
		 "module 0: .version %u.%u .target %.40s .address_size %u", m, b->version_major, b->version_minor,
		 b->target, b->address_size, a->version_major, a->version_minor, a->target, a->address_size);
	*why = ix->why;
	return -1;
}

struct gx_ptx_index *gx_ptx_index_build(const struct gx_ptx_module *modules, unsigned n, const char **why)
{
	struct gx_ptx_index *ix = calloc(1, sizeof(*ix));

	if (!ix)
		abort();
	ix->modules = xrealloc(NULL, n * sizeof(*modules));
	memcpy(ix->modules, modules, n * sizeof(*modules));
	ix->nmodules = n;
	for (unsigned m = 0; m < n; m++) {
		ix->modules[m].version_major = ix->modules[m].version_minor = ix->modules[m].address_size = 0;
		ix->modules[m].target[0] = 0;
		if (scan_module(ix, m, why) || (m && mixed(ix, m, why))) {
			static __thread char keep[256];

			snprintf(keep, sizeof(keep), "%s", *why);
			*why = keep;
			gx_ptx_index_free(ix);
			return NULL;
		}
	}
	finish(ix);
	return ix;
}

void gx_ptx_index_free(struct gx_ptx_index *ix)
{
	if (!ix)
		return;
	for (unsigned i = 0; i < ix->nerrors; i++)
		free(ix->errors[i]);
	free(ix->errors);
	free(ix->modules);
	free(ix->syms);
	free(ix->names);
	free(ix->name_off);
	free(ix->heads);
	free(ix->next);
	free(ix->chosen);
	free(ix);
}

unsigned gx_ptx_nmodules(const struct gx_ptx_index *ix) { return ix->nmodules; }
const struct gx_ptx_module *gx_ptx_module_at(const struct gx_ptx_index *ix, unsigned m) { return &ix->modules[m]; }
size_t gx_ptx_nsyms(const struct gx_ptx_index *ix) { return ix->nsyms; }
const struct gx_ptx_sym *gx_ptx_sym_at(const struct gx_ptx_index *ix, size_t i) { return &ix->syms[i]; }

const char *gx_ptx_link_error(const struct gx_ptx_index *ix, unsigned i)
{
	return i < ix->nerrors ? ix->errors[i] : NULL;
}

long gx_ptx_resolve(const struct gx_ptx_index *ix, unsigned m, const char *name, size_t n)
{
	size_t h = hash(name, n) & (ix->nheads - 1);
	long any = -1;

	for (long j = ix->heads[h]; j >= 0; j = ix->next[j]) {
		const struct gx_ptx_sym *s = &ix->syms[j];

		if (strlen(s->name) != n || memcmp(s->name, name, n))
			continue;
		if (s->module == m && s->defined && s->linkage == GX_LINK_MODULE)
			return j;
		if (any < 0)
			any = j;
	}
	if (any < 0)
		return -1;
	if (ix->chosen[any] >= 0)
		return ix->chosen[any];
	/* dynamic shared memory: an unsized .extern .shared array is its own definition */
	for (long j = any; j >= 0; j = ix->next[j]) {
		const struct gx_ptx_sym *s = &ix->syms[j];

		if (s->kind == GX_SYM_SHARED && s->linkage == GX_LINK_EXTERN && !s->bytes && strlen(s->name) == n &&
		    !memcmp(s->name, name, n))
			return j;
	}
	return -1;
}

int gx_ptx_builtin(const char *name, size_t n)
{
	static const char *const B[] = { "vprintf", "__assertfail", "malloc", "free" };

	for (size_t i = 0; i < sizeof(B) / sizeof(B[0]); i++)
		if (strlen(B[i]) == n && !memcmp(B[i], name, n))
			return 1;
	return 0;
}
