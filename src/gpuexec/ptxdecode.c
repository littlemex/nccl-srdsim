// SPDX-License-Identifier: Apache-2.0
/*
 * The decoder (ptxdecode.h). The header's parameters, then two passes over the body, both through gx_stmt_next,
 * the reading the census uses: the first finds the labels, the call prototypes and the number of instructions;
 * the second keeps the declarations in their scopes and reads every instruction's operands.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ptxdecode.h"
#include "ptxlex.h"
#include "ptxstmt.h"

/* The form table, generated from forms.tsv by tools/gx_forms.py (sorted by form string). */
static const struct gx_form FORMS[] = {
#include "forms.inc"
};
#define NFORMS (sizeof(FORMS) / sizeof(FORMS[0]))

size_t gx_nforms(void)
{
	return NFORMS;
}

const struct gx_form *gx_form_at(size_t i)
{
	return i < NFORMS ? &FORMS[i] : NULL;
}

static int cmp_form(const char *s, size_t n, const char *f)
{
	int c = strncmp(s, f, n);

	return c ? c : (f[n] ? -1 : 0);
}

const struct gx_form *gx_form_find(const char *s, size_t n)
{
	size_t lo = 0, hi = NFORMS;

	while (lo < hi) {
		size_t mid = lo + (hi - lo) / 2;
		int c = cmp_form(s, n, FORMS[mid].form);

		if (!c)
			return &FORMS[mid];
		if (c < 0)
			hi = mid;
		else
			lo = mid + 1;
	}
	return NULL;
}

static void *xrealloc(void *p, size_t n)
{
	p = realloc(p, n ? n : 1);
	if (!p)
		abort();
	return p;
}

#define GROW(arr, n, cap)                                                   \
	do {                                                                \
		if ((n) == (cap)) {                                         \
			(cap) = (cap) ? 2 * (cap) : 64;                     \
			(arr) = xrealloc((arr), (cap) * sizeof(*(arr)));   \
		}                                                           \
	} while (0)

/* Labels and prototypes: a function-wide map from name to index, open addressing. */
struct map {
	const char **k;
	size_t *kn;
	uint32_t *v;
	uint8_t *proto;
	size_t cap, n;
};

static uint64_t h64(const char *s, size_t n)
{
	uint64_t h = 1469598103934665603ull;

	for (size_t i = 0; i < n; i++) {
		h ^= (unsigned char)s[i];
		h *= 1099511628211ull;
	}
	return h;
}

static long map_get(const struct map *m, const char *s, size_t n, int *proto)
{
	if (!m->cap)
		return -1;
	for (size_t i = h64(s, n) & (m->cap - 1);; i = (i + 1) & (m->cap - 1)) {
		if (!m->k[i])
			return -1;
		if (m->kn[i] == n && !memcmp(m->k[i], s, n)) {
			if (proto)
				*proto = m->proto[i];
			return m->v[i];
		}
	}
}

static int map_put(struct map *m, const char *s, size_t n, uint32_t v, int proto)
{
	if (2 * (m->n + 1) > m->cap) {
		struct map g = { 0 };

		g.cap = m->cap ? 2 * m->cap : 64;
		g.k = calloc(g.cap, sizeof(*g.k));
		g.kn = calloc(g.cap, sizeof(*g.kn));
		g.v = calloc(g.cap, sizeof(*g.v));
		g.proto = calloc(g.cap, sizeof(*g.proto));
		if (!g.k || !g.kn || !g.v || !g.proto)
			abort();
		for (size_t i = 0; i < m->cap; i++)
			if (m->k[i])
				map_put(&g, m->k[i], m->kn[i], m->v[i], m->proto[i]);
		free(m->k);
		free(m->kn);
		free(m->v);
		free(m->proto);
		*m = g;
	}
	for (size_t i = h64(s, n) & (m->cap - 1);; i = (i + 1) & (m->cap - 1)) {
		if (!m->k[i]) {
			m->k[i] = s;
			m->kn[i] = n;
			m->v[i] = v;
			m->proto[i] = (uint8_t)proto;
			m->n++;
			return 0;
		}
		if (m->kn[i] == n && !memcmp(m->k[i], s, n))
			return -1;	/* a label defined twice */
	}
}

static void map_free(struct map *m)
{
	free(m->k);
	free(m->kn);
	free(m->v);
	free(m->proto);
}

/*
 * A declared name in scope: a register or a range of them (%r<120> declares %r0 to %r119), or a variable of
 * the frame (.local, .param), each visible from its declaration to the end of its brace scope.
 */
struct name {
	const char *s;
	size_t n;
	int range;		/* register: a prefix with count slots */
	uint32_t count;
	int frame;		/* a .local or .param variable */
	enum gx_space space;
	uint32_t slot;		/* register: the first slot */
	uint16_t width;
	size_t off, bytes;	/* frame variable: its offset in the frame and its size */
	unsigned depth;
};

/* The operands of one instruction, built before they are appended: the top level, then their elements. */
#define GX_MAX_TOP 16
#define GX_MAX_SUB 96
struct opbuf {
	struct gx_operand top[GX_MAX_TOP], sub[GX_MAX_SUB];
	size_t ntop, nsub;
};

struct dec {
	struct gx_ptx_index *ix;
	const struct gx_ptx_sym *fs;
	const struct gx_ptx_module *mod;
	const char *text;
	struct map labels;
	struct name *names;
	size_t nnames, capnames;
	unsigned depth;
	size_t frame_cur;	/* the frame bytes the open scopes have placed */
	size_t *fstack;		/* frame_cur at each open '{' */
	size_t capfstack;
	struct opbuf b;
	struct gx_dfunc *d;
	size_t capinsns, capops, capregs, capparams, capprotos;
	const char *why;
	size_t at;		/* the statement being read, for messages */
	const char *missing;	/* the first instruction whose form has no row, read past */
	size_t missing_at;
};

static int fail(struct dec *x, const char *why)
{
	if (!x->why)
		x->why = why;
	return -1;
}

/* Bits of a PTX fundamental type (.b32, .pred, .f16x2), 0 when the word is not one. */
static unsigned type_bits(const char *s, size_t n)
{
	static const struct { const char *t; unsigned bits; } T[] = {
		{ ".pred", 1 }, { ".b8", 8 }, { ".b16", 16 }, { ".b32", 32 }, { ".b64", 64 }, { ".b128", 128 },
		{ ".s8", 8 }, { ".s16", 16 }, { ".s32", 32 }, { ".s64", 64 }, { ".u8", 8 }, { ".u16", 16 },
		{ ".u32", 32 }, { ".u64", 64 }, { ".f16", 16 }, { ".f16x2", 32 }, { ".bf16", 16 }, { ".bf16x2", 32 },
		{ ".f32", 32 }, { ".f64", 64 },
	};

	for (size_t i = 0; i < sizeof(T) / sizeof(T[0]); i++)
		if (strlen(T[i].t) == n && !memcmp(T[i].t, s, n))
			return T[i].bits;
	return 0;
}

/* The decimal index after a range's prefix: digits only, no leading zero (%r01 is not %r1), -1 otherwise. */
static int64_t reg_index(const char *s, size_t n)
{
	uint64_t v = 0;

	if (!n || (s[0] == '0' && n > 1))
		return -1;
	for (size_t i = 0; i < n; i++) {
		if (s[i] < '0' || s[i] > '9' || v > UINT32_MAX)
			return -1;
		v = v * 10 + (uint64_t)(s[i] - '0');
	}
	return v > UINT32_MAX ? -1 : (int64_t)v;
}

static const struct name *lookup(const struct dec *x, const char *s, size_t n, uint32_t *slot)
{
	for (size_t i = x->nnames; i-- > 0;) {
		const struct name *e = &x->names[i];
		int64_t v;

		if (!e->range) {
			if (e->n == n && !memcmp(e->s, s, n)) {
				*slot = e->slot;
				return e;
			}
			continue;
		}
		if (n > e->n && !memcmp(e->s, s, e->n) && (v = reg_index(s + e->n, n - e->n)) >= 0 &&
		    v < e->count) {
			*slot = e->slot + (uint32_t)v;
			return e;
		}
	}
	return NULL;
}

static uint32_t new_regs(struct dec *x, uint32_t count, uint16_t width)
{
	struct gx_dfunc *d = x->d;
	uint32_t first = (uint32_t)d->nregs;

	for (uint32_t i = 0; i < count; i++) {
		GROW(d->reg_width, d->nregs, x->capregs);
		d->reg_width[d->nregs++] = width;
	}
	return first;
}

/* A name in the innermost scope; a second declaration of the same name in one scope is refused. */
static int add_name(struct dec *x, const struct name *e)
{
	for (size_t i = x->nnames; i-- > 0 && x->names[i].depth == x->depth;)
		if (x->names[i].n == e->n && !memcmp(x->names[i].s, e->s, e->n))
			return fail(x, "GX_E_PTX: a name declared twice in one scope");
	GROW(x->names, x->nnames, x->capnames);
	x->names[x->nnames] = *e;
	x->names[x->nnames].depth = x->depth;
	x->nnames++;
	return 0;
}

/* The unsigned decimal or hex number of a NUM token up to max, -1 when it is not one. */
static int64_t count_number(const struct gx_lex *l, uint64_t max)
{
	char buf[32], *end;
	unsigned long long v;

	if (l->t != GX_T_NUM || l->n >= sizeof(buf))
		return -1;
	memcpy(buf, l->s + l->at, l->n);
	buf[l->n] = 0;
	errno = 0;
	v = strtoull(buf, &end, 0);
	return *end || errno || v > max ? -1 : (int64_t)v;
}

#define GX_MAX_FRAME (1ull << 40)	/* bytes of one frame variable, or of the frame */

static int is_space_word(const struct gx_lex *l)
{
	return gx_is(l, ".global") || gx_is(l, ".const") || gx_is(l, ".shared") || gx_is(l, ".local");
}

/* Places one variable of bytes at align in the innermost scope, and names it. */
static int place(struct dec *x, const char *s, size_t n, enum gx_space space, size_t bytes, size_t align, int param,
		 int ret)
{
	struct gx_dfunc *d = x->d;
	struct name e = { 0 };
	size_t off = (x->frame_cur + align - 1) & ~(align - 1);

	if (off + bytes > GX_MAX_FRAME)
		return fail(x, "GX_E_PTX: a frame larger than this decoder takes");
	x->frame_cur = off + bytes;
	if (x->frame_cur > d->frame_bytes)
		d->frame_bytes = x->frame_cur;
	if (align > d->frame_align)
		d->frame_align = align;
	if (param) {
		GROW(d->params, d->nparams, x->capparams);
		d->params[d->nparams++] = (struct gx_param){ .off = off, .bytes = bytes, .align = align,
							     .ret = (uint8_t)ret };
	}
	e.s = s;
	e.n = n;
	e.frame = 1;
	e.space = space;
	e.off = off;
	e.bytes = bytes;
	return add_name(x, &e);
}

/*
 * Variables of the frame, in a declaration of the body or a parameter of the header:
 *   .param|.local [.align A] [.v2|.v4] .type [.ptr [.space] [.align P]] name [N]... [, name [N]...]...
 * The words may come in any order. After .ptr, a space and an .align describe what a kernel parameter points
 * to, not the parameter, so they change no layout. l is positioned after the space directive. A body
 * declaration (list) may name several variables and must end at ';' or the end; a header parameter is one
 * variable and leaves l at its ',' or ')'.
 */
static int frame_var(struct dec *x, struct gx_lex *l, enum gx_space space, int list, int ret)
{
	size_t align = 0, elem = 0, vec = 1;
	int ptr = 0;

	for (;;) {
		if (gx_next(l) == GX_T_END)
			return fail(x, "GX_E_PTX: a frame variable without a name");
		if (gx_is(l, ".align")) {
			int64_t a;

			gx_next(l);
			if ((a = count_number(l, 1u << 16)) <= 0 || (a & (a - 1)))
				return fail(x, "GX_E_PTX: an .align that is not a power of two");
			if (!ptr) {
				if (align)
					return fail(x, "GX_E_PTX: a frame variable with two .align");
				align = (size_t)a;
			}
		} else if (gx_is(l, ".ptr")) {
			if (space != GX_SP_PARAM || ptr || list)
				return fail(x, "GX_E_PTX: a .ptr that is not on a header parameter");
			ptr = 1;
		} else if (ptr && is_space_word(l)) {
			continue;
		} else if (gx_is(l, ".v2") || gx_is(l, ".v4")) {
			if (vec != 1)
				return fail(x, "GX_E_PTX: a frame variable with two vector widths");
			vec = gx_is(l, ".v2") ? 2 : 4;
		} else if (l->t == GX_T_WORD && l->s[l->at] == '.') {
			unsigned b = type_bits(l->s + l->at, l->n);

			if (!b || elem)
				return fail(x, "GX_E_PTX: a frame variable qualifier this decoder does not know");
			elem = b == 1 ? 1 : b / 8;
		} else if (l->t == GX_T_WORD) {
			break;
		} else {
			return fail(x, "GX_E_PTX: a token a frame variable does not take");
		}
	}
	if (!elem)
		return fail(x, "GX_E_PTX: a frame variable without a type");
	elem *= vec;
	if (!align)
		align = elem;
	for (;;) {
		const char *name = l->s + l->at;
		size_t namen = l->n;
		uint64_t count = 1;

		gx_next(l);
		while (gx_punct(l, '[')) {
			int64_t v;

			gx_next(l);
			if (gx_punct(l, ']'))
				return fail(x, "GX_E_PTX: an unsized array in the frame");
			if ((v = count_number(l, GX_MAX_FRAME)) < 0 || __builtin_mul_overflow(count, (uint64_t)v, &count) ||
			    count > GX_MAX_FRAME)
				return fail(x, "GX_E_PTX: an array dimension that is not a number this decoder takes");
			gx_next(l);
			if (!gx_punct(l, ']'))
				return fail(x, "GX_E_PTX: an array dimension without ']'");
			gx_next(l);
		}
		if (count * elem > GX_MAX_FRAME)
			return fail(x, "GX_E_PTX: a frame variable larger than this decoder takes");
		if (place(x, name, namen, space, (size_t)(count * elem), align, !list, ret))
			return -1;
		if (!list)
			return gx_punct(l, ',') || gx_punct(l, ')') ? 0 :
			       fail(x, "GX_E_PTX: a header parameter not followed by ',' or ')'");
		if (l->t == GX_T_END || gx_punct(l, ';'))
			return 0;
		if (!gx_punct(l, ','))
			return fail(x, "GX_E_PTX: a frame variable not followed by ',' or ';'");
		if (gx_next(l) != GX_T_WORD || l->s[l->at] == '.')
			return fail(x, "GX_E_PTX: a ',' in a frame declaration not followed by a name");
	}
}

/* .reg .type name, name<N>, ...; */
static int reg_decl(struct dec *x, struct gx_lex *l)
{
	unsigned bits = 0;
	int want_name = 0;

	while (gx_next(l) != GX_T_END && !gx_punct(l, ';')) {
		struct name e = { 0 };

		if (l->t == GX_T_WORD && l->s[l->at] == '.') {
			if (gx_is(l, ".v2") || gx_is(l, ".v4"))
				return fail(x, "GX_E_PTX: a vector register declaration");
			if (bits || !(bits = type_bits(l->s + l->at, l->n)))
				return fail(x, "GX_E_PTX: a register type this decoder does not know");
			want_name = 1;
			continue;
		}
		if (gx_punct(l, ',') && !want_name) {
			want_name = 1;
			continue;
		}
		if (l->t != GX_T_WORD || !bits || !want_name)
			return fail(x, "GX_E_PTX: a .reg declaration this decoder cannot read");
		want_name = 0;
		e.s = l->s + l->at;
		e.n = l->n;
		e.width = (uint16_t)bits;
		e.count = 1;
		{
			size_t save = l->pos;

			gx_next(l);
			if (gx_punct(l, '<')) {
				int64_t v;

				gx_next(l);
				if ((v = count_number(l, 1u << 24)) < 0)
					return fail(x, "GX_E_PTX: a register range that is not a number this decoder takes");
				gx_next(l);
				if (!gx_punct(l, '>'))
					return fail(x, "GX_E_PTX: a register range without '>'");
				e.range = 1;
				e.count = (uint32_t)v;
			} else {
				l->pos = save;
			}
		}
		e.slot = new_regs(x, e.count, e.width);
		if (add_name(x, &e))
			return -1;
	}
	if (want_name)
		return fail(x, "GX_E_PTX: a .reg declaration without a name");
	return 0;
}

static int declaration(struct dec *x, const struct gx_stmt *st)
{
	struct gx_lex l = { .s = x->text, .pos = st->args_at, .end = st->args_end };
	const char *w = x->text + st->word_at;
	size_t n = st->word_n;

	if (gx_lex_word_is(w, 0, n, ".reg"))
		return reg_decl(x, &l);
	if (st->init_at)
		return fail(x, "GX_E_PTX: an initialized variable inside a function body");
	if (gx_lex_word_is(w, 0, n, ".local"))
		return frame_var(x, &l, GX_SP_LOCAL, 1, 0);
	if (gx_lex_word_is(w, 0, n, ".param"))
		return frame_var(x, &l, GX_SP_PARAM, 1, 0);
	return fail(x, "GX_E_PTX: a declaration inside a function body that is not .reg, .local or .param");
}

/*
 * The header's parameters, each placed in the frame in declaration order: those inside the parentheses before
 * the function's name are return parameters.
 */
static int header(struct dec *x)
{
	struct gx_lex l = { .s = x->text, .pos = x->fs->hoff, .end = x->fs->hoff + x->fs->hlen };
	size_t namen = strlen(x->fs->name);
	int depth = 0, named = 0;

	while (gx_next(&l) != GX_T_END) {
		if (gx_punct(&l, '(')) {
			depth++;
		} else if (gx_punct(&l, ')')) {
			depth--;
		} else if (!depth && l.t == GX_T_WORD && l.n == namen && !memcmp(l.s + l.at, x->fs->name, namen)) {
			named = 1;
		} else if (gx_is(&l, ".param")) {
			if (depth != 1)
				return fail(x, "GX_E_PTX: a header .param outside the parameter parentheses");
			if (frame_var(x, &l, GX_SP_PARAM, 0, !named))
				return -1;
			if (gx_punct(&l, ')'))
				depth--;
		}
	}
	return depth ? fail(x, "GX_E_PTX: a header whose parentheses do not match") : 0;
}

/* An integer or a float bit pattern; *fmt is set to 0 for an integer, 32 or 64 for 0f / 0d. */
static int literal(struct dec *x, const struct gx_lex *l, int neg, int64_t *v, uint8_t *fmt)
{
	char buf[64], *end;
	const char *s = l->s + l->at;
	size_t n = l->n;
	unsigned long long u;

	if (n >= sizeof(buf))
		return fail(x, "GX_E_PTX: a literal too long");
	*fmt = 0;
	if (n > 2 && s[0] == '0' && (s[1] == 'f' || s[1] == 'F' || s[1] == 'd' || s[1] == 'D')) {
		size_t want = s[1] == 'f' || s[1] == 'F' ? 8 : 16;

		if (n - 2 != want || neg)
			return fail(x, "GX_E_PTX: a float literal that is not 0f with 8 or 0d with 16 hex digits");
		for (size_t i = 2; i < n; i++)
			if (!isxdigit((unsigned char)s[i]))
				return fail(x, "GX_E_PTX: a float literal with a digit that is not hex");
		memcpy(buf, s + 2, n - 2);
		buf[n - 2] = 0;
		*v = (int64_t)strtoull(buf, NULL, 16);
		*fmt = (uint8_t)(want * 4);
		return 0;
	}
	memcpy(buf, s, n);
	buf[n] = 0;
	if (n && (buf[n - 1] == 'U' || buf[n - 1] == 'u'))
		buf[--n] = 0;
	if (!n || buf[0] < '0' || buf[0] > '9')
		return fail(x, "GX_E_PTX: a literal this decoder cannot read");
	errno = 0;
	if (n > 2 && buf[0] == '0' && (buf[1] == 'b' || buf[1] == 'B'))
		u = strtoull(buf + 2, &end, 2);
	else
		u = strtoull(buf, &end, 0);
	if (*end || errno)
		return fail(x, "GX_E_PTX: a literal this decoder cannot read, or one wider than 64 bits");
	if (neg && u > (1ull << 63))
		return fail(x, "GX_E_PTX: a negative literal below the 64-bit minimum");
	*v = neg ? (int64_t)(0 - u) : (int64_t)u;
	return 0;
}

static int name_operand(struct dec *x, const struct gx_lex *l, struct gx_operand *o)
{
	const char *s = l->s + l->at;
	size_t n = l->n;
	uint32_t slot;
	const struct name *e;
	int proto = 0;
	long v;

	if (s[0] == '%') {
		int comp;
		int sp = gx_special_index(s, n, &comp);

		if (sp >= 0) {
			o->kind = GX_OP_SPECIAL;
			o->special = (int16_t)sp;
			o->component = (int16_t)comp;
			return 0;
		}
	}
	if (n == 1 && s[0] == '_') {
		o->kind = GX_OP_SINK;
		return 0;
	}
	if ((e = lookup(x, s, n, &slot))) {
		if (e->frame) {
			o->kind = GX_OP_SYM;
			o->space = e->space;
			o->sym = -1;
			o->imm = (int64_t)e->off;
			o->bytes = (uint32_t)(e->bytes > UINT32_MAX ? UINT32_MAX : e->bytes);
		} else {
			o->kind = e->width == 1 ? GX_OP_PRED : GX_OP_REG;
			o->reg = slot;
			o->width = e->width;
		}
		return 0;
	}
	if (s[0] == '%')
		return fail(x, "GX_E_PTX: a register that is not declared in scope");
	if ((v = map_get(&x->labels, s, n, &proto)) >= 0) {
		o->kind = proto ? GX_OP_PROTO : GX_OP_LABEL;
		o->target = (uint32_t)v;
		return 0;
	}
	v = gx_ptx_resolve(x->ix, x->fs->module, s, n);
	if (v < 0) {
		if (!gx_ptx_builtin(s, n))
			return fail(x, "GX_E_PTX: a name that resolves to nothing");
		o->kind = GX_OP_FUNC;	/* an engine built-in */
		o->sym = -1;
		o->name_at = l->at;
		o->name_n = (uint32_t)n;
		return 0;
	}
	switch (gx_ptx_sym_at(x->ix, (size_t)v)->kind) {
	case GX_SYM_ENTRY:
	case GX_SYM_FUNC:
		o->kind = GX_OP_FUNC;
		o->sym = v;
		return 0;
	case GX_SYM_GLOBAL:
		o->space = GX_SP_GLOBAL;
		break;
	case GX_SYM_CONST:
		o->space = GX_SP_CONST;
		break;
	case GX_SYM_SHARED:
		o->space = GX_SP_SHARED;
		break;
	case GX_SYM_LOCAL:
		o->space = GX_SP_LOCAL;	/* a module-scope .local: a symbol of the program, not of the frame */
		break;
	}
	o->kind = GX_OP_SYM;
	o->sym = v;
	return 0;
}

/* An optional "+ N", "- N" or "+-N" after a base; l holds the token after the base and is left after it. */
static int offset(struct dec *x, struct gx_lex *l, int64_t *off)
{
	int neg;
	uint8_t fmt;
	int64_t v;

	if (!gx_punct(l, '+') && !gx_punct(l, '-'))
		return 0;
	neg = gx_punct(l, '-');
	gx_next(l);
	if (!neg && gx_punct(l, '-')) {
		neg = 1;
		gx_next(l);
	}
	if (l->t != GX_T_NUM || literal(x, l, neg, &v, &fmt) || fmt)
		return fail(x, "GX_E_PTX: an offset that is not an integer");
	if (__builtin_add_overflow(*off, v, off))
		return fail(x, "GX_E_PTX: an offset that overflows 64 bits");
	gx_next(l);
	return 0;
}

static int element(struct dec *x, struct gx_lex *l, struct gx_operand *o, int nested);

/* { e, ... } or ( e, ... ): l holds the opener; the elements go to x->b.sub. */
static int group(struct dec *x, struct gx_lex *l, struct gx_operand *o, char close, int nested)
{
	struct opbuf *b = &x->b;

	if (nested)
		return fail(x, "GX_E_PTX: a vector or list inside another");
	o->sub_at = (uint32_t)b->nsub;
	gx_next(l);
	if (gx_punct(l, close)) {
		gx_next(l);
		return 0;
	}
	for (;;) {
		if (b->nsub == GX_MAX_SUB)
			return fail(x, "GX_E_PTX: an instruction with more vector or list elements than this decoder takes");
		if (element(x, l, &b->sub[b->nsub], 1))
			return -1;
		b->nsub++;
		o->sub_n++;
		if (gx_punct(l, close)) {
			gx_next(l);
			return 0;
		}
		if (!gx_punct(l, ','))
			return fail(x, "GX_E_PTX: a vector or list element not followed by ',' or its closer");
		gx_next(l);
	}
}

static void blank(struct gx_operand *o)
{
	memset(o, 0, sizeof(*o));
	o->reg = GX_NOREG;
	o->sym = -1;
	o->special = -1;
	o->component = -1;
}

/* One operand starting at l's current token; l is left at the token after it. */
static int element(struct dec *x, struct gx_lex *l, struct gx_operand *o, int nested)
{
	blank(o);
	if (gx_punct(l, '{')) {
		o->kind = GX_OP_VEC;
		return group(x, l, o, '}', nested);
	}
	if (gx_punct(l, '(')) {
		o->kind = GX_OP_LIST;
		return group(x, l, o, ')', nested);
	}
	if (gx_punct(l, '[')) {
		o->kind = GX_OP_ADDR;
		gx_next(l);
		if (l->t == GX_T_WORD) {
			struct gx_operand base;

			blank(&base);
			if (name_operand(x, l, &base))
				return -1;
			if (base.kind == GX_OP_REG) {
				o->reg = base.reg;
				o->width = base.width;
			} else if (base.kind == GX_OP_SYM) {
				o->space = base.space;
				o->sym = base.sym;
				o->imm = base.imm;
				o->bytes = base.bytes;
			} else {
				return fail(x, "GX_E_PTX: an address whose base is not a register or a variable");
			}
			gx_next(l);
			if (offset(x, l, &o->imm))
				return -1;
		} else if (l->t == GX_T_NUM) {
			uint8_t fmt;

			if (literal(x, l, 0, &o->imm, &fmt) || fmt)
				return fail(x, "GX_E_PTX: an absolute address that is not an integer");
			gx_next(l);
		} else {
			return fail(x, "GX_E_PTX: an address this decoder cannot read");
		}
		if (!gx_punct(l, ']'))
			return fail(x, "GX_E_PTX: an address without ']'");
		gx_next(l);
		return 0;
	}
	if (gx_punct(l, '!')) {
		gx_next(l);
		if (l->t != GX_T_WORD || name_operand(x, l, o) || o->kind != GX_OP_PRED)
			return fail(x, "GX_E_PTX: '!' before something that is not a predicate");
		o->negated = 1;
		gx_next(l);
		return 0;
	}
	if (gx_punct(l, '-') || gx_punct(l, '+') || l->t == GX_T_NUM) {
		int neg = gx_punct(l, '-');

		if (l->t == GX_T_PUNCT)
			gx_next(l);
		if (l->t != GX_T_NUM)
			return fail(x, "GX_E_PTX: a sign without a number");
		o->kind = GX_OP_IMM;
		if (literal(x, l, neg, &o->imm, &o->fmt))
			return -1;
		gx_next(l);
		return 0;
	}
	if (l->t != GX_T_WORD)
		return fail(x, "GX_E_PTX: an operand this decoder cannot read");
	if (name_operand(x, l, o))
		return -1;
	gx_next(l);
	if (o->kind == GX_OP_SYM)
		return offset(x, l, &o->imm);
	return 0;
}

/*
 * One instruction. One whose form has no row is still read, so that a later failure of another kind in the
 * same function is not hidden behind it, and then dropped; the first such instruction is kept in x->missing.
 */
static int instruction(struct dec *x, const struct gx_stmt *st)
{
	struct gx_dfunc *d = x->d;
	struct gx_lex l = { .s = x->text, .pos = st->args_at, .end = st->args_end };
	struct opbuf *b = &x->b;
	const struct gx_form *form = gx_form_find(x->text + st->word_at, st->word_n);
	uint32_t guard = GX_NOREG;
	size_t base;

	if (st->guard_n) {
		const struct name *e = lookup(x, x->text + st->guard_at, st->guard_n, &guard);

		if (!e || e->frame || e->width != 1)
			return fail(x, "GX_E_PTX: a guard that is not a predicate register in scope");
	}
	b->ntop = b->nsub = 0;
	gx_next(&l);
	while (l.t != GX_T_END) {
		struct gx_operand *o;

		if (b->ntop == GX_MAX_TOP)
			return fail(x, "GX_E_PTX: an instruction with more operands than this decoder takes");
		o = &b->top[b->ntop++];
		if (element(x, &l, o, 0))
			return -1;
		if (o->kind == GX_OP_LIST && form && strcmp(form->op, "call"))
			return fail(x, "GX_E_PTX: a parenthesised operand outside a call");
		if (gx_punct(&l, '|')) {	/* setp's two results, %p1|%p2: a vector of two predicates */
			struct gx_operand first = *o;

			if (b->ntop != 1 || first.kind != GX_OP_PRED || first.negated || b->nsub + 2 > GX_MAX_SUB)
				return fail(x, "GX_E_PTX: '|' that does not join two result predicates");
			b->sub[b->nsub] = first;
			gx_next(&l);
			if (element(x, &l, &b->sub[b->nsub + 1], 1) || b->sub[b->nsub + 1].kind != GX_OP_PRED ||
			    b->sub[b->nsub + 1].negated)
				return fail(x, "GX_E_PTX: '|' that does not join two result predicates");
			blank(o);
			o->kind = GX_OP_VEC;
			o->sub_at = (uint32_t)b->nsub;
			o->sub_n = 2;
			b->nsub += 2;
		}
		if (l.t == GX_T_END)
			break;
		if (!gx_punct(&l, ','))
			return fail(x, "GX_E_PTX: an operand not followed by ','");
		if (gx_next(&l) == GX_T_END)
			return fail(x, "GX_E_PTX: a ',' after the last operand");
	}
	if (!form) {
		if (!x->missing) {
			x->missing = "GX_E_UNKNOWN_FORM: an instruction whose form has no row in the form table";
			x->missing_at = st->at;
		}
		return 0;
	}
	GROW(d->insns, d->ninsns, x->capinsns);
	d->insns[d->ninsns] = (struct gx_insn){ .form = form, .guard = guard,
						.guard_negated = (uint8_t)(st->guard_n && st->guard_negated),
						.text_at = st->at };
	base = d->nops;
	d->insns[d->ninsns].op_at = (uint32_t)base;
	d->insns[d->ninsns].op_n = (uint32_t)b->ntop;
	for (size_t i = 0; i < b->ntop + b->nsub; i++) {
		GROW(d->ops, d->nops, x->capops);
		d->ops[d->nops] = i < b->ntop ? b->top[i] : b->sub[i - b->ntop];
		if (i < b->ntop && (d->ops[d->nops].kind == GX_OP_VEC || d->ops[d->nops].kind == GX_OP_LIST))
			d->ops[d->nops].sub_at += (uint32_t)(base + b->ntop);
		d->nops++;
	}
	d->ninsns++;
	return 0;
}

/* "<why> (module M line L in F): <the line>" for the statement at `at`. */
static const char *where(const struct dec *x, const char *what, size_t at)
{
	static __thread char msg[640];
	unsigned line = 1;
	int n = 0;

	for (size_t i = 0; i < at; i++)
		line += x->text[i] == '\n';
	while (n < 100 && at + n < x->mod->len && x->text[at + n] != '\n')
		n++;
	snprintf(msg, sizeof(msg), "%.160s (module %u line %u in %.200s): %.*s", what, x->fs->module, line,
		 x->fs->name, n, x->text + at);
	return msg;
}

/*
 * Pass 1: the labels and the call prototypes, each named by the label before it, and the instruction each
 * label is at. A .branchtargets or .calltargets list is refused: its contents would be needed to run brx.idx
 * or an indirect call by it, and this decoder does not keep them.
 */
static int labels(struct dec *x)
{
	struct gx_lex l = { .s = x->text, .pos = x->fs->off, .end = x->fs->off + x->fs->len };
	struct gx_stmt st;
	struct gx_dfunc *d = x->d;
	uint32_t ninsns = 0;
	const char *pending = NULL;
	size_t pendn = 0, pend_at = 0;
	int k;

	while (memset(&st, 0, sizeof(st)), (k = gx_stmt_next(&l, &st, &x->why)) > GX_ST_END) {
		x->at = st.at;
		if (k == GX_ST_DIRECTIVE && (gx_lex_word_is(x->text, st.word_at, st.word_n, ".calltargets") ||
					     gx_lex_word_is(x->text, st.word_at, st.word_n, ".branchtargets")))
			return fail(x, "GX_E_PTX: a .branchtargets or .calltargets list, which this decoder does not read");
		if (pending) {
			int proto = k == GX_ST_DIRECTIVE &&
				    gx_lex_word_is(x->text, st.word_at, st.word_n, ".callprototype");

			if (map_put(&x->labels, pending, pendn, proto ? (uint32_t)d->nprotos : ninsns, proto)) {
				x->at = pend_at;
				return fail(x, "GX_E_PTX: a label or prototype name defined twice");
			}
			if (proto) {
				GROW(d->protos, d->nprotos, x->capprotos);
				d->protos[d->nprotos++] = st.at;
			}
			pending = NULL;
		}
		if (k == GX_ST_LABEL) {
			pending = x->text + st.word_at;
			pendn = st.word_n;
			pend_at = st.at;
		} else if (k == GX_ST_INSTR) {
			ninsns++;
		}
	}
	if (k < 0)
		return -1;
	if (pending && map_put(&x->labels, pending, pendn, ninsns, 0)) {
		x->at = pend_at;
		return fail(x, "GX_E_PTX: a label or prototype name defined twice");
	}
	return 0;
}

static void open_scope(struct dec *x)
{
	if (x->depth == x->capfstack) {
		x->capfstack = x->capfstack ? 2 * x->capfstack : 16;
		x->fstack = xrealloc(x->fstack, x->capfstack * sizeof(*x->fstack));
	}
	x->fstack[x->depth++] = x->frame_cur;
}

static void close_scope(struct dec *x)
{
	while (x->nnames && x->names[x->nnames - 1].depth == x->depth)
		x->nnames--;
	x->frame_cur = x->fstack[--x->depth];
}

int gx_decode(struct gx_ptx_index *ix, long f, struct gx_dfunc *out, const char **why)
{
	struct dec x;
	struct gx_lex l;
	struct gx_stmt st;
	int k = GX_ST_END;
	enum gx_decode_status rc = GX_DECODE_OK;

	memset(out, 0, sizeof(*out));
	if (f < 0 || (size_t)f >= gx_ptx_nsyms(ix)) {
		*why = "GX_E_PTX: not a symbol of the program";
		return GX_DECODE_PTX;
	}
	memset(&x, 0, sizeof(x));
	x.ix = ix;
	x.fs = gx_ptx_sym_at(ix, (size_t)f);
	x.mod = gx_ptx_module_at(ix, x.fs->module);
	x.text = x.mod->text;
	x.d = out;
	out->sym = f;
	out->frame_align = 1;
	if ((x.fs->kind != GX_SYM_ENTRY && x.fs->kind != GX_SYM_FUNC) || !x.fs->defined) {
		*why = "GX_E_PTX: not a defined function";
		return GX_DECODE_PTX;
	}
	x.at = x.fs->hoff;
	if (header(&x) || labels(&x))
		goto bad;
	l = (struct gx_lex){ .s = x.text, .pos = x.fs->off, .end = x.fs->off + x.fs->len };
	while (memset(&st, 0, sizeof(st)), (k = gx_stmt_next(&l, &st, &x.why)) > GX_ST_END) {
		x.at = st.at;
		switch (k) {
		case GX_ST_OPEN:
			open_scope(&x);
			break;
		case GX_ST_CLOSE:
			if (!x.depth) {
				fail(&x, "GX_E_PTX: '}' without '{'");
				goto bad;
			}
			close_scope(&x);
			break;
		case GX_ST_DECL:
			if (declaration(&x, &st))
				goto bad;
			break;
		case GX_ST_INSTR:
			if (instruction(&x, &st))
				goto bad;
			break;
		default:	/* labels were placed in pass 1; directives change no instruction */
			break;
		}
	}
	if (k < 0)
		goto bad;
	if (x.depth) {
		fail(&x, "GX_E_PTX: '{' without '}'");
		goto bad;
	}
	if (x.missing) {
		*why = where(&x, x.missing, x.missing_at);
		rc = GX_DECODE_UNKNOWN_FORM;
		goto out;
	}
	map_free(&x.labels);
	free(x.names);
	free(x.fstack);
	return GX_DECODE_OK;
bad:
	*why = where(&x, x.why ? x.why : "GX_E_PTX", x.at);
	rc = GX_DECODE_PTX;
out:
	map_free(&x.labels);
	free(x.names);
	free(x.fstack);
	gx_dfunc_free(out);
	return rc;
}

void gx_dfunc_free(struct gx_dfunc *d)
{
	free(d->insns);
	free(d->ops);
	free(d->reg_width);
	free(d->params);
	free(d->protos);
	memset(d, 0, sizeof(*d));
}
