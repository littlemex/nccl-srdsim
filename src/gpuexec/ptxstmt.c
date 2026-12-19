/* SPDX-License-Identifier: Apache-2.0 */
/* The statements of a PTX function body; see ptxstmt.h. */
#include "ptxstmt.h"

static const char *const declarations[] = { ".reg", ".local", ".param", ".shared", ".const", ".global" };
static const char *const to_semicolon[] = { ".pragma", ".callprototype", ".calltargets", ".branchtargets" };

static int one_of(const struct gx_lex *l, const char *const *v, size_t n)
{
	for (size_t i = 0; i < n; i++)
		if (gx_is(l, v[i]))
			return 1;
	return 0;
}

/* Reads up to ';' at bracket depth 0; args_end is where the ';' starts. */
static int to_end(struct gx_lex *l, struct gx_stmt *st, const char **why)
{
	int depth = 0;

	st->args_at = l->pos;
	for (;;) {
		if (gx_next(l) == GX_T_END) {
			*why = "GX_E_PTX: a statement without ';'";
			return -1;
		}
		if (gx_punct(l, '(') || gx_punct(l, '[') || gx_punct(l, '{'))
			depth++;
		else if (gx_punct(l, ')') || gx_punct(l, ']') || gx_punct(l, '}'))
			depth--;
		else if (!depth && gx_punct(l, ';'))
			break;
		else if (!depth && gx_punct(l, '=') && !st->init_at)
			st->init_at = l->pos;
	}
	st->args_end = l->at;
	return 0;
}

int gx_stmt_next(struct gx_lex *l, struct gx_stmt *st, const char **why)
{
	memset(st, 0, sizeof(*st));
	for (;;) {
		if (gx_next(l) == GX_T_END)
			return st->kind = GX_ST_END;
		if (!gx_punct(l, ';'))
			break;	/* an empty statement */
	}
	st->at = l->at;
	if (gx_punct(l, '{'))
		return st->kind = GX_ST_OPEN;
	if (gx_punct(l, '}'))
		return st->kind = GX_ST_CLOSE;
	if (l->t == GX_T_WORD && l->s[l->at] == '.') {
		st->word_at = l->at;
		st->word_n = l->n;
		if (one_of(l, declarations, sizeof(declarations) / sizeof(declarations[0]))) {
			st->kind = GX_ST_DECL;
			return to_end(l, st, why) ? -1 : (int)st->kind;
		}
		if (one_of(l, to_semicolon, sizeof(to_semicolon) / sizeof(to_semicolon[0]))) {
			st->kind = GX_ST_DIRECTIVE;
			return to_end(l, st, why) ? -1 : (int)st->kind;
		}
		if (gx_is(l, ".loc")) {	/* ends at the end of its line, not at ';' */
			size_t p = l->pos;

			while (p < l->end && l->s[p] != '\n')
				p++;
			st->kind = GX_ST_DIRECTIVE;
			st->args_at = l->pos;
			st->args_end = p;
			l->pos = p;
			return st->kind;
		}
		*why = "GX_E_PTX: a directive this reader does not know inside a function body";
		return -1;
	}
	if (l->t == GX_T_WORD && l->s[l->at] != '%') {
		size_t save = l->pos, at = l->at, n = l->n;

		gx_next(l);
		if (gx_punct(l, ':')) {
			st->word_at = at;
			st->word_n = n;
			return st->kind = GX_ST_LABEL;
		}
		l->pos = save;
		l->at = at;
		l->n = n;
		l->t = GX_T_WORD;
	}
	if (gx_punct(l, '@')) {
		gx_next(l);
		if (gx_punct(l, '!')) {
			st->guard_negated = 1;
			gx_next(l);
		}
		if (l->t != GX_T_WORD) {
			*why = "GX_E_PTX: a guard without a predicate";
			return -1;
		}
		st->guard_at = l->at;
		st->guard_n = l->n;
		gx_next(l);
	}
	if (l->t != GX_T_WORD || l->s[l->at] == '.' || l->s[l->at] == '%') {
		*why = "GX_E_PTX: an instruction that does not start with an opcode";
		return -1;
	}
	st->kind = GX_ST_INSTR;
	st->word_at = l->at;
	st->word_n = l->n;
	return to_end(l, st, why) ? -1 : (int)st->kind;
}

void gx_stmt_declared(const char *text, const struct gx_stmt *st, void (*fn)(const char *name, size_t n, void *arg),
		      void *arg)
{
	struct gx_lex l = { .s = text, .pos = st->args_at, .end = st->args_end };
	int depth = 0;

	while (gx_next(&l) != GX_T_END) {
		if (gx_punct(&l, '(') || gx_punct(&l, '[') || gx_punct(&l, '<'))
			depth++;
		else if (gx_punct(&l, ')') || gx_punct(&l, ']') || gx_punct(&l, '>'))
			depth--;
		else if (!depth && gx_punct(&l, '='))
			return;	/* an initializer follows: its names are uses, not declarations */
		else if (!depth && l.t == GX_T_WORD && l.s[l.at] != '.')
			fn(l.s + l.at, l.n, arg);
	}
}

/*
 * The special registers: a scalar, one with components .x .y .z, or a numbered family (%pm0 to %pm7, %envreg0
 * to %envreg31) whose number is written without a leading zero.
 */
enum { SR_SCALAR, SR_XYZ, SR_NUMBERED };
static const struct { const char *name; unsigned char kind, max; } SPECIAL[] = {
	{ "%tid", SR_XYZ, 0 }, { "%ntid", SR_XYZ, 0 }, { "%ctaid", SR_XYZ, 0 }, { "%nctaid", SR_XYZ, 0 },
	{ "%laneid", SR_SCALAR, 0 }, { "%warpid", SR_SCALAR, 0 }, { "%nwarpid", SR_SCALAR, 0 },
	{ "%smid", SR_SCALAR, 0 }, { "%nsmid", SR_SCALAR, 0 }, { "%gridid", SR_SCALAR, 0 },
	{ "%lanemask_eq", SR_SCALAR, 0 }, { "%lanemask_le", SR_SCALAR, 0 }, { "%lanemask_lt", SR_SCALAR, 0 },
	{ "%lanemask_ge", SR_SCALAR, 0 }, { "%lanemask_gt", SR_SCALAR, 0 }, { "%clock", SR_SCALAR, 0 },
	{ "%clock64", SR_SCALAR, 0 }, { "%clock_hi", SR_SCALAR, 0 }, { "%globaltimer", SR_SCALAR, 0 },
	{ "%globaltimer_lo", SR_SCALAR, 0 }, { "%globaltimer_hi", SR_SCALAR, 0 },
	{ "%dynamic_smem_size", SR_SCALAR, 0 }, { "%total_smem_size", SR_SCALAR, 0 },
	{ "%aggr_smem_size", SR_SCALAR, 0 }, { "%is_explicit_cluster", SR_SCALAR, 0 }, { "%clusterid", SR_XYZ, 0 },
	{ "%nclusterid", SR_XYZ, 0 }, { "%cluster_ctaid", SR_XYZ, 0 }, { "%cluster_nctaid", SR_XYZ, 0 },
	{ "%cluster_ctarank", SR_SCALAR, 0 }, { "%cluster_nctarank", SR_SCALAR, 0 },
	{ "%current_graph_exec", SR_SCALAR, 0 }, { "%reserved_smem_offset_begin", SR_SCALAR, 0 },
	{ "%reserved_smem_offset_end", SR_SCALAR, 0 }, { "%reserved_smem_offset_cap", SR_SCALAR, 0 },
	{ "%reserved_smem_offset_0", SR_SCALAR, 0 }, { "%reserved_smem_offset_1", SR_SCALAR, 0 },
	{ "%pm", SR_NUMBERED, 7 }, { "%envreg", SR_NUMBERED, 31 },
};
#define NSPECIAL (sizeof(SPECIAL) / sizeof(SPECIAL[0]))

const char *gx_special_name(unsigned i)
{
	return i < NSPECIAL ? SPECIAL[i].name : NULL;
}

/* The number after a numbered family's prefix, up to max and without a leading zero; -1 otherwise. */
static int number(const char *s, size_t n, int max)
{
	int v = 0;

	if (!n || (s[0] == '0' && n > 1))
		return -1;
	for (size_t i = 0; i < n; i++) {
		if (s[i] < '0' || s[i] > '9')
			return -1;
		v = v * 10 + (s[i] - '0');
		if (v > max)
			return -1;
	}
	return v;
}

int gx_special_index(const char *s, size_t n, int *component)
{
	size_t base = n;
	int comp = -1;

	for (size_t i = 0; i < n; i++)
		if (s[i] == '.') {
			base = i;
			break;
		}
	if (base < n) {
		if (n - base != 2 || s[base + 1] < 'x' || s[base + 1] > 'z')
			return -1;
		comp = s[base + 1] - 'x';
	}
	for (unsigned i = 0; i < NSPECIAL; i++) {
		size_t k = strlen(SPECIAL[i].name);

		if (SPECIAL[i].kind == SR_NUMBERED) {
			int v;

			if (comp < 0 && base > k && !memcmp(s, SPECIAL[i].name, k) &&
			    (v = number(s + k, base - k, SPECIAL[i].max)) >= 0) {
				if (component)
					*component = v;
				return (int)i;
			}
			continue;
		}
		if (k == base && !memcmp(SPECIAL[i].name, s, base)) {
			if ((comp >= 0) != (SPECIAL[i].kind == SR_XYZ))
				return -1;	/* %tid without a component, %clock.x */
			if (component)
				*component = comp;
			return (int)i;
		}
	}
	return -1;
}
