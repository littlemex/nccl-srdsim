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
