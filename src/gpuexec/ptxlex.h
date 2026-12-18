/* SPDX-License-Identifier: Apache-2.0 */
/*
 * PTX tokens, as much of the grammar as the index needs: comments and strings are skipped whole, so a brace
 * or semicolon inside them never counts. A word is a run of [A-Za-z0-9_$%.] that does not start with a
 * digit (directives, opcodes with their modifiers, registers, names); a number starts with a digit and
 * takes letters and dots too (0x1f, 0f3F800000, 9.0); any other character is one punctuation token.
 */
#ifndef SRDSIM_GPUEXEC_PTXLEX_H
#define SRDSIM_GPUEXEC_PTXLEX_H

#include <stddef.h>
#include <string.h>

enum gx_tok { GX_T_END, GX_T_WORD, GX_T_NUM, GX_T_STR, GX_T_PUNCT };

struct gx_lex {
	const char *s;
	size_t pos, end;
	/* the token read last */
	enum gx_tok t;
	size_t at, n;
};

static inline int gx_wordc(char c)
{
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '$' ||
	       c == '%' || c == '.';
}

static inline enum gx_tok gx_next(struct gx_lex *l)
{
	const char *s = l->s;
	size_t p = l->pos;

	for (;;) {
		while (p < l->end && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r' || s[p] == '\f' ||
				      s[p] == '\v' || s[p] == '\0'))
			p++;
		if (p + 1 < l->end && s[p] == '/' && s[p + 1] == '/') {
			while (p < l->end && s[p] != '\n')
				p++;
			continue;
		}
		if (p + 1 < l->end && s[p] == '/' && s[p + 1] == '*') {
			p += 2;
			while (p + 1 < l->end && !(s[p] == '*' && s[p + 1] == '/'))
				p++;
			p = p + 2 < l->end ? p + 2 : l->end;
			continue;
		}
		break;
	}
	l->at = p;
	if (p >= l->end) {
		l->t = GX_T_END;
		l->n = 0;
	} else if (s[p] == '"') {
		size_t q = p + 1;

		while (q < l->end && s[q] != '"') {
			if (s[q] == '\\' && q + 1 < l->end)
				q++;
			q++;
		}
		l->t = GX_T_STR;
		l->n = (q < l->end ? q + 1 : l->end) - p;
	} else if (s[p] >= '0' && s[p] <= '9') {
		size_t q = p;

		while (q < l->end && gx_wordc(s[q]))
			q++;
		l->t = GX_T_NUM;
		l->n = q - p;
	} else if (gx_wordc(s[p])) {
		size_t q = p;

		/* "::" belongs to the word: qualifiers such as .acc::f32 and .L2::cache_hint (a label ends in one ':') */
		while (q < l->end && (gx_wordc(s[q]) || (s[q] == ':' && q + 2 < l->end && s[q + 1] == ':' &&
							   gx_wordc(s[q + 2]))))
			q += s[q] == ':' ? 2 : 1;
		l->t = GX_T_WORD;
		l->n = q - p;
	} else {
		l->t = GX_T_PUNCT;
		l->n = 1;
	}
	l->pos = l->at + l->n;
	return l->t;
}

static inline int gx_is(const struct gx_lex *l, const char *w)
{
	size_t n = strlen(w);

	return l->n == n && !memcmp(l->s + l->at, w, n);
}

/* Whether the n bytes at s + at are the word w. */
static inline int gx_lex_word_is(const char *s, size_t at, size_t n, const char *w)
{
	return strlen(w) == n && !memcmp(s + at, w, n);
}

static inline int gx_punct(const struct gx_lex *l, char c)
{
	return l->t == GX_T_PUNCT && l->s[l->at] == c;
}

/* After an opening '(' '[' or '{' was read: skips to the matching closer, which is then the last token. */
static inline int gx_skip_balanced(struct gx_lex *l, char open, char close)
{
	int depth = 1;

	while (gx_next(l) != GX_T_END) {
		if (gx_punct(l, open))
			depth++;
		else if (gx_punct(l, close) && --depth == 0)
			return 0;
	}
	return -1;
}

#endif
