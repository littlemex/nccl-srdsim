/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The statements of a PTX function body, one at a time: the one reading of a body that both the census
 * (ptxclosure.c) and the decoder build on, so the two cannot disagree on what a statement is.
 *
 *   label        name ':'
 *   declaration  .reg, .local, .param, .shared, .const or .global, up to ';' (names are the declared ones)
 *   directive    .pragma ... ';'   .loc ... end of line   .callprototype, .calltargets, .branchtargets ... ';'
 *   instruction  [@[!]pred] opcode operands ';'
 *   '{' and '}'  a scope
 *
 * Any other directive in a body is refused (GX_E_PTX), as an unknown top-level statement is: a statement the
 * reader skips without understanding could hide names and instructions from the census.
 */
#ifndef SRDSIM_GPUEXEC_PTXSTMT_H
#define SRDSIM_GPUEXEC_PTXSTMT_H

#include "ptxlex.h"

enum gx_stmt_kind {
	GX_ST_END,
	GX_ST_LABEL,
	GX_ST_DECL,
	GX_ST_DIRECTIVE,
	GX_ST_INSTR,
	GX_ST_OPEN,
	GX_ST_CLOSE,
};

struct gx_stmt {
	enum gx_stmt_kind kind;
	size_t at;			/* the statement's first token */
	size_t word_at, word_n;		/* label: its name; declaration and directive: the directive; instruction: the opcode */
	size_t guard_at, guard_n;	/* instruction: the guard predicate, guard_n 0 when unguarded */
	int guard_negated;
	size_t args_at, args_end;	/* the tokens after word, up to (not including) ';' or the end of the line */
	size_t init_at;			/* declaration: just after its '=', 0 when it has no initializer */
};

/*
 * Reads the next statement of the body that l is positioned in (l->end is the body's closing brace). Returns
 * the statement's kind, or -1 with *why set to a static message naming the problem.
 */
int gx_stmt_next(struct gx_lex *l, struct gx_stmt *st, const char **why);

/*
 * Calls fn for each name a declaration declares (not its type or alignment, not an initializer's names).
 * The lexer is positioned at the statement's arguments and left after them.
 */
void gx_stmt_declared(const char *text, const struct gx_stmt *st, void (*fn)(const char *name, size_t n, void *arg),
		      void *arg);

/*
 * Special registers (%tid.x, %globaltimer, %pm0, %envreg3, ...): the index of s's base name in
 * gx_special_name(), or -1 when s is not one: %tid, %ntid, %ctaid, %nctaid and the cluster ids take exactly
 * one of .x .y .z, the other registers none, %pmN takes N 0-7 and %envregN N 0-31, without a leading zero.
 * *component, when not NULL, is set to .x .y .z as 0 1 2, to the N of %pmN and %envregN, and to -1 otherwise.
 */
int gx_special_index(const char *s, size_t n, int *component);
/* The base name of special register i ("%tid"); NULL past the last. */
const char *gx_special_name(unsigned i);

#endif
