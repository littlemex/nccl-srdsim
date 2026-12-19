/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The decoder: one function's PTX body, read once into instructions the executor can run without looking at
 * the text again.
 *
 * Each instruction names its row of the form table (forms.tsv, through the generated forms.inc): the form string
 * is looked up whole, and the row's columns (op, types, space, ...) are what the executor reads. Each operand
 * is one of a few kinds, each read by one rule:
 *
 *   register      a slot of the function's register file, with the width its .reg declares
 *   predicate     a .pred register, possibly negated (!%p1), as a guard or an operand
 *   immediate     an integer (decimal, 0x hex, 0 octal, 0b binary, with a sign) or a float bit pattern
 *                 (0fXXXXXXXX, 0dXXXXXXXXXXXXXXXX)
 *   special       a special register (%tid.x, %globaltimer, %pm3, ...)
 *   address       [base + offset]: base a register, a symbol or nothing, offset an immediate ("+-8" included)
 *   symbol        a variable as a value (mov.u64 %rd1, sym): its space and its offset in that space
 *   vector        { e, ... } of registers, sinks or immediates; also setp's two results %p|%q
 *   label         an instruction of this function
 *   function      a function symbol of the program (direct call, or its address taken)
 *   list          ( e, ... ) of a call's return and argument parameters, only in a call
 *   prototype     a .callprototype of this function, the last operand of an indirect call
 *   sink          '_', a result not kept
 *
 * Decoding checks that every token is one of these kinds and that every name resolves in its scope. It does
 * not check how many operands of which kind a form takes: the form table does not say, and the executor reads
 * the operands of each form by its own rule and refuses what that rule does not take.
 *
 * Declarations are scoped by braces, so the .param and .reg names a call sequence redeclares (param0,
 * retval0) are separate slots, and sibling call sequences reuse the same frame bytes. A symbol is (space,
 * offset): .global and .const are rebased from the module instance, .shared from the block, .local and .param
 * from the frame, so one decoded function is shared by every block and every instance of its module.
 */
#ifndef SRDSIM_GPUEXEC_PTXDECODE_H
#define SRDSIM_GPUEXEC_PTXDECODE_H

#include <stddef.h>
#include <stdint.h>

#include "ptxindex.h"

/* A row of the form table. The columns are those of forms.tsv; lists are comma-separated. */
enum gx_form_status { GX_FS_EXEC, GX_FS_TRAP, GX_FS_DECODE };
struct gx_form {
	const char *form, *op, *words, *types, *space, *order, *scope, *round, *cmp;
	enum gx_form_status status;
	unsigned vec;
};
const struct gx_form *gx_form_find(const char *s, size_t n);
size_t gx_nforms(void);
const struct gx_form *gx_form_at(size_t i);

enum gx_opk {
	GX_OP_REG, GX_OP_PRED, GX_OP_IMM, GX_OP_SPECIAL, GX_OP_ADDR, GX_OP_SYM, GX_OP_VEC, GX_OP_LABEL, GX_OP_FUNC,
	GX_OP_LIST, GX_OP_PROTO, GX_OP_SINK,
};

/* Where a symbol lives, and so what its offset is relative to. */
enum gx_space { GX_SP_NONE, GX_SP_GLOBAL, GX_SP_CONST, GX_SP_SHARED, GX_SP_LOCAL, GX_SP_PARAM };

#define GX_NOREG UINT32_MAX

struct gx_operand {
	enum gx_opk kind;
	uint8_t negated;	/* predicate: !%p */
	uint8_t fmt;		/* immediate: 0 an integer, 32 or 64 the bits of a 0f or 0d float literal */
	uint16_t width;		/* register: the bits its .reg declares */
	uint32_t bytes;		/* frame symbol: the bytes of the variable (0 for a symbol of the program) */
	uint32_t reg;		/* register, predicate, address base register (GX_NOREG when none) */
	enum gx_space space;	/* address with a symbol base, symbol */
	long sym;		/* symbol of the program, function: its index in the program; -1 for a frame
				   variable (space LOCAL or PARAM) and for an engine built-in (vprintf), which is
				   named by name_at, name_n */
	size_t name_at;
	uint32_t name_n;
	int64_t imm;		/* immediate; address and symbol: the offset (a frame symbol's offset included) */
	uint32_t sub_at, sub_n;	/* vector, list: its elements, in the function's operand array */
	uint32_t target;	/* label: the instruction index (ninsns for a label after the last instruction);
				   prototype: its index in protos[] */
	int16_t special, component;	/* special: gx_special_index() and its component: 0-2 for .x-.z, N for
					   %pmN and %envregN, -1 for none */
};

struct gx_insn {
	const struct gx_form *form;
	uint32_t guard;		/* predicate register, GX_NOREG when unguarded */
	uint8_t guard_negated;
	uint32_t op_at, op_n;	/* its operands, in the function's operand array */
	size_t text_at;		/* the instruction's first token in the module's text, for messages */
};

/* A parameter of the function's header, in the frame. */
struct gx_param {
	size_t off, bytes, align;
	uint8_t ret;		/* a return parameter, declared before the function's name */
};

struct gx_dfunc {
	long sym;
	struct gx_insn *insns;
	size_t ninsns;
	struct gx_operand *ops;		/* every operand of every instruction, sub-operands after their parent */
	size_t nops;
	uint16_t *reg_width;		/* per register slot: 1 for .pred, else the declared bits */
	size_t nregs;
	struct gx_param *params;	/* the header's parameters, return parameters first, in declaration order */
	size_t nparams;
	size_t frame_bytes;		/* the bytes of the frame: the header's parameters, then the body's .local and
					   .param variables, each scope placed after its enclosing one, so the size is
					   that of the deepest nesting, not the sum of sibling call sequences */
	size_t frame_align;		/* the largest alignment of a frame variable, 1 when there is none */
	size_t *protos;			/* per .callprototype: the text offset of its directive */
	size_t nprotos;
};

/* What gx_decode returns. The values are those of gx-check's exit status. */
enum gx_decode_status {
	GX_DECODE_OK = 0,
	GX_DECODE_PTX = 4,		/* GX_E_PTX: anything this decoder cannot read */
	GX_DECODE_UNKNOWN_FORM = 6,	/* GX_E_UNKNOWN_FORM: every failure is an instruction whose form has no row */
};

/*
 * Decodes function f (a defined .entry or .func). Returns GX_DECODE_OK, or a failure with *why set to a message
 * naming the statement (owned by the calling thread). A function is read to its end past an instruction whose
 * form has no row, so GX_DECODE_UNKNOWN_FORM means no other failure is in it, and it names the first such
 * instruction; GX_DECODE_PTX names the first other failure (an undeclared register, a name that resolves to
 * nothing, an operand of no kind above). On failure *out holds nothing to free.
 */
int gx_decode(struct gx_ptx_index *ix, long f, struct gx_dfunc *out, const char **why);
void gx_dfunc_free(struct gx_dfunc *d);

#endif
