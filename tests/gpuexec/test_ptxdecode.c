/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The decoder on PTX written by hand, one rule per check: each operand kind, register ranges and widths,
 * declarations scoped by braces, the frame layout of the header's parameters (return parameters, .ptr .align,
 * arrays) and of the body's variables (vectors, lists, sibling call sequences), labels defined after their use,
 * call prototypes, special registers, literal limits, the form table, and what the decoder must refuse, each
 * refusal with its reason. Each check names its rule.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ptxdecode.h"
#include "ptxindex.h"
#include "ptxstmt.h"

static int fails, checks;

static void expect(int ok, const char *what)
{
	checks++;
	if (!ok) {
		fails++;
		printf("FAIL %s\n", what);
	}
}

static const char *M =
	".version 9.0\n.target sm_90\n.address_size 64\n"
	".extern .func (.param .b32 func_retval0) vprintf (.param .b64 vprintf_param_0, .param .b64 vprintf_param_1);\n"
	".visible .global .align 8 .u64 gvar[4];\n"
	".func (.param .b32 func_retval0) helper (.param .b32 helper_param_0)\n"
	"{\n\t.reg .b32 %r<2>;\n\tld.param.b32 %r1, [helper_param_0];\n\tst.param.b32 [func_retval0], %r1;\n\tret;\n}\n"
	".visible .entry kern(\n\t.param .u64 .ptr .global .align 8 kern_param_0,\n\t.param .u32 kern_param_1\n)\n"
	".maxntid 64, 1, 1\n{\n"
	"\t.reg .pred %p<3>;\n\t.reg .b32 %r<5>;\n\t.reg .b64 %rd<4>;\n"
	/* 0 */ "\tld.param.b64 %rd1, [kern_param_0];\n"
	/* 1 */ "\tld.param.b32 %r1, [kern_param_1];\n"
	/* 2 */ "\tmov.u32 %r2, %tid.x;\n"
	/* 3 */ "\tsetp.eq.b32 %p1, %r2, 0;\n"
	/* 4 */ "\t@!%p1 bra $L__done;\n"
	/* 5 */ "\tld.volatile.global.v4.u32 {%r1, _, %r3, %r4}, [%rd1+-8];\n"
	/* 6 */ "\tmov.u64 %rd2, gvar;\n"
	/* 7 */ "\tld.volatile.global.u64 %rd3, [gvar+16];\n"
	/* 8 */ "\tadd.s32 %r1, %r1, -1;\n"
	/* 9 */ "\tadd.s32 %r1, %r1, 0x10;\n"
	/* 10 */ "\tselp.f32 %r1, 0f3F800000, %r1, %p1;\n"
	"\t{\n\t.reg .b32 %r<2>;\n"
	/* 11 */ "\tmov.u32 %r1, 7;\n"
	"\t}\n"
	/* 12 */ "\tmov.u32 %r1, 8;\n"
	"\t{ // callseq 0\n\t.param .b32 param0;\n\t.param .b32 retval0;\n"
	/* 13 */ "\tst.param.b32 [param0], %r1;\n"
	/* 14 */ "\tcall.uni (retval0), helper, (param0);\n"
	"\t}\n"
	"\t{ // callseq 1\n\t.param .b64 param0;\n\t.param .b64 param1;\n\t.param .b32 retval0;\n"
	/* 15 */ "\tcall.uni (retval0), vprintf, (param0, param1);\n"
	"\t}\n"
	/* 16 */ "\tsetp.lt.s32 %p1|%p2, %r1, %r2;\n"
	"$L__done:\n"
	"\tprototype_0 : .callprototype ()_ ();\n"
	"\tprototype_1 : .callprototype ()_ (.param .b32 _);\n"
	/* 17 */ "\tcall %rd2, (), prototype_1;\n"
	/* 18 */ "\tret;\n}\n"
	/* the frame: a return parameter, .ptr .align, an aligned array, .local vectors and lists, sibling and
	   nested call sequences */
	".func (.param .b64 lay_ret) layout (.param .u32 lay_a, .param .u64 .ptr .global .align 1 lay_p,\n"
	"\t.param .align 16 .b8 lay_s[24])\n{\n"
	"\t.reg .pred %p<2>;\n\t.reg .b32 %r<2>;\n\t.reg .b64 %rd<2>;\n"
	"\t.local .align 8 .b8 dep[20];\n\t.local .v4 .f32 vec;\n\t.local .b32 l1, l2;\n"
	/* 0 */ "\tld.param.b64 %rd1, [lay_p];\n"
	/* 1 */ "\tld.local.b32 %r1, [l2];\n"
	/* 2 */ "\tmov.u64 %rd1, vec;\n"
	"\t{\n\t.param .b64 param0;\n"
	/* 3 */ "\tst.param.b64 [param0], %rd1;\n"
	"\t{\n\t.param .b32 inner;\n"
	/* 4 */ "\tst.param.b32 [inner], %r1;\n"
	"\t}\n\t}\n"
	"\t{\n\t.param .b32 param0;\n\t.param .b32 param1;\n"
	/* 5 */ "\tst.param.b32 [param1], %r1;\n"
	"\t}\n"
	/* 6 */ "\tld.local.b32 %r1, [dep+-4];\n"
	/* 7 */ "\tmov.u32 %r1, %pm7;\n"
	/* 8 */ "\tmov.u32 %r1, %envreg31;\n"
	/* 9 */ "\tmov.u64 %rd1, -9223372036854775808;\n"
	/* 10 */ "\tmov.u64 %rd1, 0xffffffffffffffff;\n"
	/* 11 */ "\tld.param.b64 %rd1, [lay_ret];\n"
	/* 12 */ "\t@%p1 ret;\n"
	/* 13 */ "\tret;\n}\n"
	/* functions the decoder must refuse, each with its reason (refusals[] below) */
	".visible .func unknown_form()\n{\n\t.reg .b32 %r<2>;\n\tadd.s99 %r1, %r1, 1;\n\tret;\n}\n"
	".visible .func past_range()\n{\n\t.reg .b32 %r<2>;\n\tmov.u32 %r2, 1;\n\tret;\n}\n"
	".visible .func out_of_scope()\n{\n\t{\n\t.reg .b32 %q<2>;\n\t}\n\tmov.u32 %q1, 1;\n\tret;\n}\n"
	".visible .func param_out_of_scope()\n{\n\t.reg .b32 %r<2>;\n\t{\n\t.param .b32 q0;\n\t}\n"
	"\tst.param.b32 [q0], %r1;\n\tret;\n}\n"
	".visible .func unresolved()\n{\n\t.reg .b64 %rd<2>;\n\tmov.u64 %rd1, nosuch;\n\tret;\n}\n"
	".visible .func guard_not_pred()\n{\n\t.reg .b32 %r<2>;\n\t@%r1 ret;\n}\n"
	".visible .func leading_zero()\n{\n\t.reg .b32 %r<20>;\n\tmov.u32 %r01, 1;\n\tret;\n}\n"
	".visible .func shared_in_body()\n{\n\t.shared .align 4 .b8 s[16];\n\tret;\n}\n"
	".visible .func form_then_ptx()\n{\n\t.reg .b32 %r<2>;\n\tadd.s99 %r1, %r1, 1;\n\tmov.u32 %r9, 1;\n\tret;\n}\n"
	".visible .func branch_targets()\n{\n\t.reg .b32 %r<2>;\n\ttl : .branchtargets L1;\nL1:\n\tret;\n}\n"
	".visible .func paren_const()\n{\n\t.reg .b32 %r<2>;\n\tadd.s32 %r1, %r1, (8);\n\tret;\n}\n"
	".visible .func dup_decl()\n{\n\t.reg .b32 %r<2>;\n\t.reg .b32 %r<3>;\n\tret;\n}\n"
	".visible .func dup_label()\n{\nL1:\n\tret;\nL1:\n\tret;\n}\n"
	".visible .func trailing_comma()\n{\n\t.reg .b32 %r<2>;\n\tadd.s32 %r1, %r1,;\n\tret;\n}\n"
	".visible .func neg_overflow()\n{\n\t.reg .b64 %rd<2>;\n\tmov.u64 %rd1, -9223372036854775809;\n\tret;\n}\n"
	".visible .func wide_literal()\n{\n\t.reg .b64 %rd<2>;\n\tmov.u64 %rd1, 18446744073709551616;\n\tret;\n}\n"
	".visible .func double_neg()\n{\n\t.reg .b32 %r<2>;\n\t.reg .b64 %rd<2>;\n\tld.local.b32 %r1, [%rd1 - -8];\n\tret;\n}\n"
	".visible .func envreg_zero()\n{\n\t.reg .b32 %r<2>;\n\tmov.u32 %r1, %envreg01;\n\tret;\n}\n"
	".visible .func pm_range()\n{\n\t.reg .b32 %r<2>;\n\tmov.u32 %r1, %pm8;\n\tret;\n}\n"
	".visible .func clock_x()\n{\n\t.reg .b32 %r<2>;\n\tmov.u32 %r1, %clock.x;\n\tret;\n}\n"
	".visible .func tid_bare()\n{\n\t.reg .b32 %r<2>;\n\tmov.u32 %r1, %tid;\n\tret;\n}\n"
	".visible .func local_two_names()\n{\n\t.local .b32 a b;\n\tret;\n}\n"
	".visible .func two_names(.param .b32 a b)\n{\n\tret;\n}\n"
	".visible .func pipe_negated()\n{\n\t.reg .pred %p<3>;\n\t.reg .b32 %r<2>;\n\tsetp.lt.s32 !%p1|%p2, %r1, 0;\n\tret;\n}\n"
	".visible .func pipe_not_first()\n{\n\t.reg .pred %p<3>;\n\t.reg .b32 %r<2>;\n\tselp.b32 %r1, %r1, %r1, %p1|%p2;\n\tret;\n}\n";

static const struct {
	const char *fn, *code, *reason, *what;
} refusals[] = {
	{ "unknown_form", "GX_E_UNKNOWN_FORM", "add.s99", "an instruction whose form has no row is GX_E_UNKNOWN_FORM, named" },
	{ "past_range", "GX_E_PTX", "a register that is not declared in scope", "a register past its .reg range is not declared" },
	{ "out_of_scope", "GX_E_PTX", "a register that is not declared in scope", "a register is not declared after its scope closes" },
	{ "param_out_of_scope", "GX_E_PTX", "a name that resolves to nothing", "a call sequence's .param is not visible after its scope closes" },
	{ "unresolved", "GX_E_PTX", "a name that resolves to nothing", "a name that resolves to nothing is refused" },
	{ "guard_not_pred", "GX_E_PTX", "a guard that is not a predicate", "a guard that is not a predicate is refused" },
	{ "leading_zero", "GX_E_PTX", "a register that is not declared in scope", "%r01 is not %r1" },
	{ "shared_in_body", "GX_E_PTX", "not .reg, .local or .param", "a .shared variable inside a body is refused" },
	{ "form_then_ptx", "GX_E_PTX", "mov.u32 %r9, 1;", "a failure after a missing form in the same function is not hidden by it" },
	{ "branch_targets", "GX_E_PTX", ".branchtargets or .calltargets", "a .branchtargets list is refused, not read as a prototype" },
	{ "paren_const", "GX_E_PTX", "a parenthesised operand outside a call", "(8) outside a call is refused, not read as a list" },
	{ "dup_decl", "GX_E_PTX", "a name declared twice in one scope", "a register range declared twice in one scope is refused" },
	{ "dup_label", "GX_E_PTX", "defined twice", "a label defined twice is refused" },
	{ "trailing_comma", "GX_E_PTX", "a ',' after the last operand", "a trailing ',' is refused" },
	{ "neg_overflow", "GX_E_PTX", "below the 64-bit minimum", "a negative literal below INT64_MIN is refused, not wrapped" },
	{ "wide_literal", "GX_E_PTX", "wider than 64 bits", "a literal wider than 64 bits is refused" },
	{ "double_neg", "GX_E_PTX", "an offset that is not an integer", "[%rd1 - -8] is refused, not read as +8" },
	{ "envreg_zero", "GX_E_PTX", "a register that is not declared in scope", "%envreg01 is not %envreg1" },
	{ "pm_range", "GX_E_PTX", "a register that is not declared in scope", "%pm8 is past %pm0-%pm7" },
	{ "clock_x", "GX_E_PTX", "a register that is not declared in scope", "%clock takes no component" },
	{ "tid_bare", "GX_E_PTX", "a register that is not declared in scope", "%tid takes a component" },
	{ "local_two_names", "GX_E_PTX", "not followed by ',' or ';'", ".local .b32 a b is refused, not read as b" },
	{ "two_names", "GX_E_PTX", "not followed by ',' or ')'", "a header parameter with two names is refused" },
	{ "pipe_negated", "GX_E_PTX", "'|' that does not join two result predicates", "!%p1|%p2 is refused" },
	{ "pipe_not_first", "GX_E_PTX", "'|' that does not join two result predicates", "%p1|%p2 past the first operand is refused" },
};

static long fn(struct gx_ptx_index *ix, const char *name)
{
	return gx_ptx_resolve(ix, 0, name, strlen(name));
}

static const struct gx_operand *op(const struct gx_dfunc *d, size_t insn, size_t i)
{
	return &d->ops[d->insns[insn].op_at + i];
}

static const struct gx_operand *sub(const struct gx_dfunc *d, const struct gx_operand *o, size_t i)
{
	return &d->ops[o->sub_at + i];
}

static void refused(struct gx_ptx_index *ix, size_t i)
{
	struct gx_dfunc d;
	const char *why = NULL;
	int want = !strcmp(refusals[i].code, "GX_E_PTX") ? GX_DECODE_PTX : GX_DECODE_UNKNOWN_FORM;
	int rc = gx_decode(ix, fn(ix, refusals[i].fn), &d, &why);
	int ok = rc == want && why && !strncmp(why, refusals[i].code, strlen(refusals[i].code)) &&
		 strstr(why, refusals[i].reason);

	expect(ok, refusals[i].what);
	printf("  %s: rc %d: %s\n", refusals[i].fn, rc, why ? why : "(none)");
}

int main(void)
{
	struct gx_ptx_module m = { .text = M, .len = strlen(M) };
	const char *why = NULL;
	struct gx_ptx_index *ix = gx_ptx_index_build(&m, 1, &why);
	struct gx_dfunc d;
	const struct gx_operand *o;

	setvbuf(stdout, NULL, _IONBF, 0);
	if (!ix) {
		printf("FAIL the module indexes: %s\n", why);
		return 1;
	}
	/* the table */
	{
		int sorted = 1, found = 1;

		for (size_t i = 0; i < gx_nforms(); i++) {
			const struct gx_form *f = gx_form_at(i);

			if (i && strcmp(gx_form_at(i - 1)->form, f->form) >= 0)
				sorted = 0;
			if (gx_form_find(f->form, strlen(f->form)) != f)
				found = 0;
		}
		expect(gx_nforms() > 0 && sorted, "the generated table is sorted by form string, with no duplicate");
		expect(found, "every row is found by its own form string");
		expect(gx_form_find("add.s32x", 7) && gx_form_find("add.s32x", 7) == gx_form_find("add.s32", 7) &&
			       !gx_form_find("add.s3", 6), "a lookup compares exactly the n bytes given");
		expect(!gx_form_find("add.s99", 7), "a form with no row is not found");
	}
	if (gx_decode(ix, fn(ix, "kern"), &d, &why)) {
		printf("FAIL kern decodes: %s\n", why);
		gx_ptx_index_free(ix);
		return 1;
	}
	expect(d.ninsns == 19, "kern has 19 instructions; declarations, labels and directives are not instructions");
	expect(d.nregs == 3 + 5 + 4 + 2, "each .reg range is its own slots, and the inner scope's %r<2> is two more");
	expect(d.insns[0].form == gx_form_find("ld.param.b64", 12), "an instruction names its row of the table");
	o = op(&d, 0, 1);
	expect(o->kind == GX_OP_ADDR && o->space == GX_SP_PARAM && o->imm == 0 && o->reg == GX_NOREG,
	       "a header parameter is a .param variable of the frame, the first at offset 0");
	o = op(&d, 1, 1);
	expect(o->kind == GX_OP_ADDR && o->space == GX_SP_PARAM && o->imm == 8 && o->bytes == 4,
	       "the next header parameter follows the first, with its own size");
	expect(d.nparams == 2 && !d.params[0].ret && !d.params[1].ret && d.params[1].off == 8,
	       "an .entry's parameters are listed, none of them a return parameter");
	o = op(&d, 0, 0);
	expect(o->kind == GX_OP_REG && o->width == 64, "a register has the width its .reg declares");
	o = op(&d, 2, 1);
	expect(o->kind == GX_OP_SPECIAL && !strcmp(gx_special_name((unsigned)o->special), "%tid") && o->component == 0,
	       "%tid.x is the special register %tid, component x");
	o = op(&d, 3, 0);
	expect(o->kind == GX_OP_PRED && o->width == 1, "a .pred register is a predicate");
	expect(d.insns[4].guard == op(&d, 3, 0)->reg && d.insns[4].guard_negated, "@!%p1 is a negated guard on %p1");
	expect(d.insns[3].guard == GX_NOREG && !d.insns[3].guard_negated, "an unguarded instruction has no guard");
	o = op(&d, 4, 0);
	expect(o->kind == GX_OP_LABEL && o->target == 17, "a label used before it is defined is the instruction after it");
	o = op(&d, 5, 0);
	expect(d.insns[5].op_n == 2 && o->kind == GX_OP_VEC && o->sub_n == 4 &&
		       sub(&d, o, 0)->reg == op(&d, 1, 0)->reg && sub(&d, o, 1)->kind == GX_OP_SINK &&
		       sub(&d, o, 2)->reg == op(&d, 1, 0)->reg + 2 && sub(&d, o, 3)->reg == op(&d, 1, 0)->reg + 3,
	       "a vector holds its registers (%r1, %r3, %r4 by slot) and sinks, in order");
	o = op(&d, 5, 1);
	expect(o->kind == GX_OP_ADDR && o->reg == op(&d, 0, 0)->reg && o->imm == -8,
	       "[%rd1+-8] is the register %rd1 as base and offset -8");
	o = op(&d, 6, 1);
	expect(o->kind == GX_OP_SYM && o->space == GX_SP_GLOBAL && o->sym == fn(ix, "gvar") && o->imm == 0,
	       "a variable as a value is its symbol, in its space");
	o = op(&d, 7, 1);
	expect(o->kind == GX_OP_ADDR && o->space == GX_SP_GLOBAL && o->sym == fn(ix, "gvar") && o->imm == 16,
	       "[gvar+16] is a symbol base and offset 16");
	o = op(&d, 8, 2);
	expect(o->kind == GX_OP_IMM && o->imm == -1 && !o->fmt, "-1 is an integer immediate");
	o = op(&d, 9, 2);
	expect(o->kind == GX_OP_IMM && o->imm == 16, "0x10 is 16");
	o = op(&d, 10, 1);
	expect(o->kind == GX_OP_IMM && o->fmt == 32 && o->imm == 0x3F800000, "0f3F800000 is the bits of a float");
	expect(op(&d, 11, 0)->reg != op(&d, 12, 0)->reg, "a register declared in an inner scope is a separate slot");
	expect(op(&d, 12, 0)->reg == op(&d, 8, 0)->reg, "after its scope closes, the name is the outer register again");
	{
		const struct gx_operand *p0 = op(&d, 13, 0), *l1 = op(&d, 14, 2), *l2 = op(&d, 15, 2);

		expect(p0->kind == GX_OP_ADDR && p0->space == GX_SP_PARAM, "a call sequence's param0 is in the frame");
		expect(l1->kind == GX_OP_LIST && l1->sub_n == 1 && sub(&d, l1, 0)->imm == p0->imm,
		       "the call's argument list names the same param0");
		expect(p0->imm == 12 && sub(&d, l1, 0)->bytes == 4 && l2->kind == GX_OP_LIST && l2->sub_n == 2 &&
			       sub(&d, l2, 0)->imm == 16 && sub(&d, l2, 0)->bytes == 8 && sub(&d, l2, 1)->imm == 24,
		       "a sibling call sequence's param0 is its own .b64 variable, placed from where the first "
		       "sequence started (12, aligned to 16), not after it");
	}
	o = op(&d, 14, 1);
	expect(o->kind == GX_OP_FUNC && o->sym == fn(ix, "helper"), "a direct call's target is its function");
	o = op(&d, 15, 1);
	expect(o->kind == GX_OP_FUNC && o->sym == -1 && o->name_n == 7 && !memcmp(M + o->name_at, "vprintf", 7),
	       "a call to an engine built-in names it");
	o = op(&d, 16, 0);
	expect(o->kind == GX_OP_VEC && o->sub_n == 2 && sub(&d, o, 0)->kind == GX_OP_PRED &&
		       sub(&d, o, 1)->kind == GX_OP_PRED && sub(&d, o, 0)->reg != sub(&d, o, 1)->reg,
	       "%p1|%p2 is a pair of predicates");
	o = op(&d, 17, 2);
	expect(d.nprotos == 2 && d.protos[0] < d.protos[1] && o->kind == GX_OP_PROTO && o->target == 1 &&
		       !strncmp(M + d.protos[1], ".callprototype ()_ (.param", 26),
	       "an indirect call names its prototype, the second of two");
	expect(op(&d, 17, 0)->kind == GX_OP_REG, "an indirect call's target is a register");
	expect(d.insns[18].op_n == 0, "ret has no operands");
	gx_dfunc_free(&d);

	if (gx_decode(ix, fn(ix, "layout"), &d, &why)) {
		printf("FAIL layout decodes: %s\n", why);
		gx_ptx_index_free(ix);
		return 1;
	}
	expect(d.nparams == 4 && d.params[0].ret && !d.params[1].ret && !d.params[2].ret && !d.params[3].ret,
	       "the parameter before the function's name is a return parameter");
	expect(d.params[0].off == 0 && d.params[0].bytes == 8 && d.params[1].off == 8 && d.params[1].bytes == 4,
	       "the return parameter comes first in the frame, then the parameters in order");
	expect(d.params[2].off == 16 && d.params[2].align == 8,
	       ".ptr .align 1 is the pointee's alignment: the .u64 parameter is still at an 8-byte boundary");
	expect(d.params[3].off == 32 && d.params[3].bytes == 24 && d.params[3].align == 16,
	       ".param .align 16 .b8 s[24] is 24 bytes at a 16-byte boundary");
	o = op(&d, 0, 1);
	expect(o->kind == GX_OP_ADDR && o->space == GX_SP_PARAM && o->imm == 16 && o->bytes == 8,
	       "a header parameter as an address base is its frame offset and size");
	o = op(&d, 1, 1);
	expect(o->imm == 100 && o->bytes == 4, ".local .b32 l1, l2 declares both: l2 follows l1");
	o = op(&d, 2, 1);
	expect(o->kind == GX_OP_SYM && o->space == GX_SP_LOCAL && o->sym == -1 && o->imm == 80 && o->bytes == 16,
	       ".local .v4 .f32 is 16 bytes at a 16-byte boundary");
	expect(op(&d, 3, 0)->imm == 104 && op(&d, 4, 0)->imm == 112,
	       "a call sequence's .param follows the body's variables, and a nested one follows it");
	expect(op(&d, 5, 0)->imm == 108, "a sibling call sequence starts where the first one started");
	expect(d.frame_bytes == 116 && d.frame_align == 16,
	       "the frame is the deepest nesting (116 bytes), not the sum of siblings, with its largest alignment");
	expect(op(&d, 6, 1)->imm == 52, "[dep+-4] is dep's offset minus 4");
	o = op(&d, 7, 1);
	expect(o->kind == GX_OP_SPECIAL && !strcmp(gx_special_name((unsigned)o->special), "%pm") && o->component == 7,
	       "%pm7 is %pm, number 7");
	o = op(&d, 8, 1);
	expect(o->kind == GX_OP_SPECIAL && !strcmp(gx_special_name((unsigned)o->special), "%envreg") &&
		       o->component == 31, "%envreg31 is %envreg, number 31");
	expect(op(&d, 9, 1)->imm == INT64_MIN, "-9223372036854775808 is INT64_MIN");
	expect(op(&d, 10, 1)->imm == -1, "0xffffffffffffffff is the 64-bit pattern of -1");
	expect(op(&d, 11, 1)->imm == 0 && op(&d, 11, 1)->bytes == 8, "the return parameter is at offset 0");
	expect(d.insns[12].guard == 1 && !d.insns[12].guard_negated,
	       "@%p1 is a guard on %p1 (slot 1, the first .reg of the body), not negated");
	gx_dfunc_free(&d);

	for (size_t i = 0; i < sizeof(refusals) / sizeof(refusals[0]); i++)
		refused(ix, i);
	{
		const char *w = NULL;

		expect(gx_decode(ix, fn(ix, "gvar"), &d, &w) == GX_DECODE_PTX && w, "a variable is not a function to decode");
		w = NULL;
		expect(gx_decode(ix, -1, &d, &w) == GX_DECODE_PTX && w, "an index that is no symbol is refused");
		w = NULL;
		expect(gx_decode(ix, (long)gx_ptx_nsyms(ix), &d, &w) == GX_DECODE_PTX && w,
		       "an index past the last symbol is refused");
	}
	gx_ptx_index_free(ix);
	printf("%s %d of %d checks\n", fails ? "FAIL" : "PASS", checks - fails, checks);
	return fails != 0;
}
