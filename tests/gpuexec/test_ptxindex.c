/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The PTX index on modules written by hand, one rule per check: the linkage rules, what a body's own names
 * are, direct and indirect calls, a filtered table, built-ins and unresolved names, text the reader must skip
 * (comments, line directives), and what it must refuse. Each check names the rule it holds.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ptxindex.h"

static int fails, checks;

static void expect(int ok, const char *what)
{
	checks++;
	if (!ok) {
		fails++;
		printf("FAIL %s\n", what);
	}
}

static const char *A =
	"// module A: the kernel, a module-local helper, a table and dynamic shared memory\n"
	".version 9.0\n.target sm_90\n.address_size 64\n"
	".file 1 \"/tmp/a{;}.cu\"\n"
	".extern .func (.param .b32 func_retval0) vprintf (.param .b64 vprintf_param_0, .param .b64 vprintf_param_1);\n"
	".extern .func (.param .b32 func_retval0) far (.param .b32 far_param_0);\n"
	".weak .func (.param .b32 func_retval0) twice (.param .b32 twice_param_0)\n"
	"{\n\t.reg .b32 %r<3>;\n\tld.param.u32 %r1, [twice_param_0];\n\tshl.b32 %r2, %r1, 1;\n"
	"\tst.param.b32 [func_retval0], %r2;\n\tret;\n}\n"
	".func (.param .b32 func_retval0) helper (.param .b32 helper_param_0)\n"
	"{\n\t.reg .b32 %r<2>;\n\tld.param.u32 %r1, [helper_param_0];\n\tst.param.b32 [func_retval0], %r1;\n\tret;\n}\n"
	".visible .func kept()\n{\n\tret;\n}\n"
	".visible .func dropped()\n{\n\ttrap;\n}\n"
	".visible .global .align 8 .u64 table[2] = {generic(kept), generic(dropped)};\n"
	".extern .shared .align 16 .b8 dyn[];\n"
	".common .global .align 4 .b8 merged[8];\n"
	".visible .entry kern(\n\t.param .u64 kern_param_0\n)\n.maxntid 640, 1, 1\n"
	"{\n\t.reg .pred %p<2>;\n\t.reg .b32 %r<8>;\n\t.reg .b64 %rd<8>;\n"
	"\t/* a comment with { and ; inside */\n"
	"\t.loc 1 10 3\n\tld.param.u64 %rd1, [kern_param_0];\n"
	"\t.loc 1 11 5, function_name $L__info_string0, inlined_at 1 10 3\n\tmov.u32 %r1, %tid.x;\n"
	"\tmov.u32 %r7, %laneid;\n"
	"\tsetp.eq.s32 %p1, %r1, 0;\n\t@!%p1 bra $L__BB0_2;\n"
	"\t{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %r1, 1;\n\t@p bar.sync 1, 64;\n\t}\n"
	"\t{ // callseq 0\n\t.param .b32 param0;\n\tst.param.b32 [param0], %r1;\n\t.param .b32 retval0;\n"
	"\tcall.uni (retval0), helper, (param0);\n\tld.param.b32 %r2, [retval0];\n\t}\n"
	"\t{\n\t.param .b32 param0;\n\t.param .b32 retval0;\n\tcall.uni (retval0), twice, (param0);\n\t}\n"
	"\t{\n\t.param .b32 param0;\n\t.param .b32 retval0;\n\tcall.uni (retval0), far, (param0);\n\t}\n"
	"\tld.global.u64 %rd2, [table];\n\tmov.u64 %rd3, dyn;\n\tmov.u64 %rd4, merged;\n"
	"\tatom.global.add.u32 _, [merged], %r1;\n"
	"\tld.global.L2::cache_hint.u32 %r3, [%rd1], %rd4;\n"
	"\t{\n\t.param .b64 param0;\n\t.param .b64 param1;\n\t.param .b32 retval0;\n"
	"\tcall.uni (retval0), vprintf, (param0, param1);\n\t}\n"
	"$L__BB0_2:\n"
	"\tprototype_0 : .callprototype ()_ ();\n\tcall %rd2, (), prototype_0;\n"
	"\tret;\n}\n"
	".section .debug_str\n{\n$L__info_string0:\n.b8 107,101,114,110,0\n}\n";

static const char *B =
	".version 9.0\n.target sm_90\n.address_size 64\n"
	".pragma \"nounroll\";\n"
	".weak .func (.param .b32 func_retval0) twice (.param .b32 twice_param_0)\n{\n\ttrap;\n}\n"
	".func (.param .b32 func_retval0) helper (.param .b32 helper_param_0)\n{\n\ttrap;\n}\n"
	".visible .func (.param .b32 func_retval0) far (.param .b32 far_param_0)\n"
	"{\n\t.reg .b32 %r<2>;\n\tcall.uni helper, ();\n\tret;\n}\n"
	".common .global .align 4 .b8 merged[16];\n";

/* B's second strong definition of far, and an instruction that uses a name nothing defines. */
static const char *C =
	".version 9.0\n.target sm_90\n.address_size 64\n"
	".visible .func (.param .b32 func_retval0) far (.param .b32 far_param_0)\n{\n\tret;\n}\n"
	".visible .entry lone()\n{\n\t.reg .b64 %rd<2>;\n\tmov.u64 %rd1, nowhere;\n\tret;\n}\n";

/* Statements a body may hold besides instructions, and one it may not; .common ties. */
static const char *D =
	".version 9.0\n.target sm_90\n.address_size 64\n"
	".common .global .align 4 .b8 tie[4];\n"
	".visible .func kept2()\n{\n\tret;\n}\n"
	".visible .func kept3()\n{\n\tret;\n}\n"
	".visible .func h()\n{\n\t.reg .b64 %rd<2>;\nFtgt: .calltargets kept2;\n\tcall %rd1, (), Ftgt;\n\tret;\n}\n"
	".visible .func i()\n{\n\t.global .align 8 .u64 tab[2] = {generic(kept3), generic};\n\tret;\n}\n"
	".visible .global .align 4 .u32 generic;\n.visible .global .align 4 .u32 mask;\n"
	".visible .global .align 8 .u64 refs[2] = {generic(mask), generic};\n"
	".visible .func j()\n{\n\t.reg .b64 %rd<2>;\n\tld.global.u64 %rd1, [refs];\n\tret;\n}\n"
	".visible .func g()\n{\n\t.maxnreg 4;\n\tret;\n}\n";
static const char *E_ =
	".version 9.0\n.target sm_90\n.address_size 64\n"
	".common .global .align 4 .b8 tie[4] = {1, 2, 3, 4};\n";

static int keep_kept(const char *name, void *arg)
{
	(void)arg;
	return !strcmp(name, "kept");
}

static int has(char **v, size_t n, const char *s)
{
	for (size_t i = 0; i < n; i++)
		if (!strcmp(v[i], s))
			return 1;
	return 0;
}

static int reached(const struct gx_ptx_index *ix, const struct gx_closure *c, const char *name, unsigned module)
{
	for (size_t i = 0; i < c->nfuncs; i++) {
		const struct gx_ptx_sym *s = gx_ptx_sym_at(ix, (size_t)c->funcs[i]);

		if (!strcmp(s->name, name) && s->module == module)
			return 1;
	}
	for (size_t i = 0; i < c->nvars; i++) {
		const struct gx_ptx_sym *s = gx_ptx_sym_at(ix, (size_t)c->vars[i]);

		if (!strcmp(s->name, name) && s->module == module)
			return 1;
	}
	return 0;
}

static unsigned long form(const struct gx_closure *c, const char *f)
{
	for (size_t i = 0; i < c->nforms; i++)
		if (!strcmp(c->forms[i].form, f))
			return c->forms[i].count;
	return 0;
}

static void check_closure(struct gx_ptx_index *ix, const char *tag)
{
	struct gx_closure c;
	const char *why = NULL;
	long root = gx_ptx_resolve(ix, 0, "kern", 4);
	char what[160];

	expect(root >= 0, "the entry resolves");
	if (root < 0)
		return;
	expect(!gx_ptx_closure(ix, &root, 1, "table", keep_kept, NULL, &c, &why), "the closure is computed");
#define E(cond, msg) do { snprintf(what, sizeof(what), "%s: %s", tag, msg); expect(cond, what); } while (0)
	E(reached(ix, &c, "helper", 0), "a module-local function wins inside its module");
	E(!reached(ix, &c, "helper", 1) || reached(ix, &c, "far", 1), "B's helper is reached only through B's far");
	E(reached(ix, &c, "helper", 1), "far in module 1 calls module 1's own helper");
	E(reached(ix, &c, "twice", 0) && !reached(ix, &c, "twice", 1), ".weak resolves to the first module's");
	E(reached(ix, &c, "far", 1), ".extern resolves to the .visible definition elsewhere");
	E(reached(ix, &c, "merged", 1), ".common merges into the largest");
	E(reached(ix, &c, "dyn", 0), "an unsized .extern .shared array is dynamic shared memory");
	E(reached(ix, &c, "kept", 0) && !reached(ix, &c, "dropped", 0), "a table follows only the kept names");
	E(c.table_entries == 2 && c.table_kept == 1, "the table's entries are counted");
	E(c.direct_calls == 5 && c.indirect_calls == 1, "direct and indirect calls are told apart");
	E(c.nbuiltins == 1 && has(c.builtins, c.nbuiltins, "vprintf"), "vprintf is a built-in");
	E(c.nunresolved == 0, "parameters, labels, prototypes, scoped registers and the sink '_' are not names to resolve");
	E(has(c.special_regs, c.nspecial, "%tid.x") && has(c.special_regs, c.nspecial, "%laneid"),
	  "special registers are listed");
	E(form(&c, "ld.global.L2::cache_hint.u32") == 1, "a '::' qualifier stays in its form");
	E(form(&c, "bar.sync") == 1 && form(&c, "call.uni") == 5 && form(&c, "call") == 1 && form(&c, "bra") == 1,
	  "forms keep their modifiers and guarded instructions count");
	E(form(&c, "ld.param.u64") == 1 && form(&c, "mov.u32") == 2,
	  "a .loc line ends at its newline: the instruction after it is counted");
	E(c.instructions == 31, "every instruction of the six reached functions is counted once");
	E(!reached(ix, &c, "dropped", 0), "trap in an unreached function is not in the census");
	E(form(&c, "trap") == 1, "the one trap reached is module 1's helper, behind far; B's twice is never reached");
#undef E
	gx_closure_free(&c);
}

int main(void)
{
	struct gx_ptx_module mods[3] = {
		{ .text = A, .len = strlen(A) }, { .text = B, .len = strlen(B) }, { .text = C, .len = strlen(C) },
	};
	const char *why = NULL;
	struct gx_ptx_index *ix = gx_ptx_index_build(mods, 2, &why);

	expect(ix != NULL, "two modules index");
	if (!ix) {
		printf("  %s\n", why);
		return 1;
	}
	expect(gx_ptx_module_at(ix, 0)->version_major == 9 && gx_ptx_module_at(ix, 0)->version_minor == 0 &&
	       !strcmp(gx_ptx_module_at(ix, 0)->target, "sm_90") && gx_ptx_module_at(ix, 0)->address_size == 64,
	       ".version, .target and .address_size are read");
	expect(gx_ptx_link_error(ix, 0) == NULL, "no link error when every strong name has one definition");
	{
		long t = gx_ptx_resolve(ix, 0, "table", 5);

		expect(t >= 0 && gx_ptx_sym_at(ix, (size_t)t)->bytes == 16, "a variable's size is its type times its dimensions");
	}
	check_closure(ix, "built");

	gx_ptx_index_free(ix);

	ix = gx_ptx_index_build(mods, 3, &why);
	expect(ix != NULL && gx_ptx_link_error(ix, 0) && strstr(gx_ptx_link_error(ix, 0), "GX_E_LINK far"),
	       "a second .visible definition is a link error");
	if (ix) {
		long root = gx_ptx_resolve(ix, 2, "lone", 4);
		struct gx_closure c;

		expect(root >= 0 && !gx_ptx_closure(ix, &root, 1, NULL, NULL, NULL, &c, &why), "a closure with no table");
		if (root >= 0) {
			expect(c.nunresolved == 1 && !strcmp(c.unresolved[0], "nowhere"), "a name nothing defines is unresolved");
			gx_closure_free(&c);
		}
		gx_ptx_index_free(ix);
	}
	{
		struct gx_ptx_module dm[2] = { { .text = D, .len = strlen(D) }, { .text = E_, .len = strlen(E_) } };
		struct gx_closure c;
		long root;

		ix = gx_ptx_index_build(dm, 2, &why);
		expect(ix != NULL, "modules D and E index");
		if (ix) {
			root = gx_ptx_resolve(ix, 0, "tie", 3);
			expect(root >= 0 && gx_ptx_sym_at(ix, (size_t)root)->module == 1,
			       ".common of equal sizes: the one with an initializer is chosen");
			root = gx_ptx_resolve(ix, 0, "h", 1);
			expect(root >= 0 && !gx_ptx_closure(ix, &root, 1, NULL, NULL, NULL, &c, &why), "h's closure");
			if (root >= 0 && c.nfuncs) {
				expect(reached(ix, &c, "kept2", 0) && c.indirect_calls == 1 && c.nunresolved == 0,
				       "a .calltargets list after a label names functions the indirect call reaches");
				gx_closure_free(&c);
			}
			root = gx_ptx_resolve(ix, 0, "i", 1);
			expect(root >= 0 && !gx_ptx_closure(ix, &root, 1, NULL, NULL, NULL, &c, &why), "i's closure");
			if (root >= 0 && c.nfuncs) {
				expect(reached(ix, &c, "kept3", 0) && c.nunresolved == 0 && c.instructions == 2,
				       "a body declaration's initializer names what it uses; its own name is the body's");
				gx_closure_free(&c);
			}
			root = gx_ptx_resolve(ix, 0, "j", 1);
			expect(root >= 0 && !gx_ptx_closure(ix, &root, 1, NULL, NULL, NULL, &c, &why), "j's closure");
			if (root >= 0 && c.nfuncs) {
				expect(reached(ix, &c, "mask", 0) && reached(ix, &c, "generic", 0) && c.nunresolved == 0,
				       "in an initializer, generic is an operator only before '(': variables named mask "
				       "and generic are followed");
				gx_closure_free(&c);
			}
			root = gx_ptx_resolve(ix, 0, "g", 1);
			expect(root >= 0 && gx_ptx_closure(ix, &root, 1, NULL, NULL, NULL, &c, &why) &&
			       strstr(why, "does not know") && strstr(why, "line 36") && strstr(why, ".maxnreg"),
			       "a directive a body may not hold is refused with its line, not skipped");
			gx_ptx_index_free(ix);
		}
	}
	{
		const char *other = ".version 9.0\n.target sm_80\n.address_size 64\n";
		struct gx_ptx_module dm[2] = { { .text = D, .len = strlen(D) }, { .text = other, .len = strlen(other) } };

		expect(gx_ptx_index_build(dm, 2, &why) == NULL && strstr(why, "module 1") && strstr(why, "sm_80"),
		       "modules of different targets are refused");
	}
	{
		const char *bad = ".version 9.0\n.target sm_90\n.visible .func a.b()\n{\n\tret;\n}\n";
		struct gx_ptx_module m = { .text = bad, .len = strlen(bad) };

		expect(gx_ptx_index_build(&m, 1, &why) == NULL && strstr(why, "line 3"),
		       "a function name with '.' is refused");
	}
	{
		const char *bad = ".version 9.0\n.target sm_90\n.alias a, b;\n";
		struct gx_ptx_module m = { .text = bad, .len = strlen(bad) };

		expect(gx_ptx_index_build(&m, 1, &why) == NULL && strstr(why, "line 3"),
		       "a top-level statement the reader does not know is refused with its line");
	}
	{
		const char *bad = ".version 9.0\n.target sm_90\n.visible .func f()\n{\n\tret;\n";
		struct gx_ptx_module m = { .text = bad, .len = strlen(bad) };

		expect(gx_ptx_index_build(&m, 1, &why) == NULL, "an unterminated body is refused");
	}
	printf("%s: %d checks, %d failures\n", fails ? "FAIL" : "PASS", checks, fails);
	return fails != 0;
}
