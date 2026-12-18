/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The symbol index of a set of relocatable PTX modules, and the link nvlink would make of them: which
 * definition each name resolves to, and from an entry, the closure of functions and data it reaches.
 *
 * The index reads PTX at the level of directives and declarations only: .version, .target, .address_size,
 * each .entry and .func (linkage, defined or declared, where its body is), and each variable in the global,
 * shared, const and local state spaces (linkage, defined or declared, where its initializer is). Function
 * bodies are read later, one function at a time, when a closure reaches it (gx_ptx_closure), so most of the
 * hundreds of megabytes NCCL carries are never scanned past their declarations.
 *
 * Linking follows the PTX ISA's linkage rules (section "Linking Directives"):
 *   no linkage directive   the definition is local to its module, and wins inside it
 *   .visible               one definition per program; a second is an error (GX_E_LINK)
 *   .weak                  any number; one is chosen (the first module that defines it)
 *   .common                any number of tentative definitions of a variable; the largest is chosen (of
 *                          equal sizes, the first with an initializer)
 *   .extern                a declaration only, resolved against the above
 */
#ifndef SRDSIM_GPUEXEC_PTXINDEX_H
#define SRDSIM_GPUEXEC_PTXINDEX_H

#include <stddef.h>
#include <stdint.h>

enum gx_sym_kind { GX_SYM_ENTRY, GX_SYM_FUNC, GX_SYM_GLOBAL, GX_SYM_SHARED, GX_SYM_CONST, GX_SYM_LOCAL };
enum gx_linkage { GX_LINK_MODULE, GX_LINK_VISIBLE, GX_LINK_WEAK, GX_LINK_COMMON, GX_LINK_EXTERN };

struct gx_ptx_sym {
	const char *name;	/* NUL-terminated, owned by the index */
	unsigned module;
	enum gx_sym_kind kind;
	enum gx_linkage linkage;
	int defined;		/* a function with a body, or a variable that is not .extern */
	size_t off, len;	/* in the module's text: a function's body between its braces, a variable's
				   initializer after '=' (len 0 when it has none) */
	size_t bytes;		/* a variable's size from its type and dimensions, 0 when unknown or unsized */
	size_t hoff, hlen;	/* a function's header: return parameters, name, parameters, performance directives */
};

struct gx_ptx_module {
	const char *text;	/* not owned; must outlive the index */
	size_t len;
	unsigned version_major, version_minor, address_size;
	char target[64];
};

struct gx_ptx_index;

/*
 * Indexes the modules, in order. The texts are not copied and must stay valid. Returns NULL with *why set
 * (to a message owned by the calling thread) when a module cannot be read at the declaration level, or when a
 * module's .version, .target or .address_size differs from module 0's.
 */
struct gx_ptx_index *gx_ptx_index_build(const struct gx_ptx_module *modules, unsigned n, const char **why);
void gx_ptx_index_free(struct gx_ptx_index *ix);

unsigned gx_ptx_nmodules(const struct gx_ptx_index *ix);
const struct gx_ptx_module *gx_ptx_module_at(const struct gx_ptx_index *ix, unsigned m);
size_t gx_ptx_nsyms(const struct gx_ptx_index *ix);
const struct gx_ptx_sym *gx_ptx_sym_at(const struct gx_ptx_index *ix, size_t i);

/*
 * Link errors: a name with two .visible definitions. Returns the i-th message (owned by the index), NULL when
 * i is past the last.
 */
const char *gx_ptx_link_error(const struct gx_ptx_index *ix, unsigned i);

/*
 * The definition a reference to the n bytes at name from module m resolves to, or -1: the module's own
 * definition (no linkage directive) when it has one, else the program-wide one, else, for an unsized
 * .extern .shared array, the declaration itself (dynamic shared memory).
 */
long gx_ptx_resolve(const struct gx_ptx_index *ix, unsigned m, const char *name, size_t n);

/* Functions ptxas supplies, which the engine provides itself (vprintf, __assertfail, malloc, free). */
int gx_ptx_builtin(const char *name, size_t n);

/*
 * A closure: the definitions reachable from the roots through direct calls, functions whose address is
 * taken, and the initializers of variables the reached code uses. A variable named in filter_var (for NCCL,
 * ncclDevFuncTable) is a table: of the functions its initializer names, only those for which keep() returns
 * non-zero are followed. Each reached function's body is scanned once.
 */
struct gx_census_form { char *form; unsigned long count; };
struct gx_closure {
	size_t nfuncs, nvars;
	long *funcs, *vars;			/* symbol indices, in the order reached */
	unsigned long instructions, direct_calls, indirect_calls;
	struct gx_census_form *forms;		/* opcode with all its modifiers, sorted by name */
	size_t nforms;
	char **special_regs;			/* %tid.x, %laneid, ... sorted */
	size_t nspecial;
	char **builtins;			/* engine built-ins called */
	size_t nbuiltins;
	char **unresolved;			/* names used that resolve to nothing: must be empty to run */
	size_t nunresolved;
	size_t table_entries, table_kept;	/* of filter_var's initializer */
};

int gx_ptx_closure(struct gx_ptx_index *ix, const long *roots, size_t nroots, const char *filter_var,
		   int (*keep)(const char *name, void *arg), void *arg, struct gx_closure *out, const char **why);
void gx_closure_free(struct gx_closure *c);

#endif
