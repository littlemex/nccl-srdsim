/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The closure of a set of roots and the census of what it uses; see ptxindex.h. Function bodies are read
 * statement by statement through ptxstmt.h. Names a body declares (parameters, registers, locals, labels) are
 * the function's own; any other name an operand, a .calltargets list or an initializer uses is resolved
 * through the index.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ptxindex.h"
#include "ptxlex.h"
#include "ptxstmt.h"

/* A set of strings with a count each, kept as a small open hash. */
struct bag {
	char **k;
	unsigned long *v;
	size_t n, cap;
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

static void *xcalloc(size_t n, size_t sz)
{
	void *p = calloc(n ? n : 1, sz);

	if (!p) {
		fprintf(stderr, "gpuexec: out of memory\n");
		abort();
	}
	return p;
}

static int bag_has(const struct bag *b, const char *s, size_t n)
{
	if (!b->cap)
		return 0;
	for (size_t i = h64(s, n) & (b->cap - 1);; i = (i + 1) & (b->cap - 1)) {
		if (!b->k[i])
			return 0;
		if (strlen(b->k[i]) == n && !memcmp(b->k[i], s, n))
			return 1;
	}
}

static void bag_add(struct bag *b, const char *s, size_t n, unsigned long count)
{
	size_t i;

	if (2 * (b->n + 1) > b->cap) {
		struct bag g = { .cap = b->cap ? 2 * b->cap : 64 };

		g.k = xcalloc(g.cap, sizeof(*g.k));
		g.v = xcalloc(g.cap, sizeof(*g.v));
		for (size_t j = 0; j < b->cap; j++) {
			if (!b->k[j])
				continue;
			for (i = h64(b->k[j], strlen(b->k[j])) & (g.cap - 1); g.k[i]; i = (i + 1) & (g.cap - 1))
				;
			g.k[i] = b->k[j];
			g.v[i] = b->v[j];
		}
		g.n = b->n;
		free(b->k);
		free(b->v);
		*b = g;
	}
	for (i = h64(s, n) & (b->cap - 1); b->k[i]; i = (i + 1) & (b->cap - 1))
		if (strlen(b->k[i]) == n && !memcmp(b->k[i], s, n)) {
			b->v[i] += count;
			return;
		}
	b->k[i] = strndup(s, n);
	if (!b->k[i])
		abort();
	b->v[i] = count;
	b->n++;
}

static void bag_free(struct bag *b)
{
	for (size_t i = 0; i < b->cap; i++)
		free(b->k[i]);
	free(b->k);
	free(b->v);
	memset(b, 0, sizeof(*b));
}

static int by_name(const void *a, const void *b)
{
	return strcmp(*(char *const *)a, *(char *const *)b);
}

/* The keys, sorted, moved out of the bag (counts into *counts when asked). */
static char **bag_take(struct bag *b, size_t *n, unsigned long **counts)
{
	char **out = xcalloc(b->n, sizeof(*out));
	size_t j = 0;

	for (size_t i = 0; i < b->cap; i++)
		if (b->k[i])
			out[j++] = b->k[i];
	qsort(out, j, sizeof(*out), by_name);
	if (counts) {
		*counts = xcalloc(j, sizeof(**counts));
		for (size_t x = 0; x < j; x++)
			for (size_t i = 0; i < b->cap; i++)
				if (b->k[i] == out[x]) {
					(*counts)[x] = b->v[i];
					break;
				}
	}
	*n = j;
	free(b->k);
	free(b->v);
	memset(b, 0, sizeof(*b));
	return out;
}

static int special_reg(const char *s, size_t n)
{
	static const char *const S[] = {
		"%tid", "%ntid", "%ctaid", "%nctaid", "%laneid", "%warpid", "%nwarpid", "%smid", "%nsmid", "%gridid",
		"%lanemask_eq", "%lanemask_le", "%lanemask_lt", "%lanemask_ge", "%lanemask_gt", "%clock", "%clock64",
		"%clock_hi", "%globaltimer", "%globaltimer_lo", "%globaltimer_hi", "%dynamic_smem_size",
		"%total_smem_size", "%aggr_smem_size", "%is_explicit_cluster", "%clusterid", "%nclusterid",
		"%cluster_ctaid", "%cluster_nctaid", "%cluster_ctarank", "%cluster_nctarank", "%current_graph_exec",
		"%reserved_smem_offset_begin", "%reserved_smem_offset_end", "%reserved_smem_offset_cap",
		"%reserved_smem_offset_0", "%reserved_smem_offset_1",
	};
	size_t base = n;

	for (size_t i = 0; i < n; i++)
		if (s[i] == '.') {
			base = i;
			break;
		}
	if (base >= 3 && !memcmp(s, "%pm", 3))
		return 1;
	if (base >= 7 && !memcmp(s, "%envreg", 7))
		return 1;
	for (size_t i = 0; i < sizeof(S) / sizeof(S[0]); i++)
		if (strlen(S[i]) == base && !memcmp(S[i], s, base))
			return 1;
	return 0;
}

struct walk {
	struct gx_ptx_index *ix;
	const char *filter_var;
	int (*keep)(const char *, void *);
	void *arg;
	char *seen;		/* per symbol */
	long *work;
	size_t nwork, capwork;
	struct gx_closure *out;
	struct bag forms, special, builtins, unresolved;
};

static void push(struct walk *w, long s)
{
	if (w->seen[s])
		return;
	w->seen[s] = 1;
	if (w->nwork == w->capwork) {
		w->capwork = w->capwork ? 2 * w->capwork : 256;
		w->work = realloc(w->work, w->capwork * sizeof(*w->work));
		if (!w->work)
			abort();
	}
	w->work[w->nwork++] = s;
}

/* A name an operand, a .calltargets list or an initializer uses, from module m. */
static void use(struct walk *w, unsigned m, const char *s, size_t n, int table)
{
	long d = gx_ptx_resolve(w->ix, m, s, n);

	if (d < 0) {
		bag_add(gx_ptx_builtin(s, n) ? &w->builtins : &w->unresolved, s, n, 1);
		return;
	}
	if (table) {	/* of a table's entries, only those keep() names are followed */
		w->out->table_entries++;
		if (!w->keep || !w->keep(gx_ptx_sym_at(w->ix, (size_t)d)->name, w->arg))
			return;
		w->out->table_kept++;
	}
	push(w, d);
}

/* "<what> (module M line L in F): <the line>" for the statement at `at`. */
static const char *where(const struct gx_ptx_module *mod, const struct gx_ptx_sym *s, size_t at, const char *what)
{
	static __thread char msg[512];
	unsigned line = 1;
	int n = 0;

	for (size_t i = 0; i < at; i++)
		line += mod->text[i] == '\n';
	while (n < 60 && at + n < mod->len && mod->text[at + n] != '\n')
		n++;
	snprintf(msg, sizeof(msg), "%.120s (module %u line %u in %.200s): %.*s", what, s->module, line, s->name, n,
		 mod->text + at);
	return msg;
}

static void declare(const char *name, size_t n, void *arg)
{
	bag_add(arg, name, n, 1);
}

/* generic(f), the one operator an initializer applies to a name: the word generic directly before '('. */
static int init_operator(const struct gx_lex *l)
{
	size_t p = l->at + l->n;

	while (p < l->end && (l->s[p] == ' ' || l->s[p] == '\t' || l->s[p] == '\n' || l->s[p] == '\r'))
		p++;
	return gx_is(l, "generic") && p < l->end && l->s[p] == '(';
}

/*
 * Each name in [at, end) that is not a modifier, a register, the sink '_', the function's own or (in an
 * initializer) an operator is a use.
 */
static void use_words(struct walk *w, const struct gx_ptx_sym *s, const struct bag *local, const char *text,
		      size_t at, size_t end, int init)
{
	struct gx_lex l = { .s = text, .pos = at, .end = end };

	while (gx_next(&l) != GX_T_END)
		if (l.t == GX_T_WORD && l.s[l.at] != '.' && l.s[l.at] != '%' && !(l.n == 1 && l.s[l.at] == '_') &&
		    !bag_has(local, l.s + l.at, l.n) && !(init && init_operator(&l)))
			use(w, s->module, l.s + l.at, l.n, 0);
}

/* One instruction: its form, the special registers it reads, the names it uses, and whether it calls. */
static void instruction(struct walk *w, const struct gx_ptx_sym *s, const struct bag *local, const char *text,
			const struct gx_stmt *st)
{
	struct gx_lex a = { .s = text, .pos = st->args_at, .end = st->args_end };
	int is_call, depth = 0, seen_target = 0;

	bag_add(&w->forms, text + st->word_at, st->word_n, 1);
	w->out->instructions++;
	is_call = st->word_n >= 4 && !memcmp(text + st->word_at, "call", 4) &&
		  (st->word_n == 4 || text[st->word_at + 4] == '.');
	while (gx_next(&a) != GX_T_END) {
		if (gx_punct(&a, '(') || gx_punct(&a, '{') || gx_punct(&a, '['))
			depth++;
		else if (gx_punct(&a, ')') || gx_punct(&a, '}') || gx_punct(&a, ']'))
			depth--;
		if (a.t != GX_T_WORD)
			continue;
		if (a.s[a.at] == '%') {
			if (special_reg(a.s + a.at, a.n))
				bag_add(&w->special, a.s + a.at, a.n, 1);
			if (is_call && !depth && !seen_target) {
				seen_target = 1;
				w->out->indirect_calls++;
			}
			continue;
		}
		/* '_' is the sink operand (a result not kept), not a name */
		if (a.s[a.at] == '.' || (a.n == 1 && a.s[a.at] == '_') || bag_has(local, a.s + a.at, a.n))
			continue;
		if (is_call && !depth && !seen_target) {
			seen_target = 1;
			w->out->direct_calls++;
		}
		use(w, s->module, a.s + a.at, a.n, 0);
	}
}

static int body(struct walk *w, long f, const char **why)
{
	const struct gx_ptx_sym *s = gx_ptx_sym_at(w->ix, (size_t)f);
	const struct gx_ptx_module *mod = gx_ptx_module_at(w->ix, s->module);
	struct gx_lex l = { .s = mod->text, .pos = s->off, .end = s->off + s->len };
	struct gx_lex h = { .s = mod->text, .pos = s->hoff, .end = s->hoff + s->hlen };
	struct bag local = { 0 };
	struct gx_stmt st;
	int k;

	/* Pass 1: the function's own names: its parameters, its labels, the names its declarations declare. */
	while (gx_next(&h) != GX_T_END)
		if (h.t == GX_T_WORD && h.s[h.at] != '.')
			bag_add(&local, h.s + h.at, h.n, 1);
	while ((k = gx_stmt_next(&l, &st, why)) > GX_ST_END) {
		if (k == GX_ST_LABEL)
			bag_add(&local, l.s + st.word_at, st.word_n, 1);
		else if (k == GX_ST_DECL)
			gx_stmt_declared(l.s, &st, declare, &local);
	}
	/* Pass 2: what the statements use. */
	if (k == GX_ST_END) {
		l.pos = s->off;
		while ((k = gx_stmt_next(&l, &st, why)) > GX_ST_END) {
			if (k == GX_ST_INSTR)
				instruction(w, s, &local, l.s, &st);
			else if (k == GX_ST_DIRECTIVE && (gx_lex_word_is(l.s, st.word_at, st.word_n, ".calltargets") ||
							  gx_lex_word_is(l.s, st.word_at, st.word_n, ".branchtargets")))
				use_words(w, s, &local, l.s, st.args_at, st.args_end, 0);
			else if (k == GX_ST_DECL && st.init_at)	/* an initializer's names are uses */
				use_words(w, s, &local, l.s, st.init_at, st.args_end, 1);
		}
	}
	bag_free(&local);
	if (k < 0) {
		*why = where(mod, s, st.at, *why);
		return -1;
	}
	return 0;
}

static void initializer(struct walk *w, long v)
{
	const struct gx_ptx_sym *s = gx_ptx_sym_at(w->ix, (size_t)v);
	const struct gx_ptx_module *mod = gx_ptx_module_at(w->ix, s->module);
	struct gx_lex l = { .s = mod->text, .pos = s->off, .end = s->off + s->len };
	int table = w->filter_var && !strcmp(s->name, w->filter_var);

	while (gx_next(&l) != GX_T_END)
		if (l.t == GX_T_WORD && l.s[l.at] != '.' && !init_operator(&l))
			use(w, s->module, l.s + l.at, l.n, table);
}

int gx_ptx_closure(struct gx_ptx_index *ix, const long *roots, size_t nroots, const char *filter_var,
		   int (*keep)(const char *name, void *arg), void *arg, struct gx_closure *out, const char **why)
{
	struct walk w = { .ix = ix, .filter_var = filter_var, .keep = keep, .arg = arg, .out = out };
	size_t done = 0;

	memset(out, 0, sizeof(*out));
	w.seen = xcalloc(gx_ptx_nsyms(ix), 1);
	out->funcs = xcalloc(gx_ptx_nsyms(ix), sizeof(*out->funcs));
	out->vars = xcalloc(gx_ptx_nsyms(ix), sizeof(*out->vars));
	for (size_t i = 0; i < nroots; i++)
		push(&w, roots[i]);
	while (done < w.nwork) {
		long s = w.work[done++];
		const struct gx_ptx_sym *sym = gx_ptx_sym_at(ix, (size_t)s);

		if (sym->kind == GX_SYM_ENTRY || sym->kind == GX_SYM_FUNC) {
			out->funcs[out->nfuncs++] = s;
			if (!sym->defined)
				continue;
			if (body(&w, s, why)) {
				free(w.seen);
				free(w.work);
				bag_free(&w.forms);
				bag_free(&w.special);
				bag_free(&w.builtins);
				bag_free(&w.unresolved);
				gx_closure_free(out);
				return -1;
			}
		} else {
			out->vars[out->nvars++] = s;
			if (sym->len)
				initializer(&w, s);
		}
	}
	{
		unsigned long *counts;
		size_t n;
		char **f = bag_take(&w.forms, &n, &counts);

		out->forms = xcalloc(n, sizeof(*out->forms));
		for (size_t i = 0; i < n; i++) {
			out->forms[i].form = f[i];
			out->forms[i].count = counts[i];
		}
		out->nforms = n;
		free(f);
		free(counts);
	}
	out->special_regs = bag_take(&w.special, &out->nspecial, NULL);
	out->builtins = bag_take(&w.builtins, &out->nbuiltins, NULL);
	out->unresolved = bag_take(&w.unresolved, &out->nunresolved, NULL);
	free(w.seen);
	free(w.work);
	return 0;
}

void gx_closure_free(struct gx_closure *c)
{
	for (size_t i = 0; i < c->nforms; i++)
		free(c->forms[i].form);
	for (size_t i = 0; i < c->nspecial; i++)
		free(c->special_regs[i]);
	for (size_t i = 0; i < c->nbuiltins; i++)
		free(c->builtins[i]);
	for (size_t i = 0; i < c->nunresolved; i++)
		free(c->unresolved[i]);
	free(c->forms);
	free(c->special_regs);
	free(c->builtins);
	free(c->unresolved);
	free(c->funcs);
	free(c->vars);
	memset(c, 0, sizeof(*c));
}
