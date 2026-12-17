// SPDX-License-Identifier: Apache-2.0
/*
 * The host topology stand-in: shows a process the parts of /sys that describe a machine's PCIe tree, its
 * RDMA devices and its instance type from a tree written from a profile, instead of from the machine it
 * runs on.
 *
 * WHY A PRELOAD
 * aws-ofi-nccl reads /sys by absolute path, not below SYSFS_PATH as rdma-core does: node_guid under
 * /sys/class/infiniband/<device>/ (platform-aws.cpp), PCIe link speed and width under
 * /sys/bus/pci/devices/<address>/ (nccl_ofi_topo.cpp), the realpath of
 * /sys/class/pci_bus/<bus>/../../<address> (nccl_ofi_net.cpp) and
 * /sys/devices/virtual/dmi/id/product_name (nccl_ofi_system.cpp). The shipped plugin is the component under
 * test, so it is not rebuilt with other paths; the paths are answered where it opens them instead.
 *
 * WHAT IS SHOWN
 * A path below one of the prefixes in shown[] (after "//", "." and ".." are collapsed) is answered from the
 * tree in SRDSIM_SYSFS_ROOT, and from nowhere else: a path the tree does not have does not exist (ENOENT),
 * and one opened for writing fails (EROFS). The host's own entries under these prefixes are never read, so
 * a runner with an EFA device or a GPU of its own cannot leak into the answer. Everything else in /sys,
 * and every path outside it, is passed through unchanged; docs/emulation.md lists what that leaves.
 *
 *   SRDSIM_SYSFS_ROOT   the tree, from tools/sysfs_tree.py PROFILE DIR (required: without a tree this exits)
 *   SRDSIM_SYSFS_STATS  a file this appends JSON lines to: each path under a shown prefix that the tree
 *                       does not have, when it is asked for, and at exit how many paths were shown and
 *                       which libraries the process had loaded (path and build of each)
 *   SRDSIM_SYSFS_LOG=1  each shown path to stderr
 *
 * Needs glibc 2.33 or later, where stat and its relatives are ordinary symbols; on an older glibc this exits.
 *
 * Build: make -C src/topo OUT=DIR (libsrdsim-sysfs.so). Use: LD_PRELOAD=DIR/libsrdsim-sysfs.so, on the
 * processes under test only, not on the launcher.
 */
#define _GNU_SOURCE
#undef _FORTIFY_SOURCE	/* the fortified headers define open() and friends inline, and this defines them */
#include <dlfcn.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <gnu/libc-version.h>
#include <limits.h>
#include <link.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define EXPORT __attribute__((visibility("default")))
#define MARKER "srdsim-host-tree"

static const struct prefix {
	const char *path;
	int partial;	/* the prefix may end inside a name: /sys/devices/pci matches /sys/devices/pci0000:44 */
} shown[] = {
	{ "/sys/class/infiniband", 0 },
	{ "/sys/bus/pci/devices", 0 },
	{ "/sys/class/pci_bus", 0 },
	{ "/sys/devices/pci", 1 },
	{ "/sys/devices/virtual/dmi/id", 0 },
};

static char root[1024];	/* canonical, and well below PATH_MAX, so a path below it fits a PATH_MAX buffer */
static size_t root_len;
static atomic_ulong n_shown, n_missing;
static int log_paths;
static pthread_once_t once = PTHREAD_ONCE_INIT;

/* The calls this passes through to, resolved once, before any wrapper uses them. */
static int (*real_open)(const char *, int, ...);
static int (*real_fstatat)(int, const char *, struct stat *, int);
static char *(*real_realpath)(const char *, char *);

static void *next(const char *name)
{
	void *f = dlsym(RTLD_NEXT, name);

	if (!f) {
		fprintf(stderr, "srdsim sysfs: %s is not in the C library\n", name);
		_exit(3);
	}
	return f;
}

__attribute__((format(printf, 1, 0))) static void record(const char *fmt, const char *arg)
{
	const char *p = getenv("SRDSIM_SYSFS_STATS");
	int fd;

	if (!p || !*p || (fd = real_open(p, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644)) < 0)
		return;
	dprintf(fd, fmt, (int)getpid(), arg);	/* a stats file that cannot be written loses the record, not the run */
	close(fd);
}

static int add_library(struct dl_phdr_info *info, size_t size, void *data)
{
	FILE *f = data;
	char real[PATH_MAX];

	(void)size;
	if (info->dlpi_name && *info->dlpi_name)
		fprintf(f, "%s\"%s\"", ftell(f) > 0 ? "," : "",
			real_realpath(info->dlpi_name, real) ? real : info->dlpi_name);
	return 0;
}

static void at_exit(void)
{
	char *libs = NULL;
	size_t len = 0;
	FILE *f = open_memstream(&libs, &len);
	char head[128];

	if (!f)
		return;
	dl_iterate_phdr(add_library, f);
	fclose(f);
	snprintf(head, sizeof(head), "{\"pid\":%%d,\"shown\":%lu,\"missing\":%lu,\"loaded\":[%%s]}\n",
		 atomic_load(&n_shown), atomic_load(&n_missing));
	record(head, libs ? libs : "");
	free(libs);
}

static void init(void)
{
	const char *r = getenv("SRDSIM_SYSFS_ROOT");
	char p[PATH_MAX];
	struct stat st;
	unsigned major = 0, minor = 0;

	real_open = next("open");
	real_fstatat = next("fstatat");
	real_realpath = next("realpath");
	if (sscanf(gnu_get_libc_version(), "%u.%u", &major, &minor) != 2 || major < 2 || (major == 2 && minor < 33)) {
		fprintf(stderr, "srdsim sysfs: glibc %s is older than 2.33\n", gnu_get_libc_version());
		_exit(3);
	}
	log_paths = getenv("SRDSIM_SYSFS_LOG") && !strcmp(getenv("SRDSIM_SYSFS_LOG"), "1");
	if (!r || *r != '/' || !real_realpath(r, p) || strlen(p) >= sizeof(root) ||
	    snprintf(root, sizeof(root), "%s", p) < 0 || snprintf(p, sizeof(p), "%s/" MARKER, root) < 0 ||
	    real_fstatat(AT_FDCWD, p, &st, AT_SYMLINK_NOFOLLOW) || !S_ISREG(st.st_mode)) {
		/* loaded but not given a tree: answering from the host's /sys is what this is here to prevent */
		fprintf(stderr, "srdsim sysfs: SRDSIM_SYSFS_ROOT=%s is not an absolute path to a tree from "
			"tools/sysfs_tree.py\n", r ? r : "(unset)");
		_exit(3);
	}
	root_len = strlen(root);
	atexit(at_exit);
}

/* Wrappers may run before this library's constructor, from an earlier library's. */
__attribute__((constructor)) static void ctor(void)
{
	pthread_once(&once, init);
}

/*
 * path with "//" and "/./" collapsed into out, and "/../" too when lexical is set; 0 if it does not fit or
 * is relative. Lexical collapsing is not what the kernel does: it resolves ".." after following a link,
 * which /sys/class/pci_bus/<bus>/../../<address> depends on.
 */
static int normalise(const char *path, char *out, size_t len, int lexical)
{
	size_t n = 0;
	const char *s = path;

	if (*s != '/')
		return 0;
	while (*s) {
		const char *e;
		size_t l;

		while (*s == '/')
			s++;
		if (!*s)
			break;
		e = strchrnul(s, '/');
		l = (size_t)(e - s);
		if (l == 1 && s[0] == '.') {
			/* nothing */
		} else if (lexical && l == 2 && s[0] == '.' && s[1] == '.') {
			while (n > 0 && out[--n] != '/')
				;
		} else {
			if (n + 1 + l >= len)
				return 0;
			out[n++] = '/';
			memcpy(out + n, s, l);
			n += l;
		}
		s = e;
	}
	if (n == 0)
		out[n++] = '/';
	out[n] = '\0';
	return 1;
}

static int is_shown(const char *path)
{
	size_t i;

	if (strncmp(path, "/sys/", 5))
		return 0;
	for (i = 0; i < sizeof(shown) / sizeof(shown[0]); i++) {
		size_t n = strlen(shown[i].path);

		if (!strncmp(path, shown[i].path, n) && (shown[i].partial || path[n] == '\0' || path[n] == '/'))
			return 1;
	}
	return 0;
}

/*
 * What to do with path: PASS (use it as given), SHOW (use buf, its place in the tree) or FAIL (the call
 * fails with errno set). A path is shown when it starts with a shown prefix as written (its ".." then
 * resolved in the tree, as the kernel would resolve them in /sys), or when collapsing its ".." lexically
 * makes it one (/sys/class/net/../infiniband). A path that is neither is passed through as given.
 */
enum action { PASS, SHOW, FAIL };

/* Whether buf, a path in the tree, stays in it once its ".." are resolved: one that climbs out is not shown. */
static int inside(const char *buf, const char *norm)
{
	char real[PATH_MAX];

	if (!strstr(norm, "/.."))
		return 1;
	return real_realpath(buf, real) && !strncmp(real, root, root_len) && (real[root_len] == '/' || !real[root_len]);
}

static enum action map(const char *path, int writing, char *buf, size_t len)
{
	char norm[PATH_MAX];
	struct stat st;
	int saved = errno;

	pthread_once(&once, init);
	if (!path || *path != '/' || !normalise(path, norm, sizeof(norm), 0))
		return PASS;
	if (!is_shown(norm) && (!normalise(path, norm, sizeof(norm), 1) || !is_shown(norm)))
		return PASS;
	if (writing) {
		errno = EROFS;
		return FAIL;
	}
	/* norm + 4 keeps the "/" after "/sys"; a path too long to sit below root does not exist there */
	if (snprintf(buf, len, "%s%s", root, norm + 4) < (int)len &&
	    real_fstatat(AT_FDCWD, buf, &st, AT_SYMLINK_NOFOLLOW) == 0 && inside(buf, norm)) {
		atomic_fetch_add(&n_shown, 1);
		if (log_paths)
			fprintf(stderr, "srdsim sysfs: %s -> %s\n", path, buf);
		errno = saved;
		return SHOW;
	}
	atomic_fetch_add(&n_missing, 1);
	record("{\"pid\":%d,\"missing\":\"%s\"}\n", norm);
	errno = ENOENT;
	return FAIL;
}

/* A result inside the tree, written back as the /sys path it stands for. */
static char *unmap(char *resolved)
{
	if (resolved && !strncmp(resolved, root, root_len) && (resolved[root_len] == '/' || !resolved[root_len])) {
		memmove(resolved + 4, resolved + root_len, strlen(resolved + root_len) + 1);	/* root_len > 4 */
		memcpy(resolved, "/sys", 4);
	}
	return resolved;
}

/* ---- the calls that take a path ----------------------------------------- */

#define MAP(path, writing, fail)                                                  \
	char buf_[PATH_MAX];                                                      \
	const char *p_ = path;                                                    \
	switch (map(path, writing, buf_, sizeof(buf_))) {                         \
	case FAIL:                                                                \
		return fail;                                                      \
	case SHOW:                                                                \
		p_ = buf_;                                                        \
		break;                                                            \
	case PASS:                                                                \
		break;                                                            \
	}

#define REAL(type, name) static type *real_; if (!real_) real_ = (type *)next(name)

typedef int open_fn(const char *, int, ...);
typedef int openat_fn(int, const char *, int, ...);
typedef int open2_fn(const char *, int);
typedef int openat2_fn(int, const char *, int);
typedef FILE *fopen_fn(const char *, const char *);
typedef FILE *freopen_fn(const char *, const char *, FILE *);
typedef int stat_fn(const char *, struct stat *);
typedef int stat64_fn(const char *, struct stat64 *);
typedef int fstatat_fn(int, const char *, struct stat *, int);
typedef int fstatat64_fn(int, const char *, struct stat64 *, int);
typedef int statx_fn(int, const char *, int, unsigned int, struct statx *);
typedef int access_fn(const char *, int);
typedef int faccessat_fn(int, const char *, int, int);
typedef ssize_t readlink_fn(const char *, char *, size_t);
typedef ssize_t readlinkat_fn(int, const char *, char *, size_t);
typedef DIR *opendir_fn(const char *);
typedef int scandir_fn(const char *, struct dirent ***, int (*)(const struct dirent *),
		       int (*)(const struct dirent **, const struct dirent **));

static int writes(int flags)
{
	return (flags & O_ACCMODE) != O_RDONLY || (flags & (O_CREAT | O_TRUNC));
}

static int mode_of(int flags, va_list ap)
{
	return (flags & O_CREAT) || (flags & __O_TMPFILE) == __O_TMPFILE ? va_arg(ap, int) : 0;
}

#define OPEN(name)                                                                \
	EXPORT int name(const char *path, int flags, ...)                         \
	{                                                                         \
		va_list ap;                                                       \
		int mode;                                                         \
		REAL(open_fn, #name);                     \
		MAP(path, writes(flags), -1);                                     \
		va_start(ap, flags);                                              \
		mode = mode_of(flags, ap);                                        \
		va_end(ap);                                                       \
		return real_(p_, flags, mode);                                    \
	}
OPEN(open)
OPEN(open64)

#define OPENAT(name)                                                              \
	EXPORT int name(int dirfd, const char *path, int flags, ...)              \
	{                                                                         \
		va_list ap;                                                       \
		int mode;                                                         \
		REAL(openat_fn, #name);                \
		MAP(path, writes(flags), -1);                                     \
		va_start(ap, flags);                                              \
		mode = mode_of(flags, ap);                                        \
		va_end(ap);                                                       \
		return real_(dirfd, p_, flags, mode);                             \
	}
OPENAT(openat)
OPENAT(openat64)

/* _FORTIFY_SOURCE builds call these instead of open and openat */
#define OPEN2(name)                                                               \
	EXPORT int name(const char *path, int flags)                              \
	{                                                                         \
		REAL(open2_fn, #name);                          \
		MAP(path, writes(flags), -1);                                     \
		return real_(p_, flags);                                          \
	}
OPEN2(__open_2)
OPEN2(__open64_2)

#define OPENAT2(name)                                                             \
	EXPORT int name(int dirfd, const char *path, int flags)                   \
	{                                                                         \
		REAL(openat2_fn, #name);                     \
		MAP(path, writes(flags), -1);                                     \
		return real_(dirfd, p_, flags);                                   \
	}
OPENAT2(__openat_2)
OPENAT2(__openat64_2)

static int fwrites(const char *mode)
{
	return mode && (strchr(mode, 'w') || strchr(mode, 'a') || strchr(mode, '+'));
}

#define FOPEN(name)                                                               \
	EXPORT FILE *name(const char *path, const char *mode)                     \
	{                                                                         \
		REAL(fopen_fn, #name);               \
		MAP(path, fwrites(mode), NULL);                                   \
		return real_(p_, mode);                                           \
	}
FOPEN(fopen)
FOPEN(fopen64)

#define FREOPEN(name)                                                             \
	EXPORT FILE *name(const char *path, const char *mode, FILE *f)            \
	{                                                                         \
		REAL(freopen_fn, #name);       \
		MAP(path, fwrites(mode), NULL);                                   \
		return real_(p_, mode, f);                                        \
	}
FREOPEN(freopen)
FREOPEN(freopen64)

#define STAT(name, type, ft)                                                      \
	EXPORT int name(const char *path, type *st)                               \
	{                                                                         \
		REAL(ft, #name);                       \
		MAP(path, 0, -1);                                                 \
		return real_(p_, st);                                             \
	}
STAT(stat, struct stat, stat_fn)
STAT(lstat, struct stat, stat_fn)
STAT(stat64, struct stat64, stat64_fn)
STAT(lstat64, struct stat64, stat64_fn)

#define FSTATAT(name, type, ft)                                                   \
	EXPORT int name(int dirfd, const char *path, type *st, int flags)         \
	{                                                                         \
		REAL(ft, #name);             \
		MAP(path, 0, -1);                                                 \
		return real_(dirfd, p_, st, flags);                               \
	}
FSTATAT(fstatat, struct stat, fstatat_fn)
FSTATAT(fstatat64, struct stat64, fstatat64_fn)

EXPORT int statx(int dirfd, const char *path, int flags, unsigned int mask, struct statx *st)
{
	REAL(statx_fn, "statx");
	MAP(path, 0, -1);
	return real_(dirfd, p_, flags, mask, st);
}

EXPORT int access(const char *path, int mode)
{
	REAL(access_fn, "access");
	MAP(path, mode & W_OK, -1);
	return real_(p_, mode);
}

EXPORT int euidaccess(const char *path, int mode)
{
	REAL(access_fn, "euidaccess");
	MAP(path, mode & W_OK, -1);
	return real_(p_, mode);
}

EXPORT int faccessat(int dirfd, const char *path, int mode, int flags)
{
	REAL(faccessat_fn, "faccessat");
	MAP(path, mode & W_OK, -1);
	return real_(dirfd, p_, mode, flags);
}

EXPORT ssize_t readlink(const char *path, char *out, size_t len)
{
	REAL(readlink_fn, "readlink");
	MAP(path, 0, -1);
	return real_(p_, out, len);
}

EXPORT ssize_t readlinkat(int dirfd, const char *path, char *out, size_t len)
{
	REAL(readlinkat_fn, "readlinkat");
	MAP(path, 0, -1);
	return real_(dirfd, p_, out, len);
}

EXPORT DIR *opendir(const char *path)
{
	REAL(opendir_fn, "opendir");
	MAP(path, 0, NULL);
	return real_(p_);
}

EXPORT int scandir(const char *path, struct dirent ***list, int (*sel)(const struct dirent *),
		   int (*cmp)(const struct dirent **, const struct dirent **))
{
	REAL(scandir_fn, "scandir");
	MAP(path, 0, -1);
	return real_(p_, list, sel, cmp);
}

EXPORT char *realpath(const char *path, char *resolved)
{
	char tmp[PATH_MAX];
	MAP(path, 0, NULL);
	if (p_ == path)
		return real_realpath(path, resolved);
	/* resolve into a buffer of our own, so a failure leaves no path of the tree in the caller's */
	if (!real_realpath(p_, tmp))
		return NULL;
	unmap(tmp);
	if (!resolved)
		return strdup(tmp);
	return strcpy(resolved, tmp);
}

EXPORT char *__realpath_chk(const char *path, char *resolved, size_t len)
{
	if (resolved && len < PATH_MAX) {
		fprintf(stderr, "srdsim sysfs: realpath given a buffer of %zu bytes\n", len);
		abort();	/* as the fortified realpath does */
	}
	return realpath(path, resolved);
}

EXPORT char *canonicalize_file_name(const char *path)
{
	return realpath(path, NULL);
}
