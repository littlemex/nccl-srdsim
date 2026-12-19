/* SPDX-License-Identifier: Apache-2.0 */
/*
 * A stand-in for the EFA device below the libfabric efa provider: the device,
 * its context, PDs, MRs and AHs. cq.c, qp.c and agent.c (queue.h) have the
 * CQs, the QPs and the movement of data.
 *
 * Built into libibverbs.so.1, exporting the symbols the provider links
 * against with the same symbol versions; libefa.so.1 (efadv.c) passes the
 * efadv calls on to it. Objects are laid out
 * with the real rdma-core headers, so the provider's inline verbs calls reach
 * the function pointers filled in here. Where the real libefa decides how a
 * device's answer looks to its caller, the stand-in answers the same way.
 *
 * Set SRDSIM_DEVICE_LOG=1 to log each call on stderr.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <ftw.h>
#include <pthread.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <sys/eventfd.h>
#include <time.h>
#include <sys/stat.h>
#include <unistd.h>

#include "device.h"

#define dlog sd_log

bool sd_log_enabled(void)
{
	static int on = -1;

	if (on < 0) {
		const char *v = getenv("SRDSIM_DEVICE_LOG");

		on = v && *v && strcmp(v, "0");
	}
	return on;
}

void sd_log(const char *fmt, ...)
{
	va_list ap;

	if (!sd_log_enabled())
		return;
	fprintf(stderr, "[srdsim-device %d] ", (int)getpid());
	va_start(ap, fmt);
	vfprintf(stderr, fmt, ap);
	va_end(ap);
	fputc('\n', stderr);
}


/* ---- a private sysfs tree ----------------------------------------------
 *
 * The provider reads the driver name, the PCI address and the verbs ABI
 * version from sysfs, below SYSFS_PATH as rdma-core does. The stand-in
 * writes a small tree of its own in a new private directory, points
 * SYSFS_PATH at it, and removes it when the process that made it exits.
 * Processes it starts inherit SYSFS_PATH and use the same tree, which a
 * marker file names as the stand-in's; two runs never share one. A
 * SYSFS_PATH set to any other tree is refused, since the provider would
 * read that tree and not the devices the stand-in offers.
 */

/* Every file and link is made under a private name and renamed into place, so no reader sees half of one. */
static int write_file(const char *path, const char *text)
{
	char tmp[1100];
	FILE *f;

	snprintf(tmp, sizeof(tmp), "%s.%d", path, (int)getpid());
	f = fopen(tmp, "w");
	if (!f)
		return -1;
	fputs(text, f);
	if (fclose(f) || rename(tmp, path)) {
		unlink(tmp);
		return -1;
	}
	return 0;
}

static int link_to(const char *target, const char *path)
{
	char tmp[1100];

	snprintf(tmp, sizeof(tmp), "%s.%d", path, (int)getpid());
	unlink(tmp);
	if (symlink(target, tmp) || rename(tmp, path)) {
		unlink(tmp);
		return -1;
	}
	return 0;
}

static int mkdirs(const char *path)
{
	char buf[PATH_MAX];
	size_t i, n = strlen(path);

	if (n >= sizeof(buf))
		return -1;
	memcpy(buf, path, n + 1);
	for (i = 1; i <= n; i++) {
		if (buf[i] == '/' || buf[i] == '\0') {
			char c = buf[i];

			buf[i] = '\0';
			if (mkdir(buf, 0755) && errno != EEXIST)
				return -1;
			buf[i] = c;
		}
	}
	return 0;
}

/* Short enough that every path below it fits in ibv_device.ibdev_path. */
static char sysfs_root[160];

/*
 * Each device's name and PCI address. SRDSIM_DEVICE_PCI lists the addresses, comma separated, and then
 * also says how many devices there are; SRDSIM_DEVICE_NAMES lists the names. Without them the devices are
 * srdsim0, srdsim1, ... at 0000:00:10.0, 0000:00:11.0, ... A machine's own layout (a profile in
 * profiles/, through tools/hwloc_xml.py --device-pci) lets a library that picks a NIC by PCI address see that machine's.
 */
struct sd_ident {
	char name[IBV_SYSFS_NAME_MAX];
	char pci[16];
};

static struct sd_ident ids[32];

/* The n-th comma-separated field of list into out, or 0 when list has fewer. */
static int field(const char *list, int n, char *out, size_t len)
{
	const char *f = list, *end;

	while (n-- > 0) {
		f = strchr(f, ',');
		if (!f)
			return 0;
		f++;
	}
	end = strchr(f, ',');
	if (!end)
		end = f + strlen(f);
	if (end == f || (size_t)(end - f) >= len)
		return 0;
	memcpy(out, f, (size_t)(end - f));
	out[end - f] = '\0';
	return 1;
}

static int device_count(void);

/* How many comma-separated fields list has. */
static int fields(const char *list)
{
	int n = 1;

	for (; *list; list++)
		n += *list == ',';
	return n;
}

static int identify(void)
{
	const char *pci = getenv("SRDSIM_DEVICE_PCI"), *names = getenv("SRDSIM_DEVICE_NAMES");
	int n = 0, i;

	if (pci && *pci) {
		while (n < 32 && field(pci, n, ids[n].pci, sizeof(ids[n].pci)))
			n++;
		/* an empty or over-long field, or more than 32, would otherwise end the list there unnoticed */
		if (n != fields(pci)) {
			fprintf(stderr, "srdsim device: SRDSIM_DEVICE_PCI has %d fields; only the first %d are usable "
				"addresses\n", fields(pci), n);
			return -1;
		}
	} else {
		n = device_count();
	}
	if (names && *names && fields(names) != n) {
		fprintf(stderr, "srdsim device: SRDSIM_DEVICE_NAMES has %d names for %d devices\n", fields(names), n);
		return -1;
	}
	for (i = 0; i < n; i++) {
		unsigned d, b, s2, f;

		if (!(pci && *pci))
			snprintf(ids[i].pci, sizeof(ids[i].pci), "0000:00:%02x.0", 0x10 + i);
		else if (sscanf(ids[i].pci, "%x:%x:%x.%x", &d, &b, &s2, &f) != 4)
			return -1;
		if (!(names && *names))
			snprintf(ids[i].name, sizeof(ids[i].name), "srdsim%d", i);
		else if (!field(names, i, ids[i].name, sizeof(ids[i].name)))
			return -1;	/* empty or longer than a device name */
	}
	return n;
}

#define SD_SYSFS_MARKER "srdsim-device-tree"

static pid_t sysfs_owner;

static int rm_entry(const char *path, const struct stat *st, int flag, struct FTW *ftw)
{
	(void)st; (void)flag; (void)ftw;
	return remove(path);
}

static void sysfs_remove(void)
{
	/* a forked child that exits leaves the tree to the process that made it */
	if (getpid() == sysfs_owner && *sysfs_root)
		nftw(sysfs_root, rm_entry, 16, FTW_DEPTH | FTW_PHYS);
}

static const char *sysfs_tree(int ndev)
{
	char p[1024], t[1024];
	const char *tmp = getenv("TMPDIR"), *set = getenv("SYSFS_PATH");
	int i;

	if (set && *set) {
		struct stat st;

		snprintf(p, sizeof(p), "%s/" SD_SYSFS_MARKER, set);
		if (strlen(set) >= sizeof(sysfs_root) || lstat(p, &st) || !S_ISREG(st.st_mode) ||
		    st.st_uid != getuid()) {
			dlog("SYSFS_PATH=%s is not a device tree the stand-in made; unset it", set);
			return NULL;
		}
		snprintf(sysfs_root, sizeof(sysfs_root), "%s", set);
		return sysfs_root;	/* made by the process that started this one */
	}
	if (snprintf(sysfs_root, sizeof(sysfs_root), "%s/srdsim-sysfs-XXXXXX", tmp && *tmp ? tmp : "/tmp") >=
	    (int)sizeof(sysfs_root) || !mkdtemp(sysfs_root)) {
		*sysfs_root = '\0';
		return NULL;
	}
	sysfs_owner = getpid();
	atexit(sysfs_remove);
	snprintf(p, sizeof(p), "%s/class/infiniband_verbs", sysfs_root);
	snprintf(t, sizeof(t), "%s/bus/pci/drivers/efa", sysfs_root);
	if (mkdirs(p) || mkdirs(t))
		return NULL;
	snprintf(p, sizeof(p), "%s/class/infiniband_verbs/abi_version", sysfs_root);
	if (write_file(p, SD_VERBS_ABI_VERSION "\n"))
		return NULL;
	for (i = 0; i < ndev; i++) {
		char dev[512];

		snprintf(dev, sizeof(dev), "%s/devices/pci%.7s/%.15s", sysfs_root, ids[i].pci, ids[i].pci);
		if (mkdirs(dev))
			return NULL;
		snprintf(p, sizeof(p), "%s/vendor", dev);
		snprintf(t, sizeof(t), "0x%04x\n", SD_VENDOR_ID);
		if (write_file(p, t))
			return NULL;
		snprintf(p, sizeof(p), "%s/device", dev);
		snprintf(t, sizeof(t), "0x%04x\n", SD_VENDOR_PART_ID);
		if (write_file(p, t))
			return NULL;
		snprintf(p, sizeof(p), "%s/driver", dev);
		snprintf(t, sizeof(t), "%s/bus/pci/drivers/efa", sysfs_root);
		if (link_to(t, p))
			return NULL;
		snprintf(p, sizeof(p), "%s/class/infiniband/%.63s", sysfs_root, ids[i].name);
		if (mkdirs(p))
			return NULL;
		snprintf(p, sizeof(p), "%s/class/infiniband/%.63s/device", sysfs_root, ids[i].name);
		if (link_to(dev, p))
			return NULL;
	}
	/* last, so a process started from this one finds the tree whole or not at all */
	snprintf(p, sizeof(p), "%s/" SD_SYSFS_MARKER, sysfs_root);
	if (write_file(p, "\n"))
		return NULL;
	setenv("SYSFS_PATH", sysfs_root, 1);
	dlog("SYSFS_PATH=%s", sysfs_root);
	return sysfs_root;
}

/* ---- device and context ---------------------------------------------- */

#define ctx_of sd_ctx

static int device_count(void)
{
	const char *v = getenv("SRDSIM_DEVICE_COUNT");
	int n = v ? atoi(v) : 1;

	return n < 0 ? 0 : n > 32 ? 32 : n;
}

/*
 * The devices, made once and kept for the life of the process. rdma-core does the same: a context keeps
 * pointing at its ibv_device, and the efa provider reads the device's name through it long after
 * ibv_free_device_list, which frees only the array.
 */
static struct sd_device *devices[32];
static int ndevices = -1;
static pthread_mutex_t devices_lock = PTHREAD_MUTEX_INITIALIZER;

static int make_devices(void)
{
	int n = identify(), i;
	const char *root;

	if (n < 0) {
		fprintf(stderr, "srdsim device: SRDSIM_DEVICE_PCI or SRDSIM_DEVICE_NAMES does not describe the devices "
			"(see above), or holds an address that is not DOMAIN:BUS:DEV.FN, or a name that is empty or too long\n");
		errno = EINVAL;
		return -1;
	}
	root = sysfs_tree(n);

	if (!root) {
		dlog("cannot write the sysfs tree under %s", sysfs_root);
		errno = EIO;
		return -1;
	}
	for (i = 0; i < n; i++) {
		struct sd_device *d = calloc(1, sizeof(*d));

		if (!d) {
			while (i-- > 0) {
				free(devices[i]);
				devices[i] = NULL;
			}
			errno = ENOMEM;
			return -1;
		}
		d->index = i;
		d->dev.node_type = IBV_NODE_UNSPECIFIED;
		d->dev.transport_type = IBV_TRANSPORT_UNSPECIFIED;
		snprintf(d->dev.name, sizeof(d->dev.name), "%.63s", ids[i].name);
		snprintf(d->dev.dev_name, sizeof(d->dev.dev_name), "uverbs%d", i);
		snprintf(d->dev.dev_path, sizeof(d->dev.dev_path), "/nonexistent/srdsim/uverbs%d", i);
		snprintf(d->dev.ibdev_path, sizeof(d->dev.ibdev_path), "%.160s/class/infiniband/%.63s", root, ids[i].name);
		devices[i] = d;
	}
	ndevices = n;
	return 0;
}

EXPORT struct ibv_device **ibv_get_device_list(int *num_devices)
{
	struct ibv_device **list;
	int i, err = 0;

	pthread_mutex_lock(&devices_lock);
	if (ndevices < 0 && make_devices())
		err = errno;
	pthread_mutex_unlock(&devices_lock);
	if (err) {
		errno = err;
		return NULL;
	}
	list = calloc((size_t)ndevices + 1, sizeof(*list));
	if (!list) {
		errno = ENOMEM;
		return NULL;
	}
	for (i = 0; i < ndevices; i++)
		list[i] = &devices[i]->dev;
	if (num_devices)
		*num_devices = ndevices;
	dlog("get_device_list -> %d", ndevices);
	return list;
}

EXPORT void ibv_free_device_list(struct ibv_device **list)
{
	free(list);
}

static int sd_query_port(struct ibv_context *c, uint8_t port, struct ibv_port_attr *a, size_t len);

EXPORT struct ibv_context *ibv_open_device(struct ibv_device *device)
{
	struct sd_context *sc = calloc(1, sizeof(*sc));
	struct ibv_context *c;

	if (!sc) {
		errno = ENOMEM;
		return NULL;
	}
	sc->device = (struct sd_device *)device;
	pthread_mutex_init(&sc->lock, NULL);
	sc->next_ahn = 1;
	sc->next_key = 0x100;
	sc->vctx.sz = sizeof(sc->vctx);
	sc->vctx.query_port = sd_query_port;
	c = &sc->vctx.context;
	c->device = device;
	c->abi_compat = __VERBS_ABI_IS_EXTENDED;
	c->cmd_fd = eventfd(0, EFD_CLOEXEC);
	c->async_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
	c->num_comp_vectors = SD_NUM_COMP_VECTORS;
	pthread_mutex_init(&c->mutex, NULL);
	if (sd_agent_start(sc)) {
		int err = errno;

		pthread_mutex_destroy(&sc->lock);
		close(c->cmd_fd);
		close(c->async_fd);
		free(sc);
		errno = err;
		return NULL;
	}
	dlog("open_device %s -> ctx %p", device->name, (void *)c);
	return c;
}

EXPORT int ibv_close_device(struct ibv_context *c)
{
	struct sd_context *sc = ctx_of(c);

	dlog("close_device ctx %p", (void *)c);
	pthread_mutex_lock(&sc->lock);
	if (sc->qps || sc->mrs || sc->ahs) {
		pthread_mutex_unlock(&sc->lock);
		/* freeing it would leave those objects pointing at freed memory */
		dlog("close_device ctx %p -> EBUSY: QPs, MRs or AHs remain", (void *)c);
		return EBUSY;
	}
	pthread_mutex_unlock(&sc->lock);
	sd_agent_stop(sc);
	if (c->cmd_fd >= 0)
		close(c->cmd_fd);
	if (c->async_fd >= 0)
		close(c->async_fd);
	pthread_mutex_destroy(&sc->lock);
	free(sc);
	return 0;
}

EXPORT int ibv_query_device(struct ibv_context *c, struct ibv_device_attr *a)
{
	struct sd_context *sc = ctx_of(c);

	memset(a, 0, sizeof(*a));
	snprintf(a->fw_ver, sizeof(a->fw_ver), "0.0.0.0");
	a->node_guid = htobe64(0x02000000efa00000ULL | (uint64_t)sc->device->index);
	a->sys_image_guid = a->node_guid;
	a->max_mr_size = SD_MAX_MR_SIZE;
	a->page_size_cap = SD_PAGE_SIZE_CAP;
	a->vendor_id = SD_VENDOR_ID;
	a->vendor_part_id = SD_VENDOR_PART_ID;
	a->hw_ver = SD_HW_VER;
	a->max_qp = SD_MAX_QP;
	a->max_qp_wr = SD_MAX_QP_WR;
	a->max_sge = SD_MAX_SGE;
	a->max_sge_rd = SD_MAX_SGE_RD;
	a->max_cq = SD_MAX_CQ;
	a->max_cqe = SD_MAX_CQE;
	a->max_mr = SD_MAX_MR;
	a->max_pd = SD_MAX_PD;
	a->max_ah = SD_MAX_AH;
	a->max_pkeys = 1;
	a->atomic_cap = IBV_ATOMIC_NONE;
	a->phys_port_cnt = 1;
	return 0;
}

static int sd_query_port(struct ibv_context *c, uint8_t port, struct ibv_port_attr *a, size_t len)
{
	struct ibv_port_attr p;

	(void)c;
	if (port != 1)
		return EINVAL;
	memset(&p, 0, sizeof(p));
	p.state = IBV_PORT_ACTIVE;
	p.max_mtu = IBV_MTU_4096;
	p.active_mtu = IBV_MTU_4096;
	p.gid_tbl_len = 1;
	p.max_msg_sz = SD_PORT_MAX_MSG_SZ;
	p.pkey_tbl_len = 1;
	p.lmc = 1;
	p.max_vl_num = 1;
	p.link_layer = IBV_LINK_LAYER_UNSPECIFIED;
	memcpy(a, &p, len < sizeof(p) ? len : sizeof(p));
	return 0;
}

#undef ibv_query_port
EXPORT int ibv_query_port(struct ibv_context *c, uint8_t port, struct _compat_ibv_port_attr *a)
{
	/*
	 * This symbol is for callers built with the older, smaller struct, which rdma-core keeps as
	 * _compat_ibv_port_attr (libibverbs/verbs.c, not installed): struct ibv_port_attr up to link_layer and
	 * flags, without the fields added since. Only that much is theirs to write.
	 */
	return sd_query_port(c, port, (struct ibv_port_attr *)a, offsetof(struct ibv_port_attr, port_cap_flags2));
}

#if SD_HAVE_IBV_QUERY_PORT_SPEED
EXPORT int ibv_query_port_speed(struct ibv_context *c, uint32_t port, uint64_t *speed)
{
	(void)c; (void)speed;
	if (port != 1)
		return EINVAL;
	/*
	 * rdma-core answers this from the kernel (providers/efa/verbs.c, ibv_cmd_query_port_speed) and returns
	 * EOPNOTSUPP where nothing answers (libibverbs/dummy_ops.c). The stand-in has no link speed to give, so it
	 * answers as a device without one, and a caller falls back to active_speed and active_width of
	 * ibv_query_port, as libfabric's EFA provider does (prov/efa/src/efa_prov_info.c).
	 */
	return EOPNOTSUPP;
}
#endif

EXPORT int ibv_query_gid(struct ibv_context *c, uint8_t port, int index, union ibv_gid *gid)
{
	struct sd_context *sc = ctx_of(c);

	if (port != 1 || index != 0)
		return -1;
	sd_gid_of(sc->device->index, gid);
	return 0;
}

void sd_gid_of(int device, union ibv_gid *gid)
{
	memset(gid, 0, sizeof(*gid));
	gid->raw[0] = 0xfe;
	gid->raw[1] = 0x80;
	gid->raw[8] = 0x02;
	gid->raw[13] = 0xef;
	gid->raw[14] = 0xa0;
	gid->raw[15] = (uint8_t)device;
}

static int fork_initialized;

EXPORT int ibv_fork_init(void)
{
	fork_initialized = 1;
	return 0;
}

EXPORT enum ibv_fork_status ibv_is_fork_initialized(void)
{
	return fork_initialized ? IBV_FORK_ENABLED : IBV_FORK_DISABLED;
}

/* ---- PD and MR ---------------------------------------------------------- */

/*
 * Like the kernel, refuse to destroy an object that another live object
 * still refers to: a PD with MRs, QPs or AHs, a CQ with QPs, a completion
 * channel with CQs.
 */
EXPORT struct ibv_pd *ibv_alloc_pd(struct ibv_context *c)
{
	struct sd_pd *p = calloc(1, sizeof(*p));

	if (!p) {
		errno = ENOMEM;
		return NULL;
	}
	p->pd.context = c;
	dlog("alloc_pd -> %p", (void *)p);
	return &p->pd;
}

EXPORT int ibv_dealloc_pd(struct ibv_pd *pd)
{
	struct sd_pd *p = (struct sd_pd *)pd;
	int n = atomic_load(&p->users);

	if (n) {
		dlog("dealloc_pd %p -> EBUSY (%d users)", (void *)pd, n);
		return EBUSY;
	}
	dlog("dealloc_pd %p", (void *)pd);
	free(p);
	return 0;
}

enum { SD_VT_DRAW, SD_VT_MEDIAN, SD_VT_OFF };
static int vt_mode = -1;
static uint64_t vt_seed;
static pthread_once_t vt_once = PTHREAD_ONCE_INIT;

static void vt_init(void)
{
	const char *v = getenv("SRDSIM_VERB_TIME"), *seed = getenv("SRDSIM_SEED");

	vt_mode = !v || !*v || !strcmp(v, "draw") ? SD_VT_DRAW : !strcmp(v, "median") ? SD_VT_MEDIAN :
		  !strcmp(v, "off") ? SD_VT_OFF : -1;
	if (vt_mode < 0) {
		fprintf(stderr, "srdsim: SRDSIM_VERB_TIME=%s is not draw, median or off\n", v);
		abort();
	}
	vt_seed = seed && *seed ? strtoull(seed, NULL, 0) : (uint64_t)getpid() * 0x9e3779b97f4a7c15ULL;
}

/* A value of the quantile function through (0.1, p10), (0.5, median) and (0.9, p90), flat outside them. */
static double vt_quantile(const double q[3], double u)
{
	if (u <= 0.1)
		return q[0];
	if (u <= 0.5)
		return q[0] + (q[1] - q[0]) * (u - 0.1) / 0.4;
	if (u <= 0.9)
		return q[1] + (q[2] - q[1]) * (u - 0.5) / 0.4;
	return q[2];
}

void sd_verb_wait(enum sd_verb v)
{
	static const double times[SD_VERB_N][3] = SD_VERB_TIME_US;
	static _Thread_local uint64_t state;
	double us;

	pthread_once(&vt_once, vt_init);
	if (vt_mode == SD_VT_OFF)
		return;
	if (vt_mode == SD_VT_MEDIAN) {
		us = times[v][1];
	} else {
		/* splitmix64, one sequence per thread from the seed and the thread's first draw's address */
		if (!state)
			state = vt_seed ^ (uint64_t)(uintptr_t)&state;
		uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
		z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
		z ^= z >> 31;
		us = vt_quantile(times[v], (double)(z >> 11) / 9007199254740992.0);
	}
	/*
	 * Sleep to 100 us before the deadline and spin the rest: a sleep alone ends late by the thread's timer slack
	 * (50 us by default), which is a sixth of a verb's time.
	 */
	struct timespec now, until;
	clock_gettime(CLOCK_MONOTONIC, &now);
	const int64_t end = (int64_t)now.tv_sec * 1000000000 + now.tv_nsec + (int64_t)(us * 1e3);
	const int64_t wake = end - 100000;
	if (wake > (int64_t)now.tv_sec * 1000000000 + now.tv_nsec) {
		until.tv_sec = wake / 1000000000;
		until.tv_nsec = wake % 1000000000;
		while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &until, NULL) == EINTR)
			;
	}
	do
		clock_gettime(CLOCK_MONOTONIC, &now);
	while ((int64_t)now.tv_sec * 1000000000 + now.tv_nsec < end);
}


EXPORT struct ibv_mr *ibv_reg_mr_iova2(struct ibv_pd *pd, void *addr, size_t length,
				       uint64_t iova, unsigned int access)
{
	sd_verb_wait(SD_VERB_REG_MR);
	struct sd_context *sc = ctx_of(pd->context);
	struct sd_mr *m;

	if (!length || length > SD_MAX_MR_SIZE) {
		errno = EINVAL;
		return NULL;
	}
	m = calloc(1, sizeof(*m));
	if (!m) {
		errno = ENOMEM;
		return NULL;
	}
	m->mr_type = 0;
	m->access = (int)access;
	m->iova = iova;
	m->ibv_mr.context = pd->context;
	m->ibv_mr.pd = pd;
	m->ibv_mr.addr = addr;
	m->ibv_mr.length = length;
	m->host = sd_gpu_pin_va(addr, length, &m->gpu_pinned);
	if (!m->host) {
		dlog("reg_mr %p+%zu -> %s (the GPU stand-in refused the range)", addr, length, strerror(errno));
		free(m);
		return NULL;
	}
	use(&((struct sd_pd *)pd)->users, 1);
	pthread_mutex_lock(&sc->lock);
	m->ibv_mr.lkey = m->ibv_mr.rkey = m->ibv_mr.handle = sc->next_key++;
	m->next = sc->mrs;
	sc->mrs = m;
	pthread_mutex_unlock(&sc->lock);
	dlog("reg_mr %p+%zu iova 0x%llx access 0x%x -> key 0x%x", addr, length,
	     (unsigned long long)iova, access, m->ibv_mr.lkey);
	return &m->ibv_mr;
}

/*
 * The CUDA-enabled efa provider also links the IBVERBS_1.1 form, which verbs.h's ibv_reg_mr macro calls when
 * the access flags are a constant without IBV_ACCESS_OPTIONAL_RANGE: the same registration, IOVA = address.
 */
#undef ibv_reg_mr
EXPORT struct ibv_mr *ibv_reg_mr(struct ibv_pd *pd, void *addr, size_t length, int access)
{
	return ibv_reg_mr_iova2(pd, addr, length, (uintptr_t)addr, (unsigned int)access);
}

struct sd_mr *sd_mr_find(struct sd_context *ctx, uint32_t key)
{
	struct sd_mr *m;

	for (m = ctx->mrs; m; m = m->next)
		if (m->ibv_mr.lkey == key)
			return m;
	return NULL;
}

/*
 * Only with SRDSIM_DEVICE_DMABUF=1, and only for a DMA-BUF of the GPU stand-in (src/gpu): without it the
 * call fails with EOPNOTSUPP, as it always did, and the provider registers by address instead.
 */
EXPORT struct ibv_mr *ibv_reg_dmabuf_mr(struct ibv_pd *pd, uint64_t offset, size_t length,
					uint64_t iova, int fd, int access)
{
	sd_verb_wait(SD_VERB_REG_DMABUF_MR);
	struct sd_context *sc = ctx_of(pd->context);
	const char *on = getenv("SRDSIM_DEVICE_DMABUF");
	unsigned char *host;
	struct sd_mr *m;

	if (!on || strcmp(on, "1")) {
		dlog("reg_dmabuf_mr -> EOPNOTSUPP");
		errno = EOPNOTSUPP;
		return NULL;
	}
	if (!length || length > SD_MAX_MR_SIZE) {
		errno = EINVAL;
		return NULL;
	}
	host = sd_gpu_pin_dmabuf(fd, offset, length);
	if (!host) {
		dlog("reg_dmabuf_mr fd %d+%llu -> %s", fd, (unsigned long long)offset, strerror(errno));
		return NULL;
	}
	m = calloc(1, sizeof(*m));
	if (!m) {
		sd_gpu_unpin(host);
		errno = ENOMEM;
		return NULL;
	}
	m->mr_type = 1;			/* IBV_MR_TYPE_DMABUF_MR */
	m->access = access;
	m->iova = iova;
	m->host = host;
	m->gpu_pinned = 1;
	m->ibv_mr.context = pd->context;
	m->ibv_mr.pd = pd;
	m->ibv_mr.addr = (void *)(uintptr_t)iova;
	m->ibv_mr.length = length;
	use(&((struct sd_pd *)pd)->users, 1);
	pthread_mutex_lock(&sc->lock);
	m->ibv_mr.lkey = m->ibv_mr.rkey = m->ibv_mr.handle = sc->next_key++;
	m->next = sc->mrs;
	sc->mrs = m;
	pthread_mutex_unlock(&sc->lock);
	dlog("reg_dmabuf_mr fd %d+%llu len %zu iova 0x%llx access 0x%x -> key 0x%x", fd, (unsigned long long)offset,
	     length, (unsigned long long)iova, access, m->ibv_mr.lkey);
	return &m->ibv_mr;
}

EXPORT int ibv_dereg_mr(struct ibv_mr *mr)
{
	sd_verb_wait(SD_VERB_DEREG_MR);
	struct sd_context *sc = ctx_of(mr->context);
	struct sd_mr **p;

	dlog("dereg_mr key 0x%x", mr->lkey);
	pthread_mutex_lock(&sc->lock);
	for (p = &sc->mrs; *p; p = &(*p)->next)
		if (&(*p)->ibv_mr == mr) {
			*p = (*p)->next;
			break;
		}
	pthread_mutex_unlock(&sc->lock);
	use(&((struct sd_pd *)mr->pd)->users, -1);
	if (((struct sd_mr *)mr)->gpu_pinned)
		sd_gpu_unpin(((struct sd_mr *)mr)->host);
	free((struct sd_mr *)mr);
	return 0;
}

EXPORT int sd_efadv_query_mr(struct ibv_mr *ibvmr, struct efadv_mr_attr *attr, uint32_t inlen)
{
	(void)ibvmr;
	if (inlen < offsetof(struct efadv_mr_attr, ic_id_validity))
		return EINVAL;
	memset(attr, 0, inlen < sizeof(*attr) ? inlen : sizeof(*attr));
	return 0;
}

/* ---- AH ------------------------------------------------------------------- */

static bool ahn_live(struct sd_context *sc, uint16_t ahn)
{
	struct sd_ah *a;

	for (a = sc->ahs; a; a = a->next)
		if (a->ahn == ahn)
			return true;
	return false;
}

EXPORT struct ibv_ah *ibv_create_ah(struct ibv_pd *pd, struct ibv_ah_attr *attr)
{
	struct sd_context *sc = ctx_of(pd->context);
	struct sd_ah *a = calloc(1, sizeof(*a));

	if (!a) {
		errno = ENOMEM;
		return NULL;
	}
	a->ah.context = pd->context;
	a->ah.pd = pd;
	a->gid = attr->grh.dgid;
	use(&((struct sd_pd *)pd)->users, 1);
	pthread_mutex_lock(&sc->lock);
	/*
	 * assumed: the device has one AH number per destination GID in a PD, and every AH created for that GID
	 * gets it. A receive completion names its sender by that number (slid) and the sender's QP number,
	 * which the efa provider looks up together, so two numbers for one GID would leave the lookup to chance.
	 */
	{
		struct sd_ah *o;

		for (o = sc->ahs; o; o = o->next)
			if (o->ah.pd == pd && !memcmp(o->gid.raw, a->gid.raw, sizeof(a->gid.raw)))
				break;
		if (o) {
			a->ahn = o->ahn;
		} else {
			/* 0xffff means "no AH" in a completion; a number still in use is skipped */
			do {
				a->ahn = sc->next_ahn++;
			} while (a->ahn == 0 || a->ahn == 0xffff || ahn_live(sc, a->ahn));
		}
	}
	a->next = sc->ahs;
	sc->ahs = a;
	pthread_mutex_unlock(&sc->lock);
	a->ah.handle = a->ahn;
	dlog("create_ah -> ahn %u", a->ahn);
	return &a->ah;
}

uint16_t sd_ahn_of(struct sd_context *ctx, struct ibv_pd *pd, const union ibv_gid *gid)
{
	struct sd_ah *a;

	for (a = ctx->ahs; a; a = a->next)
		if (a->ah.pd == pd && !memcmp(a->gid.raw, gid->raw, sizeof(gid->raw)))
			return a->ahn;
	return 0xffff;
}

EXPORT int ibv_destroy_ah(struct ibv_ah *ah)
{
	struct sd_context *sc = ctx_of(ah->context);
	struct sd_ah **p;

	pthread_mutex_lock(&sc->lock);
	for (p = &sc->ahs; *p; p = &(*p)->next)
		if (&(*p)->ah == ah) {
			*p = (*p)->next;
			break;
		}
	pthread_mutex_unlock(&sc->lock);
	dlog("destroy_ah ahn %u", ((struct sd_ah *)ah)->ahn);
	use(&((struct sd_pd *)ah->pd)->users, -1);
	free(ah);
	return 0;
}

EXPORT int sd_efadv_query_ah(struct ibv_ah *ibvah, struct efadv_ah_attr *attr, uint32_t inlen)
{
	if (inlen < offsetof(struct efadv_ah_attr, reserved))
		return EINVAL;
	memset(attr, 0, inlen < sizeof(*attr) ? inlen : sizeof(*attr));
	attr->ahn = ((struct sd_ah *)ibvah)->ahn;
	return 0;
}

/*
 * SRDSIM_EFA_DEVICE_CAPS overrides the capability bits, so that code which
 * behaves differently on devices with and without a capability can be run
 * both ways.
 */
static uint32_t device_caps(void)
{
	const char *v = getenv("SRDSIM_EFA_DEVICE_CAPS");

	return v && *v ? (uint32_t)strtoul(v, NULL, 0) : SD_EFA_DEVICE_CAPS;
}

/* ---- efadv device query ------------------------------------------------- */

EXPORT int sd_efadv_query_device(struct ibv_context *c, struct efadv_device_attr *attr, uint32_t inlen)
{
	struct efadv_device_attr a;

	(void)c;
	if (inlen < offsetof(struct efadv_device_attr, device_caps))
		return EINVAL;
	memset(&a, 0, sizeof(a));
	a.max_sq_wr = SD_EFA_MAX_SQ_WR;
	a.max_rq_wr = SD_EFA_MAX_RQ_WR;
	a.max_sq_sge = SD_EFA_MAX_SQ_SGE;
	a.max_rq_sge = SD_EFA_MAX_RQ_SGE;
	a.inline_buf_size = SD_EFA_INLINE_BUF_SIZE;
	a.device_caps = device_caps();
	a.max_rdma_size = SD_EFA_MAX_RDMA_SIZE;
	memcpy(attr, &a, inlen < sizeof(a) ? inlen : sizeof(a));
	return 0;
}

#if SD_HAVE_EFADV_QUEUE_DEPTH
/*
 * The deepest queue a QP with these limits can have. rdma-core works it out from the size of the device's send
 * queue memory and the size of one work request; the stand-in's queues hold any work request of the sizes it
 * accepts, so the depth is the one it reports in efadv_query_device. It has no wide work requests, so inline
 * data beyond inline_buf_size is refused, as on a device whose inline_buf_size_ex is not larger.
 */
EXPORT int sd_efadv_get_max_sq_depth(struct ibv_context *c, struct efadv_sq_depth_attr *attr, uint32_t inlen)
{
	(void)c;
	if (inlen < offsetof(struct efadv_sq_depth_attr, max_inline_data) + sizeof(attr->max_inline_data) ||
	    attr->comp_mask)
		return -EINVAL;
	if (attr->max_send_sge > SD_EFA_MAX_SQ_SGE || attr->max_rdma_sge > SD_MAX_SGE_RD ||
	    attr->max_inline_data > SD_EFA_INLINE_BUF_SIZE)
		return -EINVAL;
	return SD_EFA_MAX_SQ_WR;
}

EXPORT int sd_efadv_get_max_rq_depth(struct ibv_context *c, struct efadv_rq_depth_attr *attr, uint32_t inlen)
{
	(void)c;
	if (inlen < offsetof(struct efadv_rq_depth_attr, max_recv_sge) + sizeof(attr->max_recv_sge) ||
	    attr->comp_mask)
		return -EINVAL;
	if (attr->max_recv_sge > SD_EFA_MAX_RQ_SGE)
		return -EINVAL;
	/* As rdma-core: the receive queue is counted in scatter entries. */
	return SD_EFA_MAX_RQ_WR / (attr->max_recv_sge ? attr->max_recv_sge : 1);
}
#endif

/*
 * ---- completion counters -------------------------------------------------
 *
 * The stand-in has no completion counters, and says so the way rdma-core does for a device without them: the
 * capability query fails with EOPNOTSUPP, EFADV_DEVICE_ATTR_CAPS_COMP_CNTR is not in device_caps, and creating
 * one fails. A caller that checks either of the first two never creates one, so the calls that take a counter
 * cannot be reached with one the stand-in made; they fail the same way.
 */
#if SD_HAVE_EFADV_COMP_CNTR
EXPORT struct ibv_comp_cntr *sd_efadv_create_comp_cntr(struct ibv_context *c, struct ibv_comp_cntr_init_attr *attr,
						      struct efadv_comp_cntr_init_attr *efa_attr, uint32_t inlen)
{
	(void)c; (void)attr; (void)efa_attr; (void)inlen;
	errno = EOPNOTSUPP;
	return NULL;
}
#endif

#if SD_HAVE_IBV_COMP_CNTR
EXPORT int _ibv_query_comp_cntr_caps(struct ibv_context *c, struct ibv_comp_cntr_caps *caps, size_t caps_size)
{
	(void)c;
	memset(caps, 0, caps_size);
	return EOPNOTSUPP;
}

EXPORT struct ibv_comp_cntr *ibv_create_comp_cntr(struct ibv_context *c, struct ibv_comp_cntr_init_attr *attr)
{
	(void)c; (void)attr;
	errno = EOPNOTSUPP;
	return NULL;
}

EXPORT int ibv_destroy_comp_cntr(struct ibv_comp_cntr *cc) { (void)cc; return EOPNOTSUPP; }
EXPORT int ibv_set_comp_cntr(struct ibv_comp_cntr *cc, uint64_t v) { (void)cc; (void)v; return EOPNOTSUPP; }
EXPORT int ibv_set_err_comp_cntr(struct ibv_comp_cntr *cc, uint64_t v) { (void)cc; (void)v; return EOPNOTSUPP; }
EXPORT int ibv_inc_comp_cntr(struct ibv_comp_cntr *cc, uint64_t n) { (void)cc; (void)n; return EOPNOTSUPP; }
EXPORT int ibv_inc_err_comp_cntr(struct ibv_comp_cntr *cc, uint64_t n) { (void)cc; (void)n; return EOPNOTSUPP; }
EXPORT int ibv_read_comp_cntr(struct ibv_comp_cntr *cc, uint64_t *v) { (void)cc; (void)v; return EOPNOTSUPP; }
EXPORT int ibv_read_err_comp_cntr(struct ibv_comp_cntr *cc, uint64_t *v) { (void)cc; (void)v; return EOPNOTSUPP; }

EXPORT int ibv_qp_attach_comp_cntr(struct ibv_qp *qp, struct ibv_comp_cntr *cc,
				   struct ibv_qp_attach_comp_cntr_attr *attr)
{
	(void)qp; (void)cc; (void)attr;
	return EOPNOTSUPP;
}
#endif
