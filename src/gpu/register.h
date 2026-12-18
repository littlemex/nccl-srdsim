/* SPDX-License-Identifier: Apache-2.0 */
/* What one __cudaRegisterFatBinary handed over, recorded by register.c. */
#ifndef SRDSIM_GPU_REGISTER_H
#define SRDSIM_GPU_REGISTER_H

#include <stddef.h>

struct sg_registration {
	unsigned index;			/* order of registration in the process */
	unsigned version;		/* the wrapper's: 1 one image, 2 a device-linked image and its objects */
	const void *image;		/* the image the wrapper points at; for version 2 the linked one */
	size_t image_size;		/* 0 when it is not an image */
	const void **modules;		/* version 2: the relocatable fatbinaries, in the stub's order */
	size_t *module_size;
	unsigned nmodules;
	char **functions;		/* device names, as __cudaRegisterFunction passed them */
	const void **function_hosts;	/* the host stub each name was registered with */
	unsigned nfunctions;
	unsigned nvars;
	int ended, unregistered;
};

/* cudaErrorNotSupported, as the runtime numbers it */
#define SG_ERROR_NOT_SUPPORTED 801

/* Records e as this thread's last runtime error (cudaGetLastError); runtime.c owns it. */
void sg_rt_set_last_error(int e) __attribute__((visibility("hidden")));

#endif
