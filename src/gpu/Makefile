# SPDX-License-Identifier: Apache-2.0
# Builds the GPU stand-in in OUT: libcuda.so.1, libcudart.so.<major> and libnvidia-ml.so.1, with the
# unversioned names (libcuda.so, libcudart.so) that dlopen callers and the linker look for.
#
#   make -C src/gpu OUT=/path/to/dir CUDA_INCLUDE=/path/to/cuda/include [MUTATION=-DSG_MUTATION_...]
#
# CUDA_INCLUDE is the include directory of the CUDA toolkit headers the stand-in is built for
# (cuda.h, cudaTypedefs.h, cuda_runtime_api.h, driver_types.h); gen/cuda-<CUDA_VERSION>.h must have
# been generated from the same headers (gen_tables.py --check says whether it was). The runtime and NVML
# find the driver next to themselves ($ORIGIN), never another libcuda.so.1 on the library path.
CC ?= cc
CFLAGS ?= -O2 -g
OUT ?= lib
CUDA_INCLUDE ?= /usr/local/cuda/include
SRC := $(dir $(lastword $(MAKEFILE_LIST)))

CUDA_VERSION_NUMBER := $(shell printf '#include <cuda.h>\nCUDA_VERSION\n' | $(CC) -E -P -I$(CUDA_INCLUDE) -x c - | tail -1)
CUDART_MAJOR := $(shell echo $$(( $(CUDA_VERSION_NUMBER) / 1000 )))

ALL_CFLAGS := $(CFLAGS) $(MUTATION) -std=gnu11 -fPIC -Wall -Wextra -Werror -Wno-unused-parameter -fvisibility=hidden \
	-I$(SRC) -I$(CUDA_INCLUDE) -DCUDA_VERSION_NUMBER=$(CUDA_VERSION_NUMBER)
LDFLAGS_LIB := -shared -Wl,-z,nodelete -Wl,-Bsymbolic -Wl,--no-undefined
DRIVER_SRC := $(addprefix $(SRC),driver.c memory.c stream.c)
HEADERS := $(addprefix $(SRC),gpu.h profile.h impls.h srdsim_gpu_contract.h gen/cuda-$(CUDA_VERSION_NUMBER).h)

all: $(OUT)/libcuda.so.1 $(OUT)/libcudart.so.$(CUDART_MAJOR) $(OUT)/libnvidia-ml.so.1

$(OUT):
	mkdir -p $@

$(OUT)/libcuda.so.1: $(DRIVER_SRC) $(HEADERS) | $(OUT)
	$(CC) $(ALL_CFLAGS) $(LDFLAGS_LIB) -Wl,-soname,libcuda.so.1 -o $@ $(DRIVER_SRC) -ldl -lpthread
	ln -sf libcuda.so.1 $(OUT)/libcuda.so

$(OUT)/libcudart.so.$(CUDART_MAJOR): $(SRC)runtime.c $(SRC)register.c $(SRC)register.h $(HEADERS) $(OUT)/libcuda.so.1
	$(CC) $(ALL_CFLAGS) $(LDFLAGS_LIB) -Wl,-soname,libcudart.so.$(CUDART_MAJOR) -o $@ $(SRC)runtime.c $(SRC)register.c \
		-L$(OUT) -l:libcuda.so.1 -Wl,-rpath,'$$ORIGIN'
	ln -sf libcudart.so.$(CUDART_MAJOR) $(OUT)/libcudart.so

$(OUT)/libnvidia-ml.so.1: $(SRC)nvml.c $(OUT)/libcuda.so.1
	$(CC) $(ALL_CFLAGS) $(LDFLAGS_LIB) -Wl,-soname,libnvidia-ml.so.1 -o $@ $(SRC)nvml.c -L$(OUT) -l:libcuda.so.1 \
		-Wl,-rpath,'$$ORIGIN'

.PHONY: all
