# SPDX-License-Identifier: Apache-2.0
# Builds the GDRCopy stand-in in OUT: libgdrapi.so.<major>, with the unversioned name libgdrapi.so that
# dlopen callers (aws-ofi-nccl) look for.
#
#   make -C src/gdr OUT=/path/to/dir GDRCOPY_SRC=/path/to/gdrcopy [MUTATION=-DGDR_MUTATION_...]
#
# GDRCOPY_SRC is GDRCopy at GDRCOPY_COMMIT (versions.env); its include/gdrapi.h declares every function
# defined here.
CC ?= cc
CFLAGS ?= -O2 -g
OUT ?= lib
GDRCOPY_SRC ?= /usr/src/gdrcopy
SRC := $(dir $(lastword $(MAKEFILE_LIST)))
GDR_MAJOR := $(shell awk '/\#define GDR_API_MAJOR_VERSION/ { print $$3 }' $(GDRCOPY_SRC)/include/gdrapi.h)

ALL_CFLAGS := $(CFLAGS) $(MUTATION) -std=gnu11 -fPIC -Wall -Wextra -Werror -Wno-unused-parameter -fvisibility=hidden \
	-I$(GDRCOPY_SRC)/include
LDFLAGS_LIB := -shared -Wl,-Bsymbolic -Wl,--no-undefined

all: $(OUT)/libgdrapi.so.$(GDR_MAJOR)

$(OUT):
	mkdir -p $@

$(OUT)/libgdrapi.so.$(GDR_MAJOR): $(SRC)gdr.c $(SRC)../gpu/srdsim_gpu_contract.h $(GDRCOPY_SRC)/include/gdrapi.h | $(OUT)
	$(CC) $(ALL_CFLAGS) $(LDFLAGS_LIB) -Wl,-soname,libgdrapi.so.$(GDR_MAJOR) -o $@ $(SRC)gdr.c -ldl -lpthread
	ln -sf libgdrapi.so.$(GDR_MAJOR) $(OUT)/libgdrapi.so

# Every function the pinned GDRCopy library defines is defined here too.
check: $(OUT)/libgdrapi.so.$(GDR_MAJOR)
	@want=$$(grep -oE '^(int|gdr_t|void) gdr_[a-z_0-9]+\(' $(GDRCOPY_SRC)/src/gdrapi.c | sed -E 's/^[a-z_]+ //; s/\($$//' | sort -u); \
	have=$$(nm -D --defined-only $< | awk '{print $$3}' | sort -u); \
	missing=$$(comm -23 <(echo "$$want") <(echo "$$have")); \
	[ -z "$$missing" ] || { echo "the GDRCopy stand-in lacks: $$missing" >&2; exit 1; }; \
	echo "libgdrapi stand-in defines all $$(echo "$$want" | wc -l) functions of GDRCopy $(GDRCOPY_SRC)"

.PHONY: all check
SHELL := /bin/bash
