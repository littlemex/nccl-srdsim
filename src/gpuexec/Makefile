# SPDX-License-Identifier: Apache-2.0
# Builds the GPU execution engine's tools in OUT. Needs liblz4 and libzstd (Ubuntu: liblz4-dev libzstd-dev).
#
#   make -C src/gpuexec OUT=/path/to/dir
CC ?= cc
CFLAGS ?= -O2 -g
OUT ?= bin
SRC := $(dir $(lastword $(MAKEFILE_LIST)))
ALL_CFLAGS := $(CFLAGS) -std=gnu11 -Wall -Wextra -Werror

all: $(OUT)/gx-fatbin $(OUT)/gx-index

$(OUT):
	mkdir -p $@

$(OUT)/gx-fatbin: $(SRC)gx_fatbin.c $(SRC)fatbin.c $(SRC)fatbin.h | $(OUT)
	$(CC) $(ALL_CFLAGS) -o $@ $(SRC)gx_fatbin.c $(SRC)fatbin.c -llz4 -lzstd

INDEX_SRC := $(addprefix $(SRC),ptxindex.c ptxclosure.c ptxstmt.c)
INDEX_HDR := $(addprefix $(SRC),ptxindex.h ptxlex.h ptxstmt.h)

$(OUT)/gx-index: $(SRC)gx_index.c $(SRC)fatbin.c $(SRC)fatbin.h $(SRC)relfatbin.c $(SRC)relfatbin.h $(INDEX_SRC) $(INDEX_HDR) | $(OUT)
	$(CC) $(ALL_CFLAGS) -o $@ $(SRC)gx_index.c $(SRC)fatbin.c $(SRC)relfatbin.c $(INDEX_SRC) -llz4 -lzstd

# The index's own tests, on PTX written by hand (no CUDA toolkit needed).
$(OUT)/test-ptxindex: $(SRC)../../tests/gpuexec/test_ptxindex.c $(INDEX_SRC) $(INDEX_HDR) | $(OUT)
	$(CC) $(ALL_CFLAGS) -I$(SRC) -o $@ $(SRC)../../tests/gpuexec/test_ptxindex.c $(INDEX_SRC)

.PHONY: all
