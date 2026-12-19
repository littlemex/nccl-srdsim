# SPDX-License-Identifier: Apache-2.0
# Builds the GPU execution engine's tools in OUT. Needs liblz4 and libzstd (Ubuntu: liblz4-dev libzstd-dev).
#
#   make -C src/gpuexec OUT=/path/to/dir
CC ?= cc
CFLAGS ?= -O2 -g
OUT ?= bin
SRC := $(dir $(lastword $(MAKEFILE_LIST)))
ALL_CFLAGS := $(CFLAGS) -std=gnu11 -Wall -Wextra -Werror

all: $(OUT)/gx-fatbin $(OUT)/gx-index $(OUT)/gx-check

$(OUT):
	mkdir -p $@

$(OUT)/gx-fatbin: $(SRC)gx_fatbin.c $(SRC)fatbin.c $(SRC)fatbin.h | $(OUT)
	$(CC) $(ALL_CFLAGS) -o $@ $(SRC)gx_fatbin.c $(SRC)fatbin.c -llz4 -lzstd

INDEX_SRC := $(addprefix $(SRC),ptxindex.c ptxclosure.c ptxstmt.c)
INDEX_HDR := $(addprefix $(SRC),ptxindex.h ptxlex.h ptxstmt.h)

$(OUT)/gx-index: $(SRC)gx_index.c $(SRC)fatbin.c $(SRC)fatbin.h $(SRC)relfatbin.c $(SRC)relfatbin.h $(INDEX_SRC) $(INDEX_HDR) | $(OUT)
	$(CC) $(ALL_CFLAGS) -o $@ $(SRC)gx_index.c $(SRC)fatbin.c $(SRC)relfatbin.c $(INDEX_SRC) -llz4 -lzstd

# The form table as C, generated from forms.tsv (tools/gx_forms.py c), and the decoder that reads it.
$(OUT)/forms.inc: $(SRC)forms.tsv $(SRC)../../tools/gx_forms.py | $(OUT)
	python3 $(SRC)../../tools/gx_forms.py c $(SRC)forms.tsv > $@.tmp && mv $@.tmp $@

DECODE_SRC := $(INDEX_SRC) $(SRC)ptxdecode.c
DECODE_HDR := $(INDEX_HDR) $(SRC)ptxdecode.h $(OUT)/forms.inc

$(OUT)/gx-check: $(SRC)gx_check.c $(SRC)fatbin.c $(SRC)fatbin.h $(SRC)relfatbin.c $(SRC)relfatbin.h $(DECODE_SRC) $(DECODE_HDR) | $(OUT)
	$(CC) $(ALL_CFLAGS) -I$(OUT) -o $@ $(SRC)gx_check.c $(SRC)fatbin.c $(SRC)relfatbin.c $(DECODE_SRC) -llz4 -lzstd

# The decoder's own tests, on PTX written by hand.
$(OUT)/test-ptxdecode: $(SRC)../../tests/gpuexec/test_ptxdecode.c $(DECODE_SRC) $(DECODE_HDR) | $(OUT)
	$(CC) $(ALL_CFLAGS) -I$(SRC) -I$(OUT) -o $@ $(SRC)../../tests/gpuexec/test_ptxdecode.c $(DECODE_SRC)

# The index's own tests, on PTX written by hand (no CUDA toolkit needed).
$(OUT)/test-ptxindex: $(SRC)../../tests/gpuexec/test_ptxindex.c $(INDEX_SRC) $(INDEX_HDR) | $(OUT)
	$(CC) $(ALL_CFLAGS) -I$(SRC) -o $@ $(SRC)../../tests/gpuexec/test_ptxindex.c $(INDEX_SRC)

.PHONY: all
