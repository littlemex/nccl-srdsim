# SPDX-License-Identifier: Apache-2.0
# Builds the host topology stand-in as libsrdsim-sysfs.so in OUT.
#
#   make -C src/topo OUT=/path/to/dir
CC ?= cc
CFLAGS ?= -O2 -g
OUT ?= lib
SRC := $(dir $(lastword $(MAKEFILE_LIST)))

ALL_CFLAGS := $(CFLAGS) -U_FORTIFY_SOURCE -std=gnu11 -fPIC -Wall -Wextra -Werror -fvisibility=hidden

all: $(OUT)/libsrdsim-sysfs.so

$(OUT):
	mkdir -p $@

$(OUT)/libsrdsim-sysfs.so: $(SRC)sysfs_view.c | $(OUT)
	$(CC) $(ALL_CFLAGS) -shared -Wl,--no-undefined -o $@ $< -ldl

.PHONY: all
