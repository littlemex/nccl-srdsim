// SPDX-License-Identifier: Apache-2.0
// Makes a normally-linked binary's libnuma calls answer from the profile (SRDSIM_NUMA_NODES), instead
// of from the real machine this runs on, by exporting the same symbol names libnuma.so.1 exports and
// loading this ahead of it via LD_PRELOAD.
//
// WHY A PRELOAD SHIM RATHER THAN -Wl,--wrap
// numa_profile.cpp already does this for ci/nixl_topology.sh's harnesses, which are compiled from NIXL's
// sources directly and so can be *linked* with --wrap=numa_max_node and friends. ci/nixl_two_agent.sh
// instead runs NIXL built the ordinary way (meson/ninja, against the full NIXL sources, producing a
// shared plugin), so there is no link step of ours to add a --wrap flag to: the binary under test is
// nixl_two_agent.sh's own harness, dynamically linked against NIXL's .so, which is itself dynamically
// linked against the system's real libnuma.so.1. Interposition at load time, not link time, is the only
// point left to answer these calls from the profile instead of the host.
//
// This matters because the mismatch is otherwise silent in exactly the way that breaks createBackend:
// a GitHub Actions runner reports 1 NUMA node; profiles/g7.48xlarge.toml says 2. NIXL's own topology
// code (libfabric_topology.cpp) asks libnuma which node each EFA device's PCI address sits under, and
// that disagreement makes it compute a NUMA affinity that does not match the EFA device stand-in's
// (SRDSIM_DEVICE_PCI/_NAMES) idea of the same layout -- fi_getinfo then returns FI_ENODATA ("No data
// available") for the hint NIXL built from the wrong node, which nixl_agent.cpp reports as "Failed to
// discover system topology", indistinguishable at that point from the device stand-in being genuinely
// absent. Confirmed on real CI (run 49731995592): ci/nixl_topology.sh's standalone harness -- which does
// link with --wrap -- passes every PASS it checks on this same profile and runner, while
// ci/nixl_two_agent.sh's full-NIXL build fails createBackend outright for pass, escape and corrupt. The
// only numa-affecting difference between the two is this interposition.
//
// Build:
//   cc -O1 -fPIC -shared -o numa_preload.so numa_preload.c
// Use:
//   SRDSIM_NUMA_NODES=2 LD_PRELOAD=/path/to/numa_preload.so <program>
#include <stdlib.h>

static int profile_nodes(void) {
    const char *v = getenv("SRDSIM_NUMA_NODES");
    return v ? atoi(v) : 1;
}

int numa_max_node(void) {
    return profile_nodes() - 1;
}

int numa_num_configured_nodes(void) {
    return profile_nodes();
}

// Synthetic distances (10 local, 32 remote), matching numa_profile.cpp: the profiles do not record the
// machine's, so a choice that depends on more than local against remote is not exercised here either.
int numa_distance(int a, int b) {
    return a == b ? 10 : 32;
}
