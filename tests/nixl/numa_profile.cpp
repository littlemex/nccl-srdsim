// SPDX-License-Identifier: Apache-2.0
// libnuma answers for the machine this runs on; the harnesses answer for the profile's machine, so NUMA
// questions are answered from the profile too (SRDSIM_NUMA_NODES, from tools/hwloc_xml.py --numa-nodes), as
// NIXL's own topology test does. Linked with -Wl,--wrap= for each call below.
#include <cstdlib>
extern "C" {
static int profile_nodes() {
    const char *v = std::getenv("SRDSIM_NUMA_NODES");
    return v ? std::atoi(v) : 1;
}
int __wrap_numa_max_node(void) { return profile_nodes() - 1; }
int __wrap_numa_num_configured_nodes(void) { return profile_nodes(); }
// Synthetic distances (10 local, 32 remote): the profiles do not record the machine's, so a choice that
// depends on more than local against remote is not exercised here.
int __wrap_numa_distance(int a, int b) { return a == b ? 10 : 32; }
}
