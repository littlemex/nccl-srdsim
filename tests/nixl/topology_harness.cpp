// SPDX-License-Identifier: Apache-2.0
// Prints, for each PCI address given, the EFA devices NIXL's libfabric topology assigns to it.
#include "libfabric/libfabric_topology.h"
#include <cstdio>
int main(int argc, char **argv) {
    nixlLibfabricTopology t;
    for (int i = 1; i < argc; i++) {
        std::printf("MAP %s ->", argv[i]);
        for (const auto &d : t.getEfaDevicesForPci(argv[i])) std::printf(" %s", d.c_str());
        std::printf("\n");
    }
    return 0;
}

// libnuma answers for the machine this runs on; the topology answers for the profile's machine, so NUMA
// questions are answered from the profile too (SRDSIM_NUMA_NODES), as NIXL's own topology test does.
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
