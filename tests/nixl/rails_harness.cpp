// SPDX-License-Identifier: Apache-2.0
// Constructs NIXL's libfabric rail manager, which creates one rail per device the topology lists, and
// reports how many it created and, for each, its device and fabric (NIXL's provider_name): RAILS N, then
// RAIL I DEVICE FABRIC.
#include "libfabric/libfabric_rail_manager.h"
#include <cstdio>
#include <cstdlib>
extern "C" {
static int profile_nodes() { const char *v = std::getenv("SRDSIM_NUMA_NODES"); return v ? std::atoi(v) : 1; }
int __wrap_numa_max_node(void) { return profile_nodes() - 1; }
int __wrap_numa_num_configured_nodes(void) { return profile_nodes(); }
// Synthetic distances (10 local, 32 remote): the profiles do not record the machine's, so a choice that
// depends on more than local against remote is not exercised here.
int __wrap_numa_distance(int a, int b) { return a == b ? 10 : 32; }
}
int main() {
    nixlLibfabricRailManager m(128 * 1024);
    std::printf("RAILS %zu\n", (size_t)m.getNumRails());
    for (size_t i = 0; i < m.getNumRails(); i++)
        std::printf("RAIL %zu %s %s\n", i, m.getRail(i).device_name.c_str(), m.getRail(i).provider_name.c_str());
    return 0;
}
