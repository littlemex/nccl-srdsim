// SPDX-License-Identifier: Apache-2.0
// Constructs NIXL's libfabric rail manager, which creates one rail per device the topology lists, and
// reports how many it created and, for each, its device and fabric (NIXL's provider_name): RAILS N, then
// RAIL I DEVICE FABRIC.
#include "libfabric/libfabric_rail_manager.h"
#include <cstdio>
int main() {
    nixlLibfabricRailManager m(128 * 1024);
    std::printf("RAILS %zu\n", (size_t)m.getNumRails());
    for (size_t i = 0; i < m.getNumRails(); i++)
        std::printf("RAIL %zu %s %s\n", i, m.getRail(i).device_name.c_str(), m.getRail(i).provider_name.c_str());
    return 0;
}
