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

