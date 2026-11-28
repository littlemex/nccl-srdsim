// SPDX-License-Identifier: Apache-2.0
// Stand-in for NIXL's absl-based logging: every level goes to stderr, so the topology code builds alone.
#pragma once
#include <cstdio>
#include <sstream>
#include <string>
struct NixlShimLine {
    const char *lvl;
    std::ostringstream s;
    explicit NixlShimLine(const char *l) : lvl(l) {}
    ~NixlShimLine() { std::fprintf(stderr, "%s %s\n", lvl, s.str().c_str()); }
    template <class T> NixlShimLine &operator<<(const T &v) { s << v; return *this; }
};
#define NIXL_FATAL NixlShimLine("FATAL")
#define NIXL_ERROR NixlShimLine("ERROR")
#define NIXL_WARN NixlShimLine("WARN")
#define NIXL_INFO NixlShimLine("INFO")
#define NIXL_DEBUG NixlShimLine("DEBUG")
#define NIXL_TRACE NixlShimLine("TRACE")
#define NIXL_PERROR NIXL_ERROR
#define NIXL_PWARN NIXL_WARN
#define NIXL_ERROR_FUNC NIXL_ERROR << __FUNCTION__ << ": "
#define NIXL_ASSERT(c) do { if (!(c)) NIXL_FATAL << "assert " #c; } while (0)
#define NIXL_ASSERT_ALWAYS(c) NIXL_ASSERT(c)
