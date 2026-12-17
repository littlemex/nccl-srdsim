# syntax=docker/dockerfile:1
# SPDX-License-Identifier: Apache-2.0
#
# The image the hardware validation on EKS runs in (docs/eks-validation.md). Built from the repository root:
#
#   docker buildx build -f tests/eks/Dockerfile .          (or BuildKit in the cluster: tests/eks/build-image.yaml)
#
# Every version comes from versions.env, as in CI and tests/gpu/recipe.sh. The image holds two libfabric stacks on
# purpose:
#
#   /opt/amazon        what the AWS EFA installer puts on an EFA host: rdma-core, AWS's libfabric and aws-ofi-nccl.
#                      The tests that ask what a stock host does (which GIN backend NCCL picks) use only this.
#   /opt/srdsim-libfabric
#                      the pinned upstream libfabric, built --enable-efa=yes so that the real efa provider is in it,
#                      with this repository's provider beside it (lib/srdsim/libsrdsim-fi.so). The tests that compare
#                      the device with the provider put this first on LD_LIBRARY_PATH, so the installer's aws-ofi-nccl
#                      (which has no RPATH) runs on one libfabric in both cases and only FI_PROVIDER_PATH differs.
#
# CUDA_ARCH is what the GPU programs are compiled for; the default is the B200's. tests/gpu/recipe.sh still compiles
# its own copies for the GPU it finds (-arch=native).
FROM ubuntu:24.04
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG CUDA_ARCH=sm_100
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -q \
 && apt-get install -y -q --no-install-recommends ca-certificates curl wget git build-essential cmake autoconf \
      automake libtool pkg-config python3 python3-venv libnuma-dev libhwloc-dev hwloc pciutils procps kmod \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/nccl-srdsim
COPY versions.env ./

# The CUDA toolkit, from NVIDIA's repository through the keyring CI checks.
RUN . ./versions.env \
 && wget -q "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/$CUDA_KEYRING_DEB" \
 && echo "$CUDA_KEYRING_SHA256  $CUDA_KEYRING_DEB" | sha256sum -c \
 && dpkg -i "$CUDA_KEYRING_DEB" && rm "$CUDA_KEYRING_DEB" \
 && apt-get update -q \
 && apt-get install -y -q --no-install-recommends "cuda-nvcc-$CUDA_DEFAULT" "cuda-cudart-dev-$CUDA_DEFAULT" \
      "cuda-driver-dev-$CUDA_DEFAULT" "cuda-nvrtc-dev-$CUDA_DEFAULT" "cuda-cccl-$CUDA_DEFAULT" "cuda-nvml-dev-$CUDA_DEFAULT" \
      "cuda-cuobjdump-$CUDA_DEFAULT" \
 && ln -sfn "/usr/local/cuda-${CUDA_DEFAULT/-/.}" /usr/local/cuda \
 && rm -rf /var/lib/apt/lists/*
ENV PATH=/usr/local/cuda/bin:$PATH

# The EFA installer's user space (the host provides the kernel module), and a check that it ships the aws-ofi-nccl
# versions.env says it does.
RUN . ./versions.env \
 && cd /tmp \
 && curl -fsSLO "https://efa-installer.amazonaws.com/aws-efa-installer-$EFA_INSTALLER_VERSION.tar.gz" \
 && echo "$EFA_INSTALLER_SHA256  aws-efa-installer-$EFA_INSTALLER_VERSION.tar.gz" | sha256sum -c \
 && tar xzf "aws-efa-installer-$EFA_INSTALLER_VERSION.tar.gz" \
 && apt-get update -q \
 && cd aws-efa-installer && ./efa_installer.sh -y --skip-kmod --skip-limit-conf --no-verify --mpi=none \
 && cd / && rm -rf /tmp/aws-efa-installer* /var/lib/apt/lists/* \
 && got=$(dpkg-query -W -f '${Version}' libnccl-ofi) \
 && { [ "${got%%-*}" = "$EFA_INSTALLER_OFI_NCCL" ] \
      || { echo "the installer put aws-ofi-nccl $got, versions.env says $EFA_INSTALLER_OFI_NCCL" >&2; exit 1; }; } \
 && test -f /opt/amazon/ofi-nccl/lib/libnccl-net-ofi.so

# GDRCopy's library, which the plugin's GDRCopy build and libfabric load.
RUN . ./versions.env \
 && git clone --quiet --depth 1 --branch "$GDRCOPY_TAG" https://github.com/NVIDIA/gdrcopy.git /tmp/gdrcopy \
 && test "$(git -C /tmp/gdrcopy rev-parse HEAD)" = "$GDRCOPY_COMMIT" \
 && make -s -C /tmp/gdrcopy prefix=/usr/local lib lib_install \
 && rm -rf /tmp/gdrcopy && ldconfig

# NCCL: the pinned wheel (the library the tests load, as tests/gpu/recipe.sh installs it) and the pinned source
# (the plugin headers, which the wheel does not ship).
RUN . ./versions.env \
 && python3 -m venv /opt/venv && /opt/venv/bin/pip install -q "nvidia-nccl-cu13==$NCCL_WHEEL" \
 && git clone --quiet --depth 1 --branch "$NCCL_DEFAULT" https://github.com/NVIDIA/nccl.git /opt/nccl-src \
 && test "$(git -C /opt/nccl-src rev-parse HEAD)" = "$NCCL_DEFAULT_COMMIT" \
 && rm -rf /opt/nccl-src/.git

COPY . .

# The pinned libfabric with the real efa provider and this repository's provider.
RUN . ./versions.env \
 && git clone --quiet --depth 1 --branch "$LIBFABRIC_TAG" https://github.com/ofiwg/libfabric.git /tmp/libfabric-src \
 && test "$(git -C /tmp/libfabric-src rev-parse HEAD)" = "$LIBFABRIC_COMMIT" \
 && ./scripts/build_fi_provider.sh /tmp/libfabric-src /opt/srdsim-libfabric \
      --enable-efa=yes --with-cuda=/usr/local/cuda --enable-cuda-dlopen --with-gdrcopy=/usr/local --enable-gdrcopy-dlopen \
      --disable-psm3 --disable-opx --disable-usnic --disable-verbs --disable-lpp \
 && rm -rf /tmp/libfabric-src

# The plugin, the GPU programs for CUDA_ARCH, and the test that needs the device beside the provider. A failure here is
# the compile check for CUDA_ARCH that CI does not make.
RUN NCCL_ROOT=$(/opt/venv/bin/python -c 'import nvidia.nccl as m; print(list(m.__path__)[0])') \
 && NCCL_SRC=/opt/nccl-src ./scripts/prepare_nccl_headers.sh /opt/srdsim-inc \
 && export PKG_CONFIG_PATH=/opt/srdsim-libfabric/lib/pkgconfig \
 && cmake -S . -B /opt/srdsim-build -DSRDSIM_BUILD_TESTS=OFF -DSRDSIM_BUILD_PLUGIN=ON \
      -DNCCL_PLUGIN_INCLUDE_DIRS=/opt/srdsim-inc/nccl -DSRDSIM_WITH_GDRCOPY=ON \
      -DSRDSIM_BUILD_FI_TEST=ON -DSRDSIM_BUILD_FI_EFA_TEST=ON \
      -DSRDSIM_FI_PROVIDER=/opt/srdsim-libfabric/lib/srdsim/libsrdsim-fi.so \
 && cmake --build /opt/srdsim-build -j"$(nproc)" \
 && for t in gin_signal_order gin_get all_reduce sendrecv all_to_all; do \
      nvcc -std=c++17 -arch="$CUDA_ARCH" -Werror all-warnings -I "$NCCL_ROOT/include" "tests/gpu/$t.cu" \
        -o "/opt/srdsim-build/$t" -L "$NCCL_ROOT/lib" -l:libnccl.so.2 -Xlinker -rpath -Xlinker "$NCCL_ROOT/lib" \
      || exit 1; \
    done \
 && cuobjdump --list-elf /opt/srdsim-build/gin_signal_order | grep -q "$CUDA_ARCH" \
 && ls -l /opt/srdsim-build/libnccl-rma-srdsim.so /opt/srdsim-build/test_fi_beside_efa

# NIXL (docs/eks-validation.md's NIXL section) and its benchmark tool nixlbench, built with only the LIBFABRIC
# plugin against this repository's pinned upstream libfabric (the same /opt/srdsim-libfabric the RMA plugin above
# is built and tested against), so the real efa provider and GDRCopy support this image already carries is what
# NIXL's transfer runs on too. No other NIXL backend (UCX, storage) or coordination runtime (etcd) is built: only
# EFA/LIBFABRIC transfer is being measured, and nixlbench's ASIO runtime (plain TCP, no external service) is
# enough to coordinate the two hosts. aa6d5f29f... is the same "NIXL main" commit ci/nixl_topology.sh already
# pins in versions.env's NIXL_COMMITS (the one after ai-dynamo/nixl#2651's NIC-matching change), reused here so
# only one commit needs auditing for both the topology check and the real transfer benchmark. NIXL's own
# src/bindings/meson.build builds its Python bindings unconditionally (no option disables them), so pybind11-dev
# and python3-dev are needed even though this image never imports the result; nixlbench is a standalone C++
# binary and does not use them. nixlbench's own meson_options.txt has no libfabric_path option (unlike NIXL
# core's): it links only against NIXL's C++ API (-Dnixl_path=/opt/nixl) and loads the LIBFABRIC backend NIXL
# core already built, as a plugin, at runtime (--backend LIBFABRIC), so it needs no libfabric of its own.
RUN apt-get update -q \
 && apt-get install -y -q --no-install-recommends meson ninja-build libgflags-dev python3-dev pybind11-dev \
 && rm -rf /var/lib/apt/lists/* \
 && git init -q /tmp/nixl-src \
 && git -C /tmp/nixl-src fetch -q --depth 1 https://github.com/ai-dynamo/nixl.git aa6d5f29f2bda86b7971821d364bfaa26c478f29 \
 && git -C /tmp/nixl-src checkout -q FETCH_HEAD \
 && test "$(git -C /tmp/nixl-src rev-parse HEAD)" = "aa6d5f29f2bda86b7971821d364bfaa26c478f29" \
 && cd /tmp/nixl-src \
 && meson setup build --prefix=/opt/nixl --libdir=lib -Denable_plugins=LIBFABRIC \
      -Dlibfabric_path=/opt/srdsim-libfabric -Dbuild_tests=false -Dbuild_examples=false -Dbuild_docs=false \
      -Dnixl_cuda_arch_list="${CUDA_ARCH#sm_}" \
 && ninja -C build -j"$(nproc)" && ninja -C build install \
 && cd benchmark/nixlbench \
 && meson setup build --prefix=/opt/nixl --libdir=lib --buildtype=release -Dnixl_path=/opt/nixl \
 && ninja -C build -j"$(nproc)" && ninja -C build install \
 && cd / && rm -rf /tmp/nixl-src \
 && ls -l /opt/nixl/bin/nixlbench /opt/nixl/lib/plugins/libplugin_LIBFABRIC.so

ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# No image-wide LD_LIBRARY_PATH/NIXL_PLUGIN_DIR for NIXL: this image is also what tests 1/2/6/8/9/10 run in, and
# they rely on the installer's own default search path (so aws-ofi-nccl dlopens /opt/amazon's libfabric, per the
# comment at the top of this file) to stay comparable to each other and to the baselines already recorded under
# docs/eks-validation.md. Only test 7 (tests/eks/jobs/7-nixl-2node.yaml) touches NIXL, and it already sets both
# vars inline on nixlbench's own command line.
