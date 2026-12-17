# Emulation layers

**English** | [日本語](emulation.ja.md)

This repository tests software that drives EFA from GPUs, on machines that have neither. The rule that shapes everything below: **run the real component wherever it can run, and stand in only for the layer that cannot.** A test that replaces more than it has to tests the replacement, not the software.

The stack is cut into six layers. Each stand-in replaces one layer and leaves the layers above it as they are; where two stand-ins have to meet, they meet through a versioned contract rather than through each other's internals. Not every mix of real and stand-in layers can run, and the constraints that decide which can are listed below.

## The layers

| # | Layer | Real | Stand-in | Boundary it crosses | How it is swapped |
|---|---|---|---|---|---|
| L1 | CUDA driver and runtime | `libcuda.so.1`, `libcudart.so` from NVIDIA | `src/gpu`: `libcuda.so.1`, `libcudart.so.13`, `libnvidia-ml.so.1` | the CUDA driver API as `cuda.h` and `cudaTypedefs.h` declare it, entry points looked up through `cuGetProcAddress` | a directory on the ranks' library path |
| L2 | NCCL device side (kernels, GIN device API) | NCCL's kernels on a GPU | planned (see "Next") | NCCL's GIN device API and the RMA plugin interface | planned |
| L3 | aws-ofi-nccl | the plugin the EFA installer ships, unmodified | none; it is the component under test | NCCL's net plugin interface (`ncclNet_v*`) | not swapped |
| L4 | libfabric and its efa provider | libfabric at `LIBFABRIC_COMMIT`, built here with CUDA support | `src/fi`: a provider named `efa` that models SRD in-process | the libfabric API (`fi_*`) | library path |
| L5 | EFA device, including GPU-direct access | an EFA device and its kernel driver | `src/device`: `libibverbs.so.1` and `libefa.so.1` with the device modelled in a shared run directory | the verbs and efadv user API (`ibv_*`, `efadv_*`) | a directory on the ranks' library path |
| L6 | Host topology | the machine's `/sys` and hwloc's view of it | a profile in `profiles/`, written out as an hwloc XML (`tools/hwloc_xml.py`) and a `/sys` tree (`tools/sysfs_tree.py`) that `src/topo` shows to the processes under test | `HWLOC_XMLFILE`, and the C library calls that open the `/sys` paths the components read by name | `LD_PRELOAD` and `HWLOC_XMLFILE` on the ranks |

Two of these boundaries are not ones the real component uses. The device stand-in reaches the GPU stand-in's memory through a private contract (`src/gpu/srdsim_gpu_contract.h`); a real EFA device reaches real GPU memory through the kernel (DMA-BUF or peer memory). The `/sys` view answers at the C library's entry points, not in the kernel's file system.

What runs where today:

| Run | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|
| `ci/gpu_ofi_nccl.sh` (no GPU, no EFA) | stand-in | not on the path | **real** (shipped binary) | **real** (upstream, built from source) | stand-in | stand-in (p6-b200.48xlarge profile, 2 of its 8 GPU and EFA pairs by default) |
| `ci/nixl_two_agent.sh` | not on the path | not on the path | not on the path | **real** | stand-in | stand-in (g7.48xlarge profile) |
| GPU validation (`docs/gpu-validation.md`) | **real** | **real** | not on the path | stand-in or real | stand-in, host memory only | **real** |

L4 in the first row is upstream libfabric at the pinned commit, not the build of the same version that the EFA installer ships with the plugin (constraint 2).

### Which mixes are possible

These are constraints of the components, not choices:

1. **NVIDIA's CUDA runtime needs NVIDIA's driver.** Measured on 13.0.96: NVIDIA's `libcudart` (shared and static) on a driver that logs every call first asks `cuGetExportTable` for two private tables, and when they are not given, every runtime call, including `cudaGetDriverEntryPointByVersion`, returns error 801. The tables are undocumented, so the L1 stand-in provides its own runtime, and the real runtime runs only on a real driver. (That the tables differ between releases is an inference from their being private, not a measurement.)
2. **The shipped libfabric carries its own rdma-core.** Measured: the EFA installer's `libfabric.so.1` lists only `libnl-route-3`, `libnl-3` and `libc` as needed libraries; rdma-core is linked into it statically. A user-space L5 stand-in cannot sit under it, so runs with the L5 stand-in use libfabric built from source at the pinned commit. Putting the shipped libfabric on a stand-in means standing in one level lower, for the kernel's uverbs interface (see "Next").
3. **Stock NCCL links the CUDA runtime statically.** Running NCCL on the L1 stand-in needs NCCL built with the runtime as a shared library (`CUDARTLIB=cudart`).
4. **Real kernels need a real GPU** until L2 exists.
5. **The L5 stand-in reaches GPU memory only from the L1 stand-in.** With a real GPU, it can carry host memory only.
6. **The L6 stand-in describes the machine the L1 and L5 stand-ins claim to be.** The GPU addresses, the EFA addresses and the `/sys` tree all come from one profile, so L6 does not combine with a real L1 or L5.

## How a layer stays out of the others' way

- **Opt-in.** The GPU stand-in reports no device unless `SRDSIM_GPU=1`; its contract is used only when the GPU stand-in is already the process's `libcuda.so.1`; the device stand-in's DMA-BUF path is off unless `SRDSIM_DEVICE_DMABUF=1`. The `/sys` view is opt-in by being preloaded at all, and once loaded fails closed: without a tree from `tools/sysfs_tree.py` it exits at load rather than answer from the host.
- **Refuses real hardware.** The GPU stand-in reports no device on a host with an NVIDIA driver (`/dev/nvidiactl` or `/proc/driver/nvidia/version`) unless forced, so it cannot be picked up instead of a real GPU by accident.
- **The stand-ins reach the ranks only.** `ci/gpu_ofi_nccl.sh` gives the stand-in libraries, the preload and the topology to the test processes through `mpirun -x`; `mpirun` itself runs on the host as it is. The CUDA header packages are unpacked with `dpkg-deb -x`, not installed, because installing them adds an `ld.so.conf.d` entry. The installer's aws-ofi-nccl and Open MPI packages are unpacked into `/`, where their paths are built in, which is why the script runs in a container.
- **Versioned contracts between stand-ins.** The device stand-in registers GPU memory through `srdsim_gpu_contract_v1`, looked up with `dlopen(..., RTLD_NOLOAD)`; a different ABI number or size is refused and logged, and with no contract every address is host memory, as before.
- **Fail closed.** An entry point the GPU stand-in declares but does not implement returns an error and is reported by name and caller, and with `SRDSIM_GPU_STRICT=1` aborts. A `/sys` path under one of the shown prefixes that the tree does not have does not exist, and is recorded; the host's own entry is never read. Opening one for writing fails.
- **Hidden symbols.** Each stand-in builds with hidden visibility and exports what it stands in for. The GPU stand-in also binds its own calls internally and stays loaded (`-Bsymbolic`, `-z nodelete`), so a plugin's symbols cannot rebind it and a plugin's `dlclose` cannot unload it under a live allocation.

What the `/sys` view does not cover: paths outside its five prefixes (`/sys/class/infiniband`, `/sys/bus/pci/devices`, `/sys/class/pci_bus`, `/sys/devices/pci*`, `/sys/devices/virtual/dmi/id`), such as `/sys/devices/system/node` and `/sys/class/net`; `/proc`; `/dev`; links into the prefixes from outside them; and system calls made without the C library. hwloc does not read `/sys` while `HWLOC_XMLFILE` is set.

## Versions

Every upstream input is pinned in `versions.env`, by tag and commit or by package version and SHA-256: CUDA headers per CUDA version (`GPU_CUDA_VERSIONS`, `GPU_CUDA_HEADERS_<version>`), libfabric, the EFA installer and the aws-ofi-nccl version it ships, the aws-ofi-nccl release whose tests are run, NCCL, rdma-core. The base image (`ubuntu:24.04`, which decides glibc, hwloc and the rdma-core headers libfabric is configured against) is named but not yet pinned by digest.

What is generated from pinned sources, and what is written by hand:

- **L1 names and signatures are generated.** `src/gpu/gen_tables.py` reads `cuda.h`, `cudaTypedefs.h` and `driver_types.h` of a CUDA version and writes `src/gpu/gen/cuda-<version>.h`: every driver entry point and version `cuGetProcAddress` can be asked for (860 for 13.0), and every driver and runtime error code. The CI regenerates it from the pinned headers and fails on any difference. Each implemented entry point (77 of the 860) is checked at compile time against the header's own function-pointer type for that version, so an implementation that no longer matches the header does not build.
- **What a consumer uses is recorded from the consumer.** The GPU stand-in counts each call by the library that made it (`SRDSIM_GPU_STATS`); a call to an entry point it does not implement fails the run.
- **The L5 surface and the L6 path list are written by hand**, from reading the pinned libfabric and aws-ofi-nccl sources. `ci/device_symbols.sh` checks that every verbs and efadv symbol the built libfabric imports is defined; the `/sys` view records every path under its prefixes that the tree did not have, and the run fails on any.

Facts about real components that a stand-in depends on are tagged with how they were obtained: `observed` (read off a real device or machine), `documented` (with a link), `assumed` (neither). `src/gpu/profile.h`, `src/device/profile.h` and `profiles/*.toml` carry the tags. PCIe link speed and width in the `/sys` tree are assumed (Gen5 x16 for every device); aws-ofi-nccl reads them to write NCCL's topology.

Adding a version is adding its pins and, where the generated surface differs, regenerating it.

## What could make a run pass when it should not

`ci/gpu_ofi_nccl.sh` does not take a test's exit status alone. For each test, with DMA-BUF registration off and on, it requires:

| Check | What it rules out |
|---|---|
| both ranks initialised the GPU stand-in, and called no entry point it lacks | a run that never reached the GPU stand-in, or one that skipped a call it needed |
| both ranks logged `Using CUDA driver version 13000 with runtime 13000` and `Selected provider is efa, fabric is efa (found N nics)` with the profile's N | the plugin running on another CUDA, another provider, or fewer devices |
| both ranks logged `Results: N/N passed` (tests built on the harness's `TestSuite`) | a test that exited 0 without running its cases |
| GPU memory registered with the device stand-in by address with DMA-BUF off, and by DMA-BUF with it on | the plugin falling back to host buffers, which it does without `FI_HMEM` |
| the device stand-in itself moved payload bytes out of and into GPU memory (`gpu_out`, `gpu_in`), for every test that sends data | a transfer staged through host memory instead of the device path |
| no `/sys` path under the shown prefixes missing from the tree | the plugin falling back to a default for a fact the profile should have given it |

DMA-BUF off models a platform without DMA-BUF on both stand-ins: the GPU stand-in reports no DMA-BUF support (`SRDSIM_GPU_DMABUF=0`) and the device stand-in refuses `ibv_reg_dmabuf_mr`. With DMA-BUF on, which component asks for it depends on the host's kernel: the plugin passes DMA-BUF file descriptors itself only on Linux 5.12 or later, and otherwise libfabric's efa provider gets one from CUDA for the address it is given. Either way the registration reaches the device stand-in by DMA-BUF, which is what the check counts. The run records the kernel in `results.txt`.

And three controls, each of which must fail, with the line that shows why:

| Control | Built or run wrong | Must fail with |
|---|---|---|
| no GPU | `SRDSIM_GPU` unset | `cudaErrorNoDevice` |
| no contract | the device stand-in built without the GPU contract (`SD_MUTATION_NO_GPU_CONTRACT`), so GPU memory is registered by its device address | `Segmentation fault`: device memory is reserved `PROT_NONE` at its device address, so the device cannot reach it except through the contract |
| corrupt GPU writes | the device stand-in built to change the first byte of every placement into GPU memory (`SD_MUTATION_CORRUPT_GPU_WRITES`), on `ring`, which checks what it received in GPU memory | `Data validation failed` |

Every run also fails on any warning from either rank: a fact the topology did not give, such as a device's PCI path, is logged as a warning and otherwise passes unnoticed.

## What passes, and what does not yet

On the p6-b200.48xlarge profile, with DMA-BUF registration off and on, these of the plugin's functional tests (release v1.23.0, the plugin of EFA installer 1.52.0) pass every check above:

| Test | Checks the data it received in GPU memory | GPU memory moved by the device stand-in, out / in (2 GPU and EFA pairs) |
|---|---|---|
| `nccl_connection` | no (connections only) | none |
| `nccl_message_transfer` | no | 1.13 GB / 1.03 GB |
| `ring` | yes | 0.65 MB / 0.64 MB |
| `reuse_listen_comm` | no | 3.65 GB / 3.36 GB |
| `grouped_recv` | yes | 353 MB / 349 MB |

`ci/gpu_ofi_nccl.sh` runs 2 of the profile's 8 GPU and EFA pairs by default (`GPU_OFI_PAIRS`). Every open EFA device costs every rank the packet pools of libfabric's efa endpoints: one rank's peak resident memory was 2.8 to 3.8 GB with 2 pairs and 11.2 to 14.8 GB with 8, so two ranks of 8 pairs do not fit a 16 GB runner. With all 8 pairs on a larger host, `nccl_connection` and `nccl_message_transfer` pass every check, and the latter moves 4.4 GB out of and 4.1 GB into GPU memory.

Not yet passing, and why:

| Test | What happens | Cause |
|---|---|---|
| `rma`, `rma_duplicate_mr` | the plugin's GIN initialisation fails: `Failed to initialize GDRCopy: Could not load libgdrapi.so` | the RMA path writes GPU memory from the host through GDRCopy, which has no stand-in yet (see "Next") |
| `inflight_close` | the efa provider aborts with `EFA internal error: (9) Bad queue pair (QP) number` after the test closes communicators with requests in flight | under investigation: the device stand-in reports a send to a destroyed QP as the device does, and the provider has no operation to attribute it to |
| `eager_multirecv` | case T25 times out (`isend never accepted eager tag 40`) | under investigation |

## Next

- **Shipped libfabric on the device stand-in.** Stand in for the kernel's uverbs character device instead of `libibverbs`, so that the rdma-core inside the shipped libfabric talks to it. The ABI is that of the kernel headers in rdma-core (`ib_user_verbs.h`, `ib_user_ioctl_cmds.h`, `efa-abi.h`) at the version linked into that libfabric. The first step is a logging front on `open`, `ioctl` and `mmap`, and a recording of the same calls on a real EFA device to compare against.
- **L2, NCCL's device side without a GPU.** Build NCCL with the shared runtime on the L1 stand-in and run its host side first; then NCCL's device code compiled for the host, with GIN's device API on shared memory, through the RMA plugin.
- **EFA-GDA from the emulated GPU.** GPU-initiated EFA writes work requests into the device's rings directly. The device stand-in exposes rings in the layout of `efa_io_defs.h` (`efadv_query_qp_wqs`, `efadv_query_cq`); written first from CPU threads, then from L2's emulated GPU threads.
- **A GDRCopy stand-in**: `libgdrapi.so` whose pinning and mapping of GPU memory go through the GPU stand-in's contract, so the plugin's RMA (GIN) path runs.
- **A matrix of supported combinations**, one row per run above, naming its pins and its layers, with a linter that checks the rows against the constraints and the pins.
