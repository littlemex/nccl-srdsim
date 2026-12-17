# Emulation layers

**English** | [日本語](emulation.ja.md)

This repository tests software that drives EFA from GPUs, on machines that have neither. The rule that shapes everything below: **run the real component wherever it can run, and stand in only for the layer that cannot.** A test that replaces more than it has to tests the replacement, not the software.

The stack is cut into six layers. Each stand-in replaces one layer and leaves the layers above it as they are; where two stand-ins have to meet, they meet through a versioned contract rather than through each other's internals. Not every mix of real and stand-in layers can run, and the constraints that decide which can are listed below.

## The layers

| # | Layer | Real | Stand-in | Boundary it crosses | How it is swapped |
|---|---|---|---|---|---|
| L1 | CUDA driver and runtime | `libcuda.so.1`, `libcudart.so` from NVIDIA | `src/gpu`: `libcuda.so.1`, `libcudart.so.13`, `libnvidia-ml.so.1` | the CUDA driver API as `cuda.h` and `cudaTypedefs.h` declare it, entry points looked up through `cuGetProcAddress` | a directory on the ranks' library path |
| L2 | NCCL device side (kernels, GIN device API) | NCCL's kernels on a GPU | `src/gpuexec`: an engine that runs the PTX of NCCL's own kernels ([gpu-execution.md](gpu-execution.md)); its first slice, the fatbinary reader, exists | the `gpuexec/1` contract with the L1 stand-in, and NCCL's fatbinary as `__cudaRegisterFatBinary` receives it | loaded by the L1 stand-in |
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
5. **The L5 stand-in reaches GPU memory only from the L1 stand-in.** With a real GPU, it can carry host memory only: registering device memory of NVIDIA's driver fails with `EFAULT`, as the kernel refuses device memory it has no peer-memory or DMA-BUF path to. libfabric's efa provider registers one CUDA buffer when it starts, and from that refusal concludes that the device does not reach GPU memory: its `efa-direct` fabric then offers no GPU memory (`FI_HMEM`), and its `efa` fabric refuses an endpoint that may not make CUDA calls, which is what aws-ofi-nccl asks for (`FI_OPT_CUDA_API_PERMITTED` set to false). NCCL on a real GPU with the L5 stand-in therefore cannot use the network plugin for GPU buffers, and the EKS jobs that run NCCL fail when NCCL's network is not `Libfabric`, so that such a run cannot pass as a run of the plugin. Two settings come before that limit on a real host, where `/sys` is the machine's own and not the L6 stand-in's: `SRDSIM_DEVICE_PCI` has to list the machine's EFA PCI addresses, or aws-ofi-nccl finds no PCI device for the stand-in's devices (`Unexpected topo group size of 0`); and `SRDSIM_DEVICE_NAMES` has to list the machine's EFA device names, or it finds no `/sys/class/infiniband/NAME/node_guid`. Before the stand-in refused that memory at registration, it accepted the device address, and the failure came later and differed with the plugin's protocol, measured with aws-ofi-nccl 1.23.0 on a real GPU: the RDMA protocol failed to register its flush buffer and NCCL fell back to sockets, while `OFI_NCCL_PROTOCOL=SENDRECV` started, failed to register GPU buffers during the run and ended it with exit status 2. The EFA device's byte counters stayed at zero in every case. With the stand-in refusing that memory, measured on the same host with the same versions (two ranks, 20 all-reduces of 8 MiB, the host's EFA addresses and names): aws-ofi-nccl logs `Could not disable CUDA API usage for HMEM, disabling GDR`, its RDMA protocol fails to initialise its rails and its SENDRECV protocol fails to initialise its endpoint, and with either protocol NCCL uses its socket transport, exits with 0 and returns correct data, while the EFA device's byte counters stay at zero.
6. **The L6 stand-in describes the machine the L1 and L5 stand-ins claim to be.** The GPU addresses, the EFA addresses and the `/sys` tree all come from one profile, so L6 does not combine with a real L1 or L5.

## How a layer stays out of the others' way

- **Opt-in.** The GPU stand-in reports no device unless `SRDSIM_GPU=1`; its contract is used only when the GPU stand-in is already the process's `libcuda.so.1`; the device stand-in's DMA-BUF path is off unless `SRDSIM_DEVICE_DMABUF=1`. The `/sys` view is opt-in by being preloaded at all, and once loaded fails closed: without a tree from `tools/sysfs_tree.py` it exits at load rather than answer from the host.
- **Refuses real hardware.** The GPU stand-in reports no device on a host with an NVIDIA driver (`/dev/nvidiactl` or `/proc/driver/nvidia/version`) unless forced, so it cannot be picked up instead of a real GPU by accident.
- **The stand-ins reach the ranks only.** `ci/gpu_ofi_nccl.sh` gives the stand-in libraries, the preload and the topology to the test processes through `mpirun -x`; `mpirun` itself runs on the host as it is. The CUDA header packages are unpacked with `dpkg-deb -x`, not installed, because installing them adds an `ld.so.conf.d` entry. The installer's aws-ofi-nccl and Open MPI packages are unpacked into `/`, where their paths are built in, which is why the script runs in a container.
- **Versioned contracts between stand-ins.** The device stand-in registers GPU memory through `srdsim_gpu_contract_v1`, looked up with `dlopen(..., RTLD_NOLOAD)`; a different ABI number or size is refused and logged. With no contract, device memory of NVIDIA's driver is refused (constraint 5) and every other address is host memory.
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
| both ranks logged `Using CUDA driver version 13000 with runtime 13000` and `Selected provider is efa, fabric is F (found N nics)` with the profile's N, where F is the fabric the row's rdma-core lets the provider offer (below) | the plugin running on another CUDA, another provider, another fabric, or fewer devices |
| both ranks logged `Results: N/N passed` (tests built on the harness's `TestSuite`) | a test that exited 0 without running its cases |
| GPU memory registered with the device stand-in by address with DMA-BUF off, and by DMA-BUF with it on | the plugin falling back to host buffers, which it does without `FI_HMEM` |
| the device stand-in itself moved payload bytes out of and into GPU memory (`gpu_out`, `gpu_in`), for every test that sends data | a transfer staged through host memory instead of the device path |
| for a test whose buffers are host memory (`eager_multirecv`), the device carried its messages and moved no GPU memory | messages the device did not carry, or a detour through GPU memory nobody asked for |
| no `/sys` path under the shown prefixes missing from the tree | the plugin falling back to a default for a fact the profile should have given it |
| for the GIN tests (`rma`, `rma_duplicate_mr`), the GDRCopy stand-in opened in both ranks; for `rma`, which puts with a signal, bytes written into GPU memory through it | a GIN path that did not reach GDRCopy, or signals that did not go through it |

DMA-BUF off models a platform without DMA-BUF on both stand-ins: the GPU stand-in reports no DMA-BUF support (`SRDSIM_GPU_DMABUF=0`) and the device stand-in refuses `ibv_reg_dmabuf_mr`. With DMA-BUF on, which component asks for it depends on the host's kernel: the plugin passes DMA-BUF file descriptors itself only on Linux 5.12 or later, and otherwise libfabric's efa provider gets one from CUDA for the address it is given. Either way the registration reaches the device stand-in by DMA-BUF, which is what the check counts. The run records the kernel in `results.txt`.

And controls, each of which must fail, with the line that shows why:

| Control | Built or run wrong | Must fail with |
|---|---|---|
| no GPU | `SRDSIM_GPU` unset | `cudaErrorNoDevice` |
| no contract | the device stand-in built without the GPU contract (`SD_MUTATION_NO_GPU_CONTRACT`), so GPU memory is registered by its device address | `Segmentation fault`: device memory is reserved `PROT_NONE` at its device address, so the device cannot reach it except through the contract |
| corrupt GPU writes | the device stand-in built to change the first byte of every placement into GPU memory (`SD_MUTATION_CORRUPT_GPU_WRITES`), on `ring`, which checks what it received in GPU memory | `Data validation failed` |
| no GDRCopy | `rma` with no `libgdrapi.so` on the library path | `Failed to initialize GDRCopy` |
| GDRCopy drops writes | `rma` with the GDRCopy stand-in built to count and skip its writes into GPU memory (`GDR_MUTATION_DROP_WRITES`), so the signal the test waits for never arrives | the run timing out |
| a test left out | each test a row leaves out (below), run once | the reason the row names: `Provider does not support FI_RX_CQ_DATA` |
| known warning twice | the check, on a passing run's records with the known upstream warning added twice | `the known upstream warning 2 times` (or more) |
| known warning changed | the check, on a passing run's records with the known warning's count changed (`there are 2 in-use`) | `1 warnings` |

### The rdma-core the stack is built against

Which efadv calls the efa provider makes, and which features it gives up, are decided by the rdma-core headers it is compiled against, and the device stand-in is compiled against the same headers (it defines what they declare, and answers as a device without a capability for the features its profile lacks, such as completion counters). The CI job runs once per rdma-core (`RDMA_CORE`):

| Row | Headers | Fabric | Tests |
|---|---|---|---|
| `efa-installer` | the rdma-core the EFA installer ships (`EFA_INSTALLER_RDMA_CORE`), which an EFA host has | `efa-direct` | all |
| `distribution` | the build host's (Ubuntu 24.04, rdma-core 50) | `efa` | all but `rma` and `rma_duplicate_mr` |

GIN needs the efa-direct fabric with RDMA, which the provider offers only when built with `EFADV_DEVICE_ATTR_CAPS_UNSOLICITED_WRITE_RECV` (rdma-core 52 and later). A row leaves tests out only by naming that feature (`EXCLUDE_TESTS`, `EXCLUDE_FEATURE`): the job fails if the row's headers define it, checks that the provider was built with it exactly when the headers have it, and runs each test left out as a control that must fail for that reason. A newer rdma-core is a new row.

### The GDRCopy stand-in

The plugin's GIN path writes signals into GPU memory from the host through GDRCopy, which it opens with `dlopen("libgdrapi.so")`. `src/gdr` is a `libgdrapi.so` built against the pinned GDRCopy header (`GDRCOPY_TAG`), defining every call of its `gdrapi.c` (`make -C src/gdr check` compares the two), whose pins and mappings go through the GPU stand-in's contract: a pin is `pin_va`, a mapping the host address it returns, and a copy a `memcpy` bounded by the pin. With no GPU stand-in in the process, `gdr_open` fails as on a host without the driver. The GPU stand-in backs every allocation in whole 64 KiB GPU pages, as GDRCopy's callers assume when they round a pin out to the page that holds a small buffer.

Every run also fails on any warning from either rank: a fact the topology did not give, such as a device's PCI path, is logged as a warning and otherwise passes unnoticed. The one exception is a known upstream warning that a row names (`KNOWN_WARNING_TESTS`, `KNOWN_WARNING`): a warning aws-ofi-nccl prints on a real GPU and EFA too, allowed at most once per run in the tests the row lists. The row also names the aws-ofi-nccl release it was seen with and the evidence; when `EFA_INSTALLER_OFI_NCCL` moves to another release, the job stops until the warning is checked again on a real GPU and EFA with it. Two controls hold the allowance to that one line: the records of a passing run with the warning added twice, and with its text changed, must fail the check.

## What passes, and what does not yet

On the p6-b200.48xlarge profile, with DMA-BUF registration off and on, these of the plugin's functional tests (release v1.23.0, the plugin of EFA installer 1.52.0) pass every check above:

| Test | Checks the data it received in GPU memory | GPU memory moved by the device stand-in, out / in (2 GPU and EFA pairs) |
|---|---|---|
| `nccl_connection` | no (connections only) | none |
| `nccl_message_transfer` | no | 1.13 GB / 1.03 GB |
| `ring` | yes | 0.65 MB / 0.64 MB |
| `reuse_listen_comm` | no | 3.65 GB / 3.36 GB |
| `grouped_recv` | yes | 353 MB / 349 MB |
| `rma` (efa-installer row) | yes, and its signals, written through the GDRCopy stand-in (264 to 368 bytes) | 0.65 MB / 0.65 MB |
| `rma_duplicate_mr` (efa-installer row) | yes | 10 kB / 10 kB |
| `eager_multirecv` (efa-installer row) | yes, 20 of 20 cases; its buffers are host memory | none, as required: the device carried its messages and moved no GPU memory |
| `inflight_close` (efa-installer row) | yes; both scenarios close their communicators with requests in flight (199 closes), the warnings allowed as below | 1.26 GB / 0.17 GB |

`ci/gpu_ofi_nccl.sh` runs 2 of the profile's 8 GPU and EFA pairs by default (`GPU_OFI_PAIRS`). Every open EFA device costs every rank the packet pools of libfabric's efa endpoints: one rank's peak resident memory was 2.8 to 3.8 GB with 2 pairs and 11.2 to 14.8 GB with 8, so two ranks of 8 pairs do not fit a 16 GB runner. With all 8 pairs on a larger host, `nccl_connection` and `nccl_message_transfer` pass every check, and the latter moves 4.4 GB out of and 4.1 GB into GPU memory.

On a real GPU and EFA (p6-b200.48xlarge, the EFA installer 1.52.0 with its aws-ofi-nccl 1.23.0 and libfabric, unmodified, two ranks on one host), all nine of these functional tests pass with DMA-BUF off and on, 18 of 18 runs: the seven above, `inflight_close` and `eager_multirecv`. `rma` prints the known warning above at exit in each of 12 runs there, with exit status 0.

`inflight_close` closes communicators while requests are in flight, which is what it tests, and aws-ofi-nccl warns for each such close and for the requests its freelists still hold. `ci/gpu_ofi_nccl.sh` allows those warnings in that test and no others, requires at least one such close, and allows each freelist no more warnings than there were closes. The number of closes is not fixed: a real host with more EFA devices closes more (800 warnings per run on p6-b200 against about 200 here).

| Test | Stand-ins, efa-installer row | Stand-ins, distribution row | Real GPU and EFA |
|---|---|---|---|
| `nccl_connection`, `nccl_message_transfer`, `ring`, `reuse_listen_comm`, `grouped_recv` | pass | pass | pass |
| `rma` | pass, the known warning at most once | left out (no `EFADV_DEVICE_ATTR_CAPS_UNSOLICITED_WRITE_RECV`) | pass, the known warning once in 12 of 12 runs |
| `rma_duplicate_mr` | pass | left out (same) | pass |
| `eager_multirecv` | pass | T25 times out | pass |
| `inflight_close` | pass, its intended warnings only | hangs | pass, 40 of 40 runs (both fabrics, DMA-BUF off and on) |

Not yet passing, and why:

| Test | What happens | Cause |
|---|---|---|
| `eager_multirecv` (distribution row) | case T25 times out (`isend never accepted eager tag 40`; the peer: `timed out polling grouped recv {30,31}`), 19 of 20 cases pass | not attributed. The same with the shipped plugin and a source build of it, and with the device stand-in delivering in order, so not the stand-in's reordering. On the efa-direct fabric (efa-installer row) all 20 pass. A real EFA host does not select the efa fabric for this test, so no real run of this case exists yet |
| `inflight_close` (distribution row) | the 4-thread scenario stops after 130 to 190 of its 200 closes: rank 0's threads keep calling `isend` inside `efa_rdm_cq_progress`, although the receiver's writes announcing its buffers were placed and acknowledged; rank 1 waits in the test's next `MPI_Allreduce` | not attributed. The same test passes on the efa fabric of a real GPU and EFA, 20 of 20 runs, so this is a stand-in gap on that fabric |

## Next

- **Shipped libfabric on the device stand-in.** Stand in for the kernel's uverbs character device instead of `libibverbs`, so that the rdma-core inside the shipped libfabric talks to it. The ABI is that of the kernel headers in rdma-core (`ib_user_verbs.h`, `ib_user_ioctl_cmds.h`, `efa-abi.h`) at the version linked into that libfabric. The first step is a logging front on `open`, `ioctl` and `mmap`, and a recording of the same calls on a real EFA device to compare against.
- **L2, NCCL's device side without a GPU.** The engine in [gpu-execution.md](gpu-execution.md) runs the PTX of NCCL built from source with the shared runtime, on the L1 stand-in. Its slices: reading the fatbinary (done), the census, parser and launch, intra-node AllReduce, then the network path through the real aws-ofi-nccl.
- **EFA-GDA from the emulated GPU.** GPU-initiated EFA writes work requests into the device's rings directly. The device stand-in exposes rings in the layout of `efa_io_defs.h` (`efadv_query_qp_wqs`, `efadv_query_cq`); written first from CPU threads, then from L2's emulated GPU threads.
- **A matrix of supported combinations**, one row per run above, naming its pins and its layers, with a linter that checks the rows against the constraints and the pins.
