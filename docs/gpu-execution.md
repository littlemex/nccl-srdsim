# GPU execution engine (L2)

**English** | [日本語](gpu-execution.ja.md)

L2 is NCCL's device side: the kernels NCCL launches and the GIN device API they call. On a machine with no GPU, nothing runs those kernels today, so the runs in [emulation.md](emulation.md) that use NCCL stop at its host side. This page describes the engine that will run them, and what of it exists.

## What it runs

The engine runs the PTX that the pinned `nvcc` emits from the pinned NCCL source, built with the shared CUDA runtime (`CUDARTLIB=cudart`) so that the L1 stand-in is the runtime NCCL calls. The kernels stay NCCL's own: the engine reads them from the fatbinary that the build embeds in `libnccl.so` and that NCCL registers through `__cudaRegisterFatBinary`. It translates nothing at the source level and replaces no kernel with one of its own.

PTX is the input because it is the one form NVIDIA documents ([PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)) and the one form every NCCL version can be built to carry. SASS, the machine code for a given GPU, is undocumented and changes with each architecture. The PTX of a released NCCL wheel is read in a separate lane, as a check that the source build and the release have not drifted apart.

| Considered | Why not |
|---|---|
| Compile NCCL's device code for the host | NCCL's device code is CUDA C++ with inline PTX, warp intrinsics and memory-model annotations; a host compiler takes none of them, so the code that runs would be a port, not NCCL |
| Write our own CPU versions of the kernels | Tests the copies, not NCCL; every NCCL version needs new copies |
| Stand in for cudart's private export tables, so that the released wheel (cudart linked in) runs unmodified | The tables are undocumented and change between CUDA versions |
| Translate PTX to LLVM IR and compile it | Faster, and kept as a later backend behind the same contract; an interpreter comes first because each PTX form it accepts can be checked on its own |

## Design

- **A separate library behind a versioned contract.** The engine is `libgpuexec.so`, loaded by the L1 stand-in through a contract named `gpuexec/1`. Neither side reaches into the other's internals, so either can change while the contract holds, and the L1 stand-in keeps working without the engine for everything that launches no kernel.
- **Warps in lockstep.** A warp's 32 threads run one instruction at a time together. When they diverge, the threads at the lowest program counter run first, which is the order that `bar.sync`, `shfl.sync` and `vote.sync` need from threads that meet again.
- **Every form checked before anything runs.** At module load, each instruction form in the PTX is checked against a census of the forms the engine implements. A form it does not know fails the load (`GX_E_UNKNOWN_FORM`) instead of failing later inside a kernel.
- **Memory as the host's memory.** Loads and stores are relaxed and keep their exact width; 16-byte accesses use SSE. `fence.acq_rel.sys` is a full fence. A store to a mapped device register (`st.mmio`) calls the device stand-in synchronously, which is the hook for GPU-initiated EFA (EFA-GDA) from emulated GPU threads.
- **Streams as worker threads.** Each stream is a host thread that runs its kernels in order, asynchronously to the caller, as on a GPU. A kernel that spins without progress for longer than a bound fails with `GX_E_SPIN_STALL` instead of hanging the run.
- **Versions as data.** `lanes.toml` lists the NCCL and CUDA versions the engine is built and checked against. For each lane, the tables of imports, instruction forms, kernel entries and the digest of the PTX (`imports.tsv`, `census.tsv`, `entries.tsv`, `ptx.lock`) are generated, not written, so a new NCCL version shows up as a difference in those tables.

## Slices

| Slice | What it adds | State |
|---|---|---|
| S1a | Reading the fatbinary: `src/gpuexec/fatbin.{h,c}` and the `gx-fatbin` tool, which list a binary's entries and extract its PTX, uncompressed (LZ4 and zstd) | this page's first slice; checked in CI against `cuobjdump` |
| S1b | The census of NCCL's PTX, the parser and decoder, registration and launch through L1, and conformance kernels for each control (`GX_E_UNKNOWN_FORM`, `GX_E_NO_PTX`, `GX_E_FAULT`, `GX_E_SPIN_STALL`) | next |
| S2 | NCCL's intra-node AllReduce on the engine | after S1b |
| S3 | NCCL's network path through the real aws-ofi-nccl plugin, with the kernels on the engine | after S2 |

## Measured on the pinned versions

NCCL 2.32.6, built from source with `CUDARTLIB=cudart` and `compute_90` PTX, keeps 56 PTX entries in its fatbinary (21 MB of PTX, 166 kernel entries) and imports 75 symbols from the shared runtime. Its PTX uses 278 distinct instruction forms, with no indirect calls. NCCL's build compresses every entry (`-Xfatbin -compress-all`); the released wheel's 56 PTX entries target `compute_120`. In both, the PTX that `gx-fatbin` extracts is byte-identical to what `cuobjdump -xptx all` extracts.

## Checking the fatbinary reader

```bash
tests/gpuexec/fatbin_check.sh /tmp/gx-check
```

It needs `nvcc`, `cuobjdump`, `objcopy` and the development headers of liblz4 and libzstd. It builds a kernel with each fatbinary compression and two architectures, and requires the extracted PTX to be identical to `cuobjdump`'s. It then requires each control to be refused: a binary with only SASS and one with no `.nv_fatbin` section exit with 2 (`GX_E_NO_PTX`), and an entry of unknown kind and one whose size runs past its image exit with 3 (`GX_E_FATBIN`). Libraries given after the directory, such as a `libnccl.so`, are compared the same way.
