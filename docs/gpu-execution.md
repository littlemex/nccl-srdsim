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
- **Threads scheduled independently, run in groups.** Each thread has its own program counter and call stack, as sm_70 and later define it. Threads of a warp at the same instruction run together in one step, so a converged warp costs one step per instruction. A `.sync` operation waits for the lanes of its mask, and a block barrier for its expected count. A thread that spins on memory is never parked, since its writer may be outside the engine (NCCL's proxy, another process, the device stand-in).
- **Every function checked before it runs.** A function is read when a call first reaches it. Its instruction forms are checked against those the engine implements before its first instruction runs, and an unknown form refuses it (`GX_E_UNKNOWN_FORM`). Checking every module at load was rejected: `ncclDevFuncTable` makes every device function reachable, so the first ring kernel would need every protocol's forms.
- **Memory as the host's memory.** Loads and stores are relaxed and keep their exact width; 16-byte accesses use SSE. `fence.acq_rel.sys` is a full fence. A store to a mapped device register (`st.mmio`) calls the device stand-in synchronously, which is the hook for GPU-initiated EFA (EFA-GDA) from emulated GPU threads.
- **Streams as worker threads.** Each stream is a host thread that runs its kernels in order, asynchronously to the caller, as on a GPU. A kernel that spins without progress for longer than a bound fails with `GX_E_SPIN_STALL` instead of hanging the run.
- **Versions as data.** `lanes.toml` lists the NCCL and CUDA versions the engine is built and checked against. For each lane, the tables of imports, instruction forms, kernel entries and the digest of the PTX (`imports.tsv`, `census.tsv`, `entries.tsv`, `ptx.lock`) are generated, not written, so a new NCCL version shows up as a difference in those tables.

## Slices

| Slice | What it adds | State |
|---|---|---|
| S1a | Reading the fatbinary: `src/gpuexec/fatbin.{h,c}` and the `gx-fatbin` tool, which list a binary's entries and extract its PTX, uncompressed (LZ4 and zstd) | this page's first slice; checked in CI against `cuobjdump` |
| S1b-1 | Reading the relocatable device code: `src/gpuexec/ptxindex.{h,c}`, `ptxclosure.c` and the `gx-index` tool, which index the PTX of every module in `__nv_relfatbin`, link it by the PTX ISA's linkage rules, and give the closure of a kernel with its census; the L1 runtime's registration entry points (`src/gpu/register.c`) | this change; checked in CI against `cuobjdump` and NCCL's wheel |
| S1b-2a | The table of instruction forms (`src/gpuexec/forms.tsv`, `tools/gx_forms.py`): one row per form string of NCCL's code, with its decoded attributes and a status, checked in CI against the census of every `ncclDevFuncTable` entry | this change |
| S1b-2b to S1b-4 | The decoder and `gx-check`, the executor, launch through L1, and conformance kernels for each control (`GX_E_UNKNOWN_FORM`, `GX_E_NO_PTX`, `GX_E_FAULT`, `GX_E_SPIN_STALL`) | next |
| S2 | NCCL's intra-node AllReduce on the engine | after S1b |
| S3 | NCCL's network path through the real aws-ofi-nccl plugin, with the kernels on the engine | after S2 |

## Measured on the pinned versions

NCCL 2.32.6, built from source with `CUDARTLIB=cudart` and `compute_90` PTX, keeps 56 PTX entries in its fatbinary (21 MB of PTX, 166 kernel entries) and imports 75 symbols from the shared runtime. Its PTX uses 278 distinct instruction forms, with no indirect calls. NCCL's build compresses every entry (`-Xfatbin -compress-all`); the released wheel's 56 PTX entries target `compute_120`. In both, the PTX that `gx-fatbin` extracts is byte-identical to what `cuobjdump -xptx all` extracts.

## Reading NCCL's relocatable device code

NCCL compiles its classic kernels (`ncclDevKernel_*`, the ring and tree algorithms) with `-dc` and device-links them, so the fatbinary NCCL registers holds their linked SASS only. Their PTX is in the per-object relocatable fatbinaries, which a device-linked library keeps in its `__nv_relfatbin` section and hands to `__cudaRegisterFatBinary` in a version-2 wrapper: the linked image, and a null-terminated array of the objects' relocatable fatbinaries.

`gx-index` reads that section from a binary on disk:

```bash
gx-index -m libnccl.so.2
gx-index -e ncclDevKernel_AllReduce_f32_RING -t ncclDevFuncTable -f '^_Z[0-9]+ncclDevFunc_AllReduce_Sum_f32_RING_(LL|SIMPLE)v$' libnccl.so.2
```

The first form lists the modules. The second prints the closure of the kernel: the functions and variables it reaches, following of `ncclDevFuncTable` only the functions the expression keeps, then each instruction form with its count, the special registers, the built-ins (`vprintf`, `__assertfail`, `malloc`, `free`) and any name that resolves to nothing (exit 5). The index reads declarations only, and a function body only when the closure reaches it. A body is read one statement at a time (`src/gpuexec/ptxstmt.{h,c}`, the one reading of a body the decoder will share): labels, the declarations `.reg`, `.local`, `.param`, `.shared`, `.const` and `.global`, the directives `.pragma`, `.callprototype`, `.calltargets`, `.branchtargets` and `.loc` (which ends at its line, not at a `;`), scopes and instructions. Any other directive in a body is refused with its module and line (`GX_E_PTX`) rather than skipped, since a statement skipped without being understood could hide instructions from the census. It links by the PTX ISA's rules: a definition without a linkage directive is local to its module and wins there, a second `.visible` definition is an error (`GX_E_LINK`), `.weak` takes the first module's, `.common` merges into the largest, (of equal sizes, the first with an initializer), and an unsized `.extern .shared` array is dynamic shared memory. The engine reads one ISA for one target, so modules that differ in `.version`, `.target` or `.address_size`, or that carry PTX of different architectures, are refused; `-a` chooses the architecture when an image carries several.

The L1 runtime records what each registration hands over (`src/gpu/register.c`). With `SRDSIM_GPU_REGISTRATIONS=FILE`, it appends, for each registration, the process id, the wrapper version, the size and FNV-1a of each relocatable module in order, and the kernel names, each registration in one `write`. After `__cudaUnregisterFatBinary` a registration keeps its counts and names but no longer points into the unloaded library. A launch through the runtime is refused by name and records `cudaErrorNotSupported` as the last error, until the engine runs kernels.

Measured on the NCCL 2.32.6 wheel for CUDA 13 (`nvidia-nccl-cu13`), whose relocatable modules carry `compute_120` PTX at ISA 9.5. The wheel links the CUDA runtime statically, so its own registrations never reach the L1 runtime; the registration record is checked on a device-linked program instead.

| What | Count |
|---|---|
| Relocatable modules in `__nv_relfatbin` | 129 |
| Symbols indexed (defined) | 2,914 (1,833): 59 entries, 1,473 functions, 1,130 global and 252 shared variables |
| `ncclDevFuncTable` entries | 673 |
| Closure of `ncclDevKernel_AllReduce_f32_RING` with Sum f32 RING LL and SIMPLE | 3 functions, 6 variables, 8,978 instructions, 154 forms, 1 indirect call, every name resolved |
| Closure of the same kernel with every table entry | 674 functions, 879 variables, 4,642,405 instructions, 286 forms, every name resolved |
| Time and memory of `gx-index` for the first closure, index included | 0.46 s, 222 MB |

### Checking the index

```bash
tests/gpuexec/index_check.sh /tmp/gx-index "$CUDA_HOME/include" /path/to/libnccl.so.2
```

It needs `nvcc`, `cuobjdump`, `objcopy`, `python3`, `sha256sum` and the headers of liblz4 and libzstd. It runs the index's own tests on PTX written by hand (`tests/gpuexec/test_ptxindex.c`, one rule per check). It then builds a device-linked program of two translation units, and requires gx-index's PTX to be identical to `cuobjdump`'s and the closure of its kernel to cross into the second unit and resolve every name. The census must equal the one `tests/gpuexec/ptx_census.py` counts independently (by lines, not by tokens), and building the program with `-lineinfo`, which adds `.loc` lines, must leave the closure and the census unchanged. Run against the stand-in's runtime, the program's version-2 registration must list the same modules, bytes and order, that gx-index read from the file, and its kernel launch must be refused with `cudaErrorNotSupported` returned once by `cudaGetLastError`. For each library given, it requires the same PTX as `cuobjdump`, and a closure of `NCCL_ENTRY` through `ncclDevFuncTable` that resolves every name, both for `NCCL_FUNCS` and for every function of the table, with the independent census. With `NCCL_CENSUS=FILE`, the first library's closure and census must equal FILE; CI passes `tests/gpuexec/census/nccl-cu13-<NCCL_WHEEL>.txt` and checks the wheel against `NCCL_WHEEL_SHA256`, so a new NCCL version shows up as a difference in that file. The controls are a binary without `__nv_relfatbin` (exit 2) and a damaged image (exit 3).

## The table of instruction forms

`src/gpuexec/forms.tsv` lists every instruction form the engine knows, one row per form string as the census spells it (`ld.volatile.global.v4.u32`, `setp.ne.s32`). A row holds what the string means, decoded once by `tools/gx_forms.py`: the opcode, the opcode's own words (`hi`, `wide`, `satfinite`), the operand types in order, the state space, the memory order and scope, the vector count, the rounding and the comparison. The engine reads these columns and parses no modifier itself.

Each modifier is classified by its kind, and a modifier the grammar does not know is an error (exit 4). So a new NCCL version that emits a new modifier fails at the grammar instead of decoding to the nearest known form.

A row's status says what the engine does with the form:
- `exec`: it runs the form.
- `trap`: a module that uses the form loads, and a thread that reaches it stops the launch with `GX_E_UNKNOWN_FORM`. This is for paths a host does not take, such as `multimem` without NVLS.
- `decode`: a module that uses the form is refused at load.

Every row is `decode` until the executor runs its form.

```bash
tests/gpuexec/forms_check.sh CENSUS
```

CENSUS is `gx-index -e ncclDevKernel_AllReduce_f32_RING -t ncclDevFuncTable -f . libnccl.so.2`, the closure of every table entry: 286 forms for NCCL 2.32.6. The check requires that every row is what the grammar decodes its string to, and that every form of the census has a row; a missing form is named, with exit 6 (`GX_E_UNKNOWN_FORM`). Its controls require that an unknown modifier, a table without one of the census's forms, and a row whose attributes differ from its string each fail. CI runs it on the census of the pinned wheel.

## Checking the fatbinary reader

```bash
tests/gpuexec/fatbin_check.sh /tmp/gx-check
```

It needs `nvcc`, `cuobjdump`, `objcopy` and the development headers of liblz4 and libzstd. It builds a kernel with each fatbinary compression and two architectures, and requires the extracted PTX to be identical to `cuobjdump`'s. It then requires each control to be refused: a binary with only SASS and one with no `.nv_fatbin` section exit with 2 (`GX_E_NO_PTX`), and an entry of unknown kind and one whose size runs past its image exit with 3 (`GX_E_FATBIN`). Libraries given after the directory, such as a `libnccl.so`, are compared the same way.
