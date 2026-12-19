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
| S1b-2a | The table of instruction forms (`src/gpuexec/forms.tsv`, `tools/gx_forms.py`): one row per form string of NCCL's code, with its decoded attributes and a status, checked in CI against the census of all the code an entry kernel can reach | done |
| S1b-2b | The decoder (`src/gpuexec/ptxdecode.{h,c}`) and `gx-check`, which decodes every function of every module: each instruction names its row of the table, and each operand is one of a closed set of kinds | this change; `gx-check` passes on NCCL's wheel in CI |
| S1b-2c to S1b-4 | The load check that refuses `decode` forms, the executor, launch through L1, and conformance kernels for each control (`GX_E_UNKNOWN_FORM`, `GX_E_NO_PTX`, `GX_E_FAULT`, `GX_E_SPIN_STALL`) | next |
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

CENSUS is `gx-index -E -t ncclDevFuncTable -f . libnccl.so.2`, the closure of every defined `.entry` and every table entry, which is all the code a launch can reach: 288 forms in 732 functions for NCCL 2.32.6. The check requires that every row is what the grammar decodes its string to, and that every form of the census has a row; a missing form is named, with exit 6 (`GX_E_UNKNOWN_FORM`). Its controls require that an unknown modifier, a table without one of the census's forms, and a row whose attributes differ from its string each fail. CI runs it on the census of the pinned wheel.

## The decoder and gx-check

`src/gpuexec/ptxdecode.{h,c}` reads one function's body once, through the same statement reader as the census (`ptxstmt.c`), into instructions the executor runs without looking at the text again. Each instruction points at its row of the form table, which the build generates from `forms.tsv` (`gx_forms.py c`): the form string is looked up whole, and the executor reads the row's columns, not the text. An instruction whose form has no row is `GX_E_UNKNOWN_FORM`. The decoder reads on past it to the end of the function, so a failure of another kind later in the same function is reported instead of hidden.

Each operand is one of a closed set of kinds, each read by one rule:

| Kind | Example | What the decoder keeps |
|---|---|---|
| register, predicate | `%r1`, `!%p1` | its slot in the function's register file and the width its `.reg` declares |
| immediate | `-1`, `0x10`, `0f3F800000` | the value, or the bits of a `0f`/`0d` float |
| special register | `%tid.x`, `%globaltimer`, `%pm3` | which one, and its component (`.x` to `.z` only where the register has them) or number |
| address | `[%rd1+-8]`, `[gvar+16]`, `[param0]` | a register or symbol base and an offset |
| symbol | `mov.u64 %rd1, gvar` | its space and offset, rebased at execution |
| vector, list | `{%r1, _, %r3, %r4}`, `%p1\|%p2`, `(param0, param1)` | its elements; a list only in a call |
| label, prototype | `$L__BB0_2`, `prototype_0` | the instruction, or the `.callprototype` (a `.branchtargets` or `.calltargets` list is refused; NCCL has none) |
| function | `helper`, `vprintf` | the function, or the engine built-in |
| sink | `_` | nothing |

Decoding checks that every token is one of these kinds and that every name resolves in its scope. It does not check how many operands of which kind a form takes, because the form table does not say; the executor reads each form's operands by that form's rule and refuses what the rule does not take.

Declarations are scoped by braces, so a call sequence's `param0` and `retval0`, redeclared in each sequence, are separate variables, and sibling call sequences reuse the same frame bytes. The frame holds the header's parameters first (return parameters, then the others, each with its own size and alignment; after `.ptr`, an `.align` is the pointee's and changes no layout), then the body's `.local` and `.param` variables, vectors and arrays included. Its size is that of the deepest nesting. A symbol is a space and an offset: `.global` and `.const` from the module instance, `.shared` from the block, `.local` and `.param` from the frame, so one decoded function serves every block and every instance of its module. A name the decoder cannot place (an undeclared register, a name that resolves to nothing, a name declared twice in one scope, a `.shared` variable inside a body) is `GX_E_PTX`, and so is a literal past 64 bits.

```bash
gx-check [-a ARCH] [-f] libnccl.so.2
gx-check [-f] MODULE.ptx...
```

`gx-check` decodes every defined function of every module and prints one line per function it could not decode. It exits 0 when all decode, 6 when the only failures are forms without a row, and 4 for anything else; `-f` prints how many instructions use each form. `gx-check` decodes every defined function, which includes the functions the `-E` census reaches from the entries, so a form the census misses would fail here. On NCCL 2.32.6 it decodes 734 functions, 4,729,953 instructions, with no failure, in about 16 seconds under ASan. The decoder's own tests are `tests/gpuexec/test_ptxdecode.c` (PTX written by hand, one rule per check) and `tests/gpuexec/gx_check_controls.sh` (the exit statuses).

## Checking the fatbinary reader

```bash
tests/gpuexec/fatbin_check.sh /tmp/gx-check
```

It needs `nvcc`, `cuobjdump`, `objcopy` and the development headers of liblz4 and libzstd. It builds a kernel with each fatbinary compression and two architectures, and requires the extracted PTX to be identical to `cuobjdump`'s. It then requires each control to be refused: a binary with only SASS and one with no `.nv_fatbin` section exit with 2 (`GX_E_NO_PTX`), and an entry of unknown kind and one whose size runs past its image exit with 3 (`GX_E_FATBIN`). Libraries given after the directory, such as a `libnccl.so`, are compared the same way.
