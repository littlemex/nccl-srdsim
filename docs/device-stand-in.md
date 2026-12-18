# The device stand-in

**English** | [日本語](device-stand-in.ja.md)

`src/device` builds `libibverbs.so.1` and `libefa.so.1`, two libraries that take the place of rdma-core's on a host with no EFA device. The efa provider of an unmodified libfabric loads them as it would load rdma-core's, finds EFA devices, and moves data through them between processes of one host, reordering it as SRD may. Code above libfabric, such as fabtests and the efa provider's own unit tests, then runs on the real efa provider without the hardware, and NIXL's choice of EFA devices can be checked on a recorded machine layout.

This differs from [the libfabric provider](libfabric-provider.md): that one replaces the efa provider, this one keeps it and replaces what is below it. What either can show is bounded by what it replaces.

## Building and running

```bash
make -C src/device OUT="$HOME/srdsim-device"
export LD_LIBRARY_PATH="$HOME/srdsim-device:$LIBFABRIC_PREFIX/lib"
export FI_EFA_ENABLE_SHM_TRANSFER=0
fi_info -p efa
```

`LIBFABRIC_PREFIX` is a libfabric built with the efa provider (`--enable-efa=yes`). The build needs the verbs and efadv headers (`libibverbs-dev`). The Makefile probes those headers for nine groups of optional verbs and efadv calls and builds the stand-in's versions of the ones present, so that it matches a provider built against the same headers. `CPPFLAGS=-I<dir>` points it at other headers than the build host's, such as those of the rdma-core the EFA installer ships, which `ci/gpu_ofi_nccl.sh` uses; `make -C src/device features` prints the result, and `ci/device_symbols.sh` checks that every verbs and efadv symbol a given provider binary imports is defined. `FI_EFA_ENABLE_SHM_TRANSFER=0` keeps two processes of one host on the device, not on shared memory.

CI runs it under the libfabric release `versions.env` pins, and only that one.

## Settings

| Variable | Default | Effect |
|---|---|---|
| `SRDSIM_DEVICE_COUNT` | `1` | How many EFA devices there are (at most 32), when `SRDSIM_DEVICE_PCI` is not set |
| `SRDSIM_DEVICE_PCI` | `0000:00:10.0`, `0000:00:11.0`, ... | The devices' PCI addresses, comma separated; also says how many there are. On a host whose `/sys` is its own rather than the L6 stand-in's, the host's EFA addresses: aws-ofi-nccl looks the devices up there by address |
| `SRDSIM_DEVICE_NAMES` | `srdsim0`, `srdsim1`, ... | The devices' names, comma separated, in the same order. On such a host, the host's EFA device names: aws-ofi-nccl reads `/sys/class/infiniband/NAME/` |
| `SRDSIM_MODE` | `srd` | `srd`: each device context sends its queued work, and the chunks of each RDMA operation, in a random order within a window. `inorder`: in the order they were queued |
| `SRDSIM_SEED` | from the process id | The seed of each context's `srd` choices. The choices also depend on timing, so a seed does not replay a run exactly |
| `SRDSIM_RUN_DIR` | `/tmp/srdsim-EUID` | The directory of the QP sockets, at most 79 bytes. Processes reach each other only through the same one, so two runs of one user that must not meet set different ones |
| `SRDSIM_EFA_DEVICE_CAPS` | see `profile.h` | The efadv device capability bits reported |
| `SRDSIM_DEVICE_LOG` | unset | Log the verbs calls that create, change or destroy objects, and every frame, to stderr |
| `SRDSIM_DEVICE_STATS` | unset | Append one line per device context at close: frames handled, frames that overtook an earlier operation of the same QP to the same destination, chunks drawn out of order, and payload bytes read from (`gpu_out`) and placed into (`gpu_in`) GPU memory of the GPU stand-in |
| `SRDSIM_DEVICE_TRACE` | unset | Write the trace that `tools/trace_check.py` checks against the device model |
| `SRDSIM_DEVICE_EVENTS` | unset | Append the event log that `tools/device_monitor.py` checks the device contract on |

`tools/hwloc_xml.py --device-pci PROFILE` and `--device-names PROFILE` give the values that put the devices of a machine in `profiles/` at that machine's addresses and names.

## How it works

Each device context has one thread, the agent, that does what the hardware does on its own: it sends the frames of posted work, places incoming sends in posted receives and incoming RDMA in registered memory, answers reads, and writes completions. Every QP owns an AF_UNIX datagram socket, a file named by its device and QP number in `SRDSIM_RUN_DIR`. All of this lives in `libibverbs.so.1`; `libefa.so.1` only passes the efadv calls on to it, so a process has one copy of the device's state whichever library it reached it through, which `ci/device_symbols.sh` checks.

- **Order.** Under `srd`, the next frame is drawn from the first 16 queued items, and the next chunk of an RDMA operation (32 KiB each) from its first 16 unsent chunks. Messages between two QPs, and the chunks of one operation, therefore arrive out of order, as SRD allows.
- **Memory.** Every local SGE and remote range is checked against an MR of the QP's protection domain that allows the access, and translated through the MR's IOVA. The memory an SGE names is read when its frame leaves, not when the work was posted, so a buffer changed before it was sent arrives changed, as it would from a device; inline data is copied when it is posted, as its definition requires. A read's answer reads the target's memory through its key, chunk by chunk. Memory of the GPU stand-in (`src/gpu`) is registered through that stand-in's contract (`src/gpu/srdsim_gpu_contract.h`, [docs/emulation.md](emulation.md)): by address with `ibv_reg_mr`, or by DMA-BUF with `ibv_reg_dmabuf_mr` when `SRDSIM_DEVICE_DMABUF=1` (otherwise `ibv_reg_dmabuf_mr` fails with `EOPNOTSUPP`, as it does on a kernel without DMA-BUF support). Either way the device reads and writes the GPU memory through the GPU stand-in's host view of it.
- **Completions.** They follow rdma-core's libefa: `vendor_err` is the device status, a completed RDMA read reads as `IBV_WC_SEND`, `slid` is the receiver's AH number for the sender or `0xffff`, and the source GID is given only when `slid` is `0xffff`. Posting follows libefa's checks: a send needs the QP in RTS (or SQD), every WR must be signaled unless `sq_sig_all` is set, only `IBV_SEND_SIGNALED` and `IBV_SEND_INLINE` are accepted, and a full queue says `ENOMEM`. Sends are posted through `ibv_wr_*`, as the efa provider does; `ibv_post_send` returns `EOPNOTSUPP`.
- **Isolation.** `SRDSIM_RUN_DIR` is created with mode `0700` and used only if this user owns it and no one else can enter it, so another user can neither bind a QP's name nor send to one. A frame must also come from the socket of the QP it names as its source, from a process of the same user. The sysfs tree the provider reads is made in a private directory by the first process that needs it, used by the processes it starts, and removed when that first process exits normally. A `SYSFS_PATH` that points elsewhere is refused.

## What it does not do

- **No loss, duplication or delay of its own.** Frames reorder but arrive once. A send that finds no posted receive waits for one with no limit, and so does the completion of a write with immediate data. The provider's retransmission, RNR and timeout paths are therefore not exercised, although the capability bits report RNR retry.
- **A full CQ drops completions.** An entry that does not fit is counted as an overrun and lost, as the stand-in's log reports; the trace then has no completion for it, which trace validation rejects.
- **No direct data path.** `efadv_query_cq` and `efadv_query_qp_wqs`, where the headers have them, return `EOPNOTSUPP`, so the provider's `efa-direct` data path, which writes the device's queue rings itself, never runs. Tests on the `efa-direct` fabric exercise the paths that go through verbs calls.
- **No wide work requests, no processing hints, no completion counters.** `efadv_get_max_sq_depth` answers for inline data up to `inline_buf_size` and refuses more, as a device whose `inline_buf_size_ex` is not larger does. `efadv_wr_set_processing_hints` is accepted on a QP created with `EFADV_WR_EX_WITH_PROCESSING_HINTS` and changes nothing. `ibv_query_comp_cntr_caps` and every completion counter call return `EOPNOTSUPP`, and `EFADV_DEVICE_ATTR_CAPS_COMP_CNTR` is not reported, so the provider counts completions in software. These calls exist when the headers have them (rdma-core 65 and later, which the EFA installer ships).
- **No link speed.** `ibv_query_port_speed` returns `EOPNOTSUPP`, as rdma-core does where the kernel does not answer, so a caller uses `active_speed` and `active_width` of `ibv_query_port` instead (libfabric's EFA provider calls it from v2.8.0 when the headers have it, rdma-core 62 and later).
- **UD QPs move no data.** They can be created and destroyed, which the `efa-dgram` fabric's setup needs, but their receives would start with a GRH and their delivery is unreliable, neither of which is modelled.
- **One host.** QPs reach each other through one directory of one host.
- **Assumed values.** The limits and statuses marked `assumed` in `profile.h` and in the code (for example the status of a send to a QP nobody listens on) have no hardware record yet ([#81](https://github.com/littlemex/nccl-srdsim/issues/81)). A test whose result depends on one of them checks the stand-in's choice, not the device's.

## How it is checked

All of these run in CI on a host with no EFA device, each suite as its own step after `ci/efa_build.sh`; `ci/efa_device.sh LIBFABRIC_SRC WORK` runs the build and every suite in one call, and says which failed. Those whose passing could come from the stand-in doing nothing come with a control that must fail.

| Check | What it shows | Control |
|---|---|---|
| `ci/efa_unit_tests.sh`: libfabric's efa unit tests | The provider's object lifecycle and error handling run on the stand-in. This build of libfabric replaces the provider's data path with the tests' stubs, so these tests say nothing about data movement. Every failure and skip must be one `tests/efa_unit/expected` or `tests/efa_unit/skipped` lists with its reason, every registered test must run, and a crash or a timeout fails the run | Without the stand-in only the tests in `tests/efa_unit/device_free` pass; a stand-in that reports a CQ in use as destroyed turns exactly the upstream test of that rule from passing to failing |
| `ci/efa_fabtests.sh`: fabtests with `-v` | Messages, tagged messages, RMA writes, writes with data and reads move correct data through the unmodified provider on the `efa` fabric; messages, writes and reads on `efa-direct`. `ci/fi_on_device.sh` runs this project's own provider tests (`test_fi_transfer`, `test_fi_multipeer`) on it too | |
| `ci/device_order.sh`: `tests/device/msg_order.c` | Every receive holds the message sent in that place, whole (EFA-MSG-001), while the stand-in's counter shows it reordered them | A provider built not to restore the order fails with the test's out-of-order exit status under `srd` and passes under `inorder` |
| `ci/device_order.sh`: 1 MiB writes under `srd` | 1 MiB writes check (`-v`) while the stand-in's counter shows chunks drawn out of order | A target that places each chunk where the next in order would go fails under `srd` and passes under `inorder` |
| `ci/device_trace.sh`: trace validation (`tools/trace_check.py`) | The order of the stand-in's events for sends and writes is a behaviour of `models/device/SrdDevice.tla`, and every operation checked finished | A trace with one write's acknowledgement moved before its last placement, and a stand-in that acknowledges writes early, are rejected at an acknowledgement |
| `ci/device_ack.sh`: `tests/device/ack_first.c` | A send completes while the receive's completion is slow to reach the target's CQ: the device acknowledges a message as it places it, before it pushes the receive's completion, so a thread that pushing the completion wakes cannot hold the acknowledgement back | A stand-in that queues the acknowledgement behind the completion fails |
| `ci/device_monitor.sh`: `tools/device_monitor.py` on `tests/device/msg_order.c` and `tests/device/destroy_queued.c` | The device's contract, checked on the event log the stand-in writes under `SRDSIM_DEVICE_EVENTS`: every operation it accepts ends exactly once, completed or dropped for a named reason; a target acknowledges an operation before it pushes the receive's completion; nothing completes at a QP after the QP's destroy. `destroy_queued` stops its target, so the destroy always meets queued writes, and the monitor requires that it did | A stand-in that acknowledges after the completion, one that throws queued writes away at a destroy, and an empty log each fail, on every run |
| `ci/device_peer_errors.sh`: `tests/device/write_to_closed.c` | A write to a peer that closed its endpoint, or only its registration, and a write from a sender the target never inserted, end with the errors real EFA returned for the same program, in order: bad QP (9) after an endpoint closes, bad remote registration (7) after a registration closes, and, on `efa-direct`, no address handle at the remote side (14) while the target's QP is alive. An RDMA write or read lands only at a target whose PD has an address handle for the sender; a send does not need one | A stand-in that lets RDMA from any sender land fails every unknown-sender case |
| `ci/device_isolation.sh` | A client run as another user is refused this user's QP directory, and the transfer does not complete. Runs only with passwordless sudo | |
| `ci/nixl_topology.sh` | NIXL's choice of EFA devices for each GPU, at the NIXL commits `versions.env` names, on the machine layouts in `profiles/`, and the rails its rail manager makes, compared with what libfabric offers for NIXL's hints. No data moves through NIXL here | With the EFA devices' NUMA nodes exchanged, the choice must follow |
| `ci/models.sh` | The device model's forbids-invariants hold and its permits-witnesses are reachable. Once a queue pair is destroyed, every operation posted to it ends with exactly one outcome recorded against it -- a normal completion, or the destroy's own record of meeting it -- never both of those and never neither (EFA-QPD-001, `models/device/SrdDeviceDestroy.tla`). This does not claim a destroy always finishes, which that model takes no position on. The provider's reorder buffer model delivers in order and strands nothing | Each guard removed on purpose breaks the property it protects, checked alone |

What trace validation covers is narrower than its name: it checks that the order of the events the stand-in reports (post, place, match, acknowledgement, completion) is one the model allows, for the first 40 sends and writes of each sending and receiving QP, leaving out reads and operations that ended in an error, and requires each checked operation's completions. It does not see the data or the completion's fields. The model's guarantees are inputs taken from the records in `spec/efa.toml`, not results about hardware.
