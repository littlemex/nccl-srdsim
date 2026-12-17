# Validating on EFA hardware through EKS

**English** | [日本語](eks-validation.ja.md)

This page describes how the parts of nccl-srdsim that need real hardware are run on an EKS cluster with GPU nodes that carry EFA devices, as Kubernetes Jobs. It was written for a `p6-b200.48xlarge` (eight NVIDIA B200, compute capability 10.0, eight EFA devices) and runs on any EFA GPU node whose instance type is given to it. The other pages say what each test checks: [GPU validation](gpu-validation.md) for the RMA plugin and [the libfabric provider](libfabric-provider.md) for the provider.

Each test is one Job in `tests/eks/jobs/`. The manifest is the whole definition of the test: the GPUs and EFA devices it requests, where it may run, its commands, and the rule that decides PASS or FAIL. Every Job ends by printing `VERDICT <name> PASS` or `VERDICT <name> FAIL` and exits 0 only on PASS. No Job requests more than two GPUs or more than one EFA device, so they can run beside other work on the same node.

## What is in the image

`tests/eks/Dockerfile` builds one image from the repository root, with every version from [`versions.env`](../versions.env):

| Part | Where | Used by |
|---|---|---|
| CUDA toolkit (`CUDA_DEFAULT`), from NVIDIA's repository through the keyring CI checks | `/usr/local/cuda` | all |
| The AWS EFA installer's user space (`EFA_INSTALLER_VERSION`): rdma-core, AWS's libfabric, aws-ofi-nccl (`EFA_INSTALLER_OFI_NCCL`, which the build checks) | `/opt/amazon` | tests 1 and 5 |
| The pinned libfabric (`LIBFABRIC_TAG`), built `--enable-efa=yes --with-cuda`, with this repository's provider beside it | `/opt/srdsim-libfabric`, provider in `lib/srdsim/libsrdsim-fi.so` | tests 3 and 5 |
| GDRCopy's library (`GDRCOPY_TAG`) | `/usr/local/lib` | libfabric, the plugin's GDRCopy build |
| The NCCL wheel (`NCCL_WHEEL`) and the pinned NCCL source for the plugin headers | `/opt/venv`, `/opt/nccl-src` | all |
| The RMA plugin, `test_fi_beside_efa`, and the GPU programs compiled for `CUDA_ARCH` (default `sm_100`) | `/opt/srdsim-build` | tests 1, 3, 5 |
| This repository | `/opt/nccl-srdsim` | test 2 builds in it, test 4 reads its tools |

The installer's aws-ofi-nccl has no RPATH, so test 5 runs it on the pinned libfabric by putting `/opt/srdsim-libfabric/lib` first on `LD_LIBRARY_PATH`. The device and the provider are then reached through one libfabric, and only `FI_PROVIDER_PATH` differs between them, which is the condition under which [the provider has been run](libfabric-provider.md#building).

The image build is also the compile check for `CUDA_ARCH`: it compiles `tests/gpu/*.cu` against the wheel's headers with every GIN backend enabled, with warnings as errors, and checks that the binary holds code for that architecture. CI compiles the same programs for `sm_90` and `sm_100` against the source headers with the device-side backends disabled (`gpu-test-compile`).

## Building the image

On any machine with Docker and BuildKit (not in the cluster):

```bash
docker buildx build -f tests/eks/Dockerfile -t srdsim-eks .
```

In the cluster, with BuildKit, from a `.tar.gz` of the repository fetched over HTTPS. The service account must be able to push to the ECR repository:

```bash
export NAMESPACE=srdsim REPOSITORY=111122223333.dkr.ecr.us-east-1.amazonaws.com/nccl-srdsim TAG=p6-b200
export BUILDER_SA=srdsim-builder
export NODE_NAMES=node-a.example.internal,node-b.example.internal
export CONTEXT_URL=https://github.com/littlemex/nccl-srdsim/archive/$(git rev-parse HEAD).tar.gz
tests/eks/run.sh build
```

For a commit that is not pushed, `git archive --format=tar.gz --prefix=nccl-srdsim/ HEAD` uploaded to S3 and a presigned URL of it serve as `CONTEXT_URL`. A build with an empty cache took about 4 minutes on a 36 vCPU machine, most of it fetching packages.

`tests/eks/build-image.yaml` runs BuildKit privileged, not the usual rootless image: on a pool whose nodes have Ubuntu's `apparmor_restrict_unprivileged_userns` on (the default since 23.10), the rootless image's re-exec into a new user namespace fails before `buildkitd` even starts (`failed to share mount point: /: permission denied`), which this sidesteps by never creating that namespace. Nothing about the node changes; only this one build Pod runs privileged, for the few minutes the build takes.

## Running

```bash
export NAMESPACE=srdsim IMAGE=111122223333.dkr.ecr.us-east-1.amazonaws.com/nccl-srdsim:p6-b200
export INSTANCE_TYPE=p6-b200.48xlarge GPU_TAINT=nvidia.com/gpu
export NODE_NAMES=node-a.example.internal,node-b.example.internal
tests/eks/run.sh 4-topology
tests/eks/run.sh 0-gpu-visible
tests/eks/run.sh 3-fi-beside-efa
tests/eks/run.sh 1-gin-backend
tests/eks/run.sh 2-gpu-recipe
tests/eks/run.sh 5-provider-vs-device
```

Test 6 crosses two real hosts, so it uses `tests/eks/run2.sh` (one Service plus two Jobs, primary on `NODE1` and secondary on `NODE2`) instead of `run.sh`:

```bash
export NAMESPACE=srdsim IMAGE=111122223333.dkr.ecr.us-east-1.amazonaws.com/nccl-srdsim:p6-b200
export INSTANCE_TYPE=p6-b200.48xlarge GPU_TAINT=nvidia.com/gpu
export NODE1=node-a.example.internal NODE2=node-b.example.internal
tests/eks/run2.sh 6-nccl-2node
```

Tests 7, 9 and 10 cross two hosts the same way and use `run2.sh` too; test 8 needs only one node and uses `run.sh`:

```bash
tests/eks/run2.sh 7-nixl-2node
tests/eks/run.sh 8-gin-weak-only
tests/eks/run2.sh 9-srdsim-plugin-2node
tests/eks/run2.sh 10-nccl-tuning-2node
tests/eks/run2.sh 12-c5-loaded-identity
```

`tests/eks/run.sh` applies the Job, waits for it, saves its log, its pod's description and its events under `eks-results/<time>-<name>/`, deletes the Job, and exits with the verdict. `tests/eks/run.sh render NAME` prints the manifest without applying it. `tests/eks/run2.sh` does the same for both the primary and secondary Job, saving `primary-*` and `secondary-*` files side by side, and the verdict it checks is each side's own `VERDICT <name>-primary|secondary` line, not the Kubernetes resource name (which carries an `srdsim-` prefix the printed line does not).

`GPU_TAINT` is the key of one of the `NoSchedule` taints the GPU nodes carry, which every Job tolerates along with `workload` and `capacity-reservation` (all three `operator: Exists`, since a shared pool's capacity reservation and workload taints carry values this test does not need to know); `nvidia.com/gpu` is the one distai-platform's own capacity pools set (`accelerator.taint`), so on that platform the other two tolerations are simply unused. The Jobs do not tolerate a node-readiness taint such as `distai.dev/startup-not-ready`: they wait until the node is ready. `NODE_NAMES` is a required comma-separated list of `kubernetes.io/hostname` values every Job's `nodeAffinity` restricts it to; on a shared pool with other tenants' nodes of the same instance type, instance-type alone is not a safe node selector. Nodes are cluster-scoped, so listing them (`kubectl get nodes -l node.kubernetes.io/instance-type=$INSTANCE_TYPE -o jsonpath='{range .items[*]}{.metadata.labels.kubernetes\.io/hostname}{"\n"}{end}' | paste -sd, -` prints the value `NODE_NAMES` takes) needs cluster-wide read; a user whose rights end at one namespace gets the names from the cluster operator. Test 4 requests nothing, so running it first on a new node also pulls the image there while the node is still busy with other work. Tests 5, 6, 7 and 9's two `hostPath` sysfs mounts (see Test 5 below) set `recursiveReadOnly: Enabled`, which needs Kubernetes 1.31+, a kernel 5.12+ and a container runtime that advertises support (containerd 2.x; not 1.7) on the node -- `kubectl get node -o jsonpath='{.status.runtimeHandlers}'` shows this. A node without it fails the pod's mount rather than silently falling back to a writable one, so a `FailedMount` event there means the cluster, not the test, needs upgrading.

| # | Job | GPUs | EFA | Time | PASS when |
|---|---|---|---|---|---|
| 0 | `0-gpu-visible` | 1 | 0 | 1 min (plus the image pull) | `nvidia-smi` in the pod lists exactly the one GPU requested, with its name, compute capability and driver version |
| 4 | `4-topology` | 0 | 0 | 2 min (plus the image pull) | GPUs and EFA devices are found with known NUMA nodes, and `tools/hwloc_xml.py` reads the result back with the same EFA count |
| 3 | `3-fi-beside-efa` | 0 | 1 | 2 min | `test_fi_beside_efa` passes: not named, only the device answers to `efa` and carries messages; named, only the provider does; and the device lists the same domains afterwards |
| 1 | `1-gin-backend` | 2 | 1 | 10 min | With `NCCL_GIN_TYPE` unset, `gin_signal_order` finishes on the installer's stack with no wrong element and NCCL's log names the backend, printed as `DEFAULT_BACKEND`. The runs with `NCCL_GIN_TYPE=2` (proxy) and `5` (EFA-GDA), and one through nccl-srdsim's own plugin, are recorded, not judged |
| 2 | `2-gpu-recipe` | 1 | 0 | 15 min | `tests/gpu/recipe.sh 3 5` exits 0: every delivery mode of both GPU tests produced its required outcome |
| 5 | `5-provider-vs-device` | 2 | 1 | 10 min | The 8 MiB `all_reduce` has no wrong element in any row; the device row moved at least its iterations times 8 MiB through the device's byte counters, and no provider row moved any; a device without readable byte counters is `UNMEASURED` and fails |
| 6 | `6-nccl-2node` | 8+8 | 8+8 | 15 min (`run2.sh`, two real hosts) | Every rank of `all_reduce`, `sendrecv` and `all_to_all` (16-rank ring, both hosts) and of `run_pairs`' eight independent 2-rank communicators exits with no wrong element, every rank went through `NET/OFI`, `probe_rail`'s isolated pair exits 0, and both hosts' Jobs complete |
| 7 | `7-nixl-2node` | 8+8 | 8+8 | 10 min (`run2.sh`, two real hosts) | `nixlbench`'s own result table is captured for 1 and 8 of the pod's EFA devices at 512 MiB, both sides' Jobs exit 0 |
| 8 | `8-gin-weak-only` | 2 | 1 | 10 min | With `ginStrongSignalsRequired`/`ginVaSignalsRequired` both false, `gin_signal_order` and `gin_get` pass on the proxy backend; the EFA-GDA row is recorded (its own, unrelated failure), not judged |
| 9 | `9-srdsim-plugin-2node` | 8+8 | 8+8 | 15 min (`run2.sh`, two real hosts) | `gin_signal_order` and `gin_get`, both through nccl-srdsim's own RMA plugin, exit 0 on every one of 8 cross-node pairs on both sides, each pair's log shows `GIN: backend srdsim` (and no other backend) and `[srdsim] device delivery`, and `probe_rail`'s one isolated pair shows exactly one of the pod's 8 EFA devices moved bytes |
| 10 | `10-nccl-tuning-2node` | 8+8 | 8+8 | 10 min (`run2.sh`, two real hosts) | Every row's `all_reduce` (two baselines plus six tuned rows, GPU 0 on each host only) exits 0 on both ranks with no wrong element and its log shows it went through `NET/OFI`; busbw itself is reported, not judged |
| 12 | `12-c5-loaded-identity` | 8+8 | 8+8 | 5 min (`run2.sh`, two real hosts) | On both hosts the image pins the same installer as the checkout, `all_reduce` (16 ranks) exits 0 on every rank through the `efa` provider, and every rank mapped exactly one libfabric, one net plugin, one `libefa` and one `libibverbs`, each a file the pinned installer ships with the same sha256; on the primary, eight controls each fail for their own reason |

## Test 1: which GIN backend

nccl-srdsim's RMA plugin serves NCCL's GIN proxy backend (`NCCL_GIN_TYPE=2`); a device-side backend, where the GPU drives the NIC (GDAKI, `3`, or EFA-GDA, `5`), bypasses it. In NCCL's own numbering (`nccl_device/core.h`), `2` is the proxy, `3` GDAKI and `5` EFA-GDA. aws-ofi-nccl 1.23.0 exports an EFA-GDA GIN table (`ncclGinPlugin_v15`) and RMA tables for NCCL's proxy (`ncclRmaPlugin_v14` to `_v16`); NCCL skips an external proxy GIN plugin in favour of its own proxy over the RMA table. So the expectation, from the source, is that the unset run uses EFA-GDA where the device supports it. The Job measures it.

Both aws-ofi-nccl's GIN and NCCL's socket RMA need GDRCopy, so the pod must be given `/dev/gdrdrv`: the node loads the `gdrdrv` module and the NVIDIA device plugin hands the device to GPU containers (its `gdrcopyEnabled` setting). The Job prints both before it runs, and prints a `CAUSE` line when NCCL could not open GDRCopy; without it no GIN backend comes up and the question is not answered.

It uses only what the installer provides: NCCL finds `libnccl-net.so` in `/opt/amazon/ofi-nccl/lib` through `ld.so.conf`, and that library carries the GIN and RMA tables. No `NCCL_RMA_PLUGIN` is set.

Measured on p6-b200.48xlarge (`results/20261214T094704Z-1-gin-backend/log.txt`): the expectation above was wrong for this workload. The unset run initializes both backends (`GIN: backend Libfabric using 1 connections` and `GIN: backend Libfabric_GDAKI using 1 connections`), but `gin_signal_order` needs strong GIN signals, and forcing EFA-GDA alone (`NCCL_GIN_TYPE=5`) fails outright (`GIN strong signals are required, but the GIN plugin does not support them` → `ncclDevCommCreate` fails) — so proxy (`2`) is the backend that actually ran, on every successful row including the one where `NCCL_RMA_PLUGIN` was pointed at nccl-srdsim's own plugin (`/opt/srdsim-build/libnccl-rma-srdsim.so` loads there, confirmed by the `RMA/Plugin: Successfully loaded` line; the unset/`2`/`5` rows all load the installer's own `libnccl-net.so` instead, so they exercise the installer's aws-ofi-nccl, not nccl-srdsim's code). GDAKI proper (`3`, distinct from EFA-GDA `5`) was not run, so "GDAKI needs strong signals it cannot give" is not established, only "EFA-GDA does not". Every successful row, including the device stand-in's own, also logs `GIN Proxy will not be using GDRCopy`: the backend that actually works here does not touch GDRCopy at all, so `/dev/gdrdrv` being openable (confirmed, `crw-rw-rw-`) was not what made these rows pass; it would only matter for EFA-GDA/GDAKI, which fails here for the unrelated, software-capability reason above before GDRCopy is reached.

## Test 4: the machine's layout

`tools/capture_profile.py` reads sysfs (every PCI device, its NUMA node and the bridges above it) and writes the `[[device]]` entries of a profile, in the format of `profiles/g7.48xlarge.toml`. The Job prints them between `BEGIN PROFILE` and `END PROFILE`; they are appended to `profiles/p6-b200.48xlarge.toml`, with the `lspci -tv` of the same run in its header comment. The `[expect.nixl]` table comes after, from `ci/nixl_topology.sh` on the captured layout, compared with the EFA devices a NIXL run on the machine reports using.

## Test 5: what the provider costs on this machine

Two ranks on two GPUs, each with its own `NCCL_HOSTID`, so that NCCL goes through aws-ofi-nccl with `OFI_NCCL_PROTOCOL=RDMA`. `tests/gpu/all_reduce.cu` times each `all_reduce` and checks every element. Around each row the Job reads the byte counters of the one EFA device the pod was given, so which path carried the data is measured: the device row must move the data through them, a provider row must not move anything. The counters are read from the host's sysfs, because the pod's own `/sys` belongs to its network namespace, where the kernel shows an RDMA device without its `hw_counters`; the Job mounts only `/sys/class/infiniband` and `/sys/devices` read-only, not all of `/sys`: its other branches (`/sys/fs/cgroup`, `/sys/kernel/debug`, `/sys/fs/bpf` and more) are themselves separate mounts, which a bind of all of `/sys` would still carry into the container, but whose own `readOnly` flag that single outer bind's does not apply to, leaving them writable from inside the pod; picking only the two subtrees above sidesteps that by not binding a source that has any of them underneath (on the tested node, none of its nine such mounts did — an empirical property of that node, which is why both mounts also carry `recursiveReadOnly: Enabled`, so a node that did have one would fail the pod rather than silently stay writable). When the device has no byte counter to read, the Job prints `UNMEASURED` and fails rather than read the counters as 0, and every row must have gone through the network plugin (`NET/Libfabric`), so a row that fell back to NCCL's socket transport fails instead of passing as a provider row. The host path needs a namespace that does not enforce the baseline Pod Security level. Reading `/sys/devices` this way also exposes this node's other tenants' host-side network interfaces and other EFA devices' byte counters (traffic volume, not payload) to the pod; this read-only, low-severity side channel is accepted for this test harness and is a separate concern from the write path `recursiveReadOnly` closes. The rows are the ones docs/libfabric-provider.md reports for a p5en.48xlarge, where the device took 0.83 ms, the provider 4.1 s with its defaults and 6.5 ms with 1 MiB chunks.

## Test 6: two real hosts over EFA

Sixteen ranks, eight GPUs and eight EFA devices per host, one NCCL communicator spanning both hosts (primary ranks 0-7, secondary ranks 8-15). The unique id is exchanged the same way the single-node tests exchange it between ranks of one pod (`tests/gpu/common.h`'s `exchange_id`), except the file it writes to is served across the two pods by a plain `python3 -m http.server` behind a Service, since there is no shared filesystem between them. Every rank is process-local GPU 0 of whatever `CUDA_VISIBLE_DEVICES` names (`all_reduce.cu`'s convention, now shared by `sendrecv.cu` and `all_to_all.cu`); the NCCL rank passed on the command line is never used to pick a GPU, because on the secondary side rank 8 must still land on local GPU 0, not on a GPU numbered 8 that does not exist.

Two kinds of case run:

- **Ring cases** (`all_reduce` at four sizes, `sendrecv`, `all_to_all`): sixteen ranks in one ring or one all-to-all. Of a ring's sixteen edges, fourteen join two GPUs of the same host over NVLink and only two cross the host boundary over EFA, so these cases' busbw is a mix of NVLink and EFA bandwidth, not a cross-node fabric number on its own — the 512 MiB `all_reduce` measured 481-498 GB/s, above even the combined send-plus-receive capacity of this host's EFA devices (see below), which only NVLink's contribution explains. They are kept because they are a real size sweep from latency-bound to bandwidth-bound and because they are the simplest possible correctness check of a 16-rank cross-host communicator.
- **`run_pairs` cases** (`all_reduce-pairs`, `sendrecv-pairs`): eight independent 2-rank communicators, GPU `g` on the primary paired only with GPU `g` on the secondary, nothing else. Every byte every one of them moves crosses the host boundary, so the sum of their rates is a genuine cross-node aggregate, comparable to the instance's own EFA figures.

Measured (512 MiB, 10 iterations, `results/20261214T103044Z-6-nccl-2node/primary-log.txt`): the eight pairs of `all_reduce-pairs` each measured 46.3-46.8 GB/s (under 1% spread), summing to **370.850 GB/s**; `sendrecv-pairs` summed to **372.622 GB/s**. A rerun (`results/20261214T105251Z-6-nccl-2node/`) reproduced this within noise (370.481/372.370 GB/s).

**The right one-way ceiling, from AWS's own published pages, is 400 Gbit/s (= 50 GB/s) per EFA device, not the 200 Gbit/s this page used in an earlier draft.** p6-b200.48xlarge has 8 network cards; each supports up to 400 Gbit/s of EFA bandwidth and, separately, up to 200 Gbit/s of ENA bandwidth on the same card (EFA and ENA share the underlying hardware but have different ceilings): [EFA configuration for P6-B200 instances](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa-acc-inst-types.html) ("each network card supports up to 400 Gbps EFA bandwidth and 200 Gbps ENA bandwidth"), consistent with the [P6 instance page](https://aws.amazon.com/ec2/instance-types/p6/) ("400 Gbps per GPU of EFAv4 networking ... 3.2 Tbps per P6-B200 instance") and the [UltraClusters page](https://aws.amazon.com/ec2/ultraclusters/) ("up to 3.2 terabits per second of EFAv4 networking"). `DescribeInstanceTypes`'s `NetworkCards[].PeakBandwidthInGbps: 200.0` is the *ENA* figure for the same card, not EFA's; an earlier draft of this page compared the measured rate against that ENA figure and called the result an unexplained 186% excess. That comparison used the wrong ceiling and is retracted.

Against the correct, EFA-specific 50 GB/s per device: the isolated pair (`probe_rail`, below) measured 46.3-46.8 GB/s, **about 93%**; the eight-pair aggregates (370.850/372.622 GB/s) against the 8-device one-way total (8 x 400 Gbit/s = 3,200 Gbit/s = 400 GB/s) are **92.7%/93.2%** — both are ordinary, explainable real-hardware efficiencies, not an anomaly.

`all_reduce.cu` computes `busbw = bytes * 2*(nranks-1)/nranks / time`; at `nranks=2` the factor is `2*(2-1)/2 = 1`, so `busbw` here is exactly `bytes/time`, NCCL's convention for a figure meant to compare directly against a *one-way* link rate (this part of a Fable 5.2 review, checked against the source, still holds and is why the comparison is to a one-way, not a doubled, figure).

Separately, whether one GPU's connection might be striped across more than one of the pod's 8 EFA devices (multi-rail) was settled on real hardware, not argued: `tests/eks/jobs/6-nccl-2node.yaml`'s `probe_rail` mounts the host's sysfs read-only (as test 5 does) and reads every one of the host's 8 EFA devices' byte counters before and after running exactly one pair (GPU 0 only, not all eight at once, to remove any ambiguity about overlapping windows). Measured (`results/20261214T105251Z-6-nccl-2node/primary-log.txt` and `secondary-log.txt`): on both hosts, exactly one device (`rdmap79s0`) moved bytes; the other seven moved none. Multi-rail is ruled out by this direct measurement: one GPU's traffic uses exactly one EFA device, not several.

The eight-pair aggregate (370-372 GB/s) is reported as the sum of eight individually-measured pairs launched together, not as a value confirmed to be simultaneous by any shared barrier or timestamp; given each pair's own timed region is only about 116 ms (10 x ~11.5 ms) and all eight are started in the same loop, concurrent execution is likely but not independently verified — this remains open. The single isolated pair's 46.5 GB/s, single-rail, ~93% result stands on its own regardless of that question. The ring cases' 481-498 GB/s remain uncompared to either figure, for the NVLink-mixing reason already given.

Separately: this test sets no `NCCL_RMA_PLUGIN`, `NCCL_NET_PLUGIN` or `LD_LIBRARY_PATH` override, and `NET/OFI Selected provider is efa` is the installer's own aws-ofi-nccl's standard log line (test 1's "control" run is nccl-srdsim's own RMA plugin; this test never loads it). So test 6 validates the installer's stock aws-ofi-nccl against real two-host EFA hardware — a useful reference point — not nccl-srdsim's own plugin running across two nodes; test 9, below, covers that.

## Test 7: NIXL across two real hosts

NIXL and `nixlbench`, built with the LIBFABRIC backend only (`tests/eks/Dockerfile`), move GPU memory between the same two real hosts test 6 uses, with the same environment test ergo's PD KV transfer uses (`FI_EFA_USE_DEVICE_RDMA=1`, `FI_EFA_ENABLE_SHM_TRANSFER=0`). It took four fixes, each found only by actually running it rather than from reading the code alone, across the four real-hardware attempts below, before a passing run's result table was actually captured:

1. `nixlbench --num_initiator_dev 8 --num_target_dev 8` under its default `--mode SG` computes `total = num_initiator_dev + num_target_dev = 16` in `determineTotal()`, and the ASIO runtime only accepts `total == 2`, so it fails with "Invalid total 16". `--mode MG` (one process drives several devices itself) does not hit this path (confirmed in `benchmark/nixlbench/src/worker/worker.cpp`).
2. This host's `/host/sys/class/infiniband/*/` holds 10 entries (8 `rdmap*` plus 2 `ibp*`). A plain alphabetical top-8 picks two `ibp*` entries first and misses two real `rdmap*` devices. Fixed with the same "only entries with real `hw_counters`" filter tests 6, 9 and 10's `efa_snapshot` already use.
3. The last `wait_for ready-efa8` timed out on nearly every run: the primary has nothing left to do right after its own efa8 finishes, so it writes `ready-efa8` and kills the HTTP server in the same instant, faster than the secondary's 1-second-granularity poll can see it. This final sync was unnecessary (the secondary's own `run_bench` exit code is enough) and was removed.
4. Even after that fix, a fixed `tail -40`/`-60` was pushed out of its window by efa8's 16-rail teardown log before it could capture the result table. Switched to printing from nixlbench's own table header line (`"Block Size (B)"`) to EOF, which finally kept the table in the saved log on the last of the four runs.

Measured at 512 MiB (536,870,912 bytes), `results/20261214T121835Z-7-nixl-2node/{primary,secondary}-log.txt`:

| EFA devices | Bandwidth (GB/s) | Against the one-way ceiling |
|---|---|---|
| 1 | 48.50 | 48.50/50 = 97.0% |
| 8 | 384.43 | 384.43/400 = 96.1% |

The single-device figure is somewhat higher than test 6's single isolated pair (46.3-46.8 GB/s); the eight-device figure is somewhat higher than test 6's eight-pair aggregate (370.85-372.62 GB/s, 92.7-93.2%). This is a different implementation (NIXL vs. NCCL) doing a different kind of transfer, so no claim is made that one beats the other; the numbers are recorded side by side, not ranked.

## Test 8: GIN's declared signal requirements, and the failure behind EFA-GDA

`tests/gpu/gin_signal_order.cu` and `gin_get.cu` had declared `ginStrongSignalsRequired` and `ginVaSignalsRequired` as `true`, even though neither kernel's data path uses anything beyond weak ready/free signals. That declaration, not a real capability gap, is what made test 1's unset run reject EFA-GDA outright with `gin_host.cc`'s own early check ("GIN strong signals are required, but the GIN plugin does not support them" → `ncclDevCommCreate` fails). Setting both flags to `false` and re-running on real hardware (`tests/eks/jobs/8-gin-weak-only.yaml`, `results/20261214T115857Z-8-gin-weak-only/log.txt`, PASS) confirmed the fix: that early rejection does not appear in this run's log, and EFA-GDA (`NCCL_GIN_TYPE=5`) now gets past that early check and reaches aws-ofi-nccl's own `createContext`, which then fails, for an unrelated reason the log states directly: `gdaki_mmio_region: host_register_iomem failed (this mapping of the EFA doorbell BAR into the GPU address space requires the NVIDIA driver to be loaded with NVreg_RegistryDwords="PeerMappingOverride=1")`. `ncclDevCommCreate` itself still fails either way (both failures surface through the same generic `ncclGinDevCommSetup` wrapper, see below) — what changed is which underlying reason it fails for. That parameter is set at the node's driver load time and cannot be changed from a Pod in a shared cluster — it is out of this repository's scope, a cluster-administrator decision. So "fixing the wrong signal-requirement declaration makes EFA-GDA work" is false: it only replaces one failure with a different, real one that this repository cannot itself resolve. The one classifier bug this test also found and fixed is in test 8's own code, not the plugin: `gin_host.cc`'s "DevComm setup failed" is a generic wrapper the same early-rejection check and this later, unrelated `createContext` failure both route through, so an older version of this test's classifier mislabeled the second failure as the first ("rejected", a bug fixed by 5484cbf).

## Test 9: nccl-srdsim's own plugin across two real hosts

Of tests 1 through 8, only test 1's `srdsim-proxy` control row exercises nccl-srdsim's own RMA plugin at all, and only on a single node; test 6 exercises the installer's stock aws-ofi-nccl across two real hosts. Nothing before this test ran nccl-srdsim's own plugin across the two-host boundary test 6 established. `tests/eks/jobs/9-srdsim-plugin-2node.yaml` does, with `NCCL_RMA_PLUGIN` pointed at `/opt/srdsim-build/libnccl-rma-srdsim.so` and eight independent cross-node GPU pairs (the same `run_pairs` shape as test 6), running `gin_signal_order`, `gin_get`, and a single isolated pair under `probe_rail`. It took three real fixes to reach a passing, trustworthy result, each found only by actually running it:

**The first version's `all_reduce`-based check was structurally incapable of testing what it claimed to.** `NCCL_RMA_PLUGIN` is a separate plugin slot NCCL only consults when a GIN backend asks for an RMA table to serve; an ordinary `ncclAllReduce` call never queries it, under any `NCCL_GIN_TYPE`. The first run's `all_reduce-srdsim` row measured ~46 GB/s/pair — in test 6's own 46.3-46.8 GB/s stock-baseline range — while never once logging `[srdsim] device delivery`. That row was removed outright (not relabelled), and `probe_rail` was switched from `all_reduce` to `gin_get`, which does exercise the plugin's data path.

**The same run's PASS gate penalized a genuine success.** It required the absence of `"NET/OFI Selected provider"` from a pair's log, on the assumption that line meant the installer's aws-ofi-nccl, not the plugin, had carried the data. One pair's log showed that exact line coexisting with `RMA/Plugin: Successfully loaded`, `GIN: backend srdsim using 1 connections`, `[srdsim] device delivery`, and `0 wrong elements` — NCCL's own bootstrap/control-plane legitimately uses the installer's aws-ofi-nccl even when the GIN data path itself genuinely goes through a different plugin. The gate was deleted and replaced with a positive, exact-match check: every pair's deduplicated `GIN: backend` line(s) must read exactly `GIN: backend srdsim`, ruling out a silent fallback to any other backend.

**`gin_get.cu`'s own teardown barrier assumed a shared filesystem that does not exist across two real hosts.** It had each rank write `<ID_FILE>.done.<rank>` next to its own copy of the id-exchange file and poll for every peer's `.done.<rank>` file at that same path — which only resolves to one shared file when both ranks' `ID_FILE` names the same inode, true only of test 1's single-host "told they are separate hosts" setup. In test 9's genuinely two-host run, each rank's `ID_FILE` is a local copy the harness makes once before the binary starts, with no live two-way sync while it runs, so a peer's `.done.` file is never visible. Running it on real hardware showed this directly: every pair's rank 0 and rank 1 each independently printed their own correct `"...0 wrong elements"` (the data transfer itself was fine) before hanging for 60 seconds and exiting 3 with `"rank <peer> never finished"`. `gin_signal_order.cu`, whose put+signal design is symmetric, has no equivalent barrier and needed no fix. The file-based wait was replaced with a single `ncclAllReduce` (one `int32`) on the same communicator — topology-independent by construction, so it behaves the same whether the two ranks are one pod or two real hosts.

A review of that fix (commit `d652ce9`) before accepting it found the fix's own failure path was unverified and likely wrong: `ncclAllReduce` only enqueues, so a genuinely hung peer leaves the real blocking call (the following `cudaStreamSynchronize`) stuck rather than making `ncclAllReduce` itself return an error, and the watchdog thread's `ncclCommAbort(comm)` on timeout left the main thread falling through to `ncclDevCommDestroy(comm, ...)` on an already-aborted communicator — undefined behaviour, not the deterministic `exit 3` the old file-based wait and its replacement's own comment both promised. The watchdog was rewritten to call `std::fprintf` plus `std::_Exit(3)` directly on timeout, with no `ncclCommAbort` and no second check afterward, intended to match the old wait's exact bounded/deterministic behaviour; `volatile bool barrier_done` (a data race) became `std::atomic<bool>`. Rebuilt and rerun on real hardware (commit `5fd5ac8`): the watchdog's own failure path has still never actually fired (every run has completed normally within the timeout), but the happy path — the one every pass depends on — was re-verified end to end with the corrected code in place.

Final confirmed result, both the third run (`results/20261214T124907Z-9-srdsim-plugin-2node/`, image tag `d652ce9`) and the fourth (`results/20261214T134638Z-9-srdsim-plugin-2node/`, image tag `5fd5ac8`, after the watchdog fix above): **both sides, both runs, `VERDICT ... PASS`.** `gin_signal_order` and `gin_get` each exit 0 on all 8 cross-node pairs on both sides; `probe_rail` shows exactly one EFA device (`rdmap79s0`) moving exactly 21,312 bytes on both sides (the same single-rail confirmation test 6's `probe_rail` already made, now with nccl-srdsim's own plugin on the GIN data path instead of the installer's stock aws-ofi-nccl). This closes the one gap test 6 named at its own end: nccl-srdsim's own plugin, not just the installer's stock aws-ofi-nccl, now has a real two-host result.

One process-level lesson from the rebuild between the third and fourth runs: the in-cluster BuildKit build got stuck for several minutes on an external SourceForge download (`asio-1.38.2.tar.gz`) unrelated to this change, and after the stuck Job was deleted and a fresh build launched, the completed Job was cleaned up by the shared cluster's own housekeeping before `run.sh`'s ten-second poll loop observed its `Complete` condition — leaving `run.sh` polling a now-nonexistent Job object until its own timeout, even though the build had already succeeded and pushed. `run.sh`'s poll loop does not currently distinguish "the Job disappeared" from "the Job is still running"; this is a real robustness gap, noted here rather than fixed, since it did not block this test's own result (the pushed image was confirmed directly against ECR).

## Test 10: NCCL tuning against the test 6 baseline

With test 6's cross-host pair as a known-good baseline (one-way, ~93% of EFA's rated 400 Gbit/s per device), `tests/eks/jobs/10-nccl-tuning-2node.yaml` varies `NCCL_PROTO`, `OFI_NCCL_PROTOCOL` and channel count one at a time and compares each against two re-measured baseline rows. aws-ofi-nccl has a branch in `platform-aws.cpp` that overwrites `NCCL_PROTO` to `Simple` on EFA for a byte-delivery-ordering reason, but `insert_envvar(..., overwrite=false)` (`include/nccl_ofi_environ.h`) does not override a value the user already set, confirmed by reading that source before trusting the comparison below.

Measured (512 MiB, 10 iterations, `results/20261214T125213Z-10-nccl-tuning-2node/`, image tag `d652ce9`, one try, no fixes needed), primary side's busbw:

| Row | Setting | busbw (GB/s) | vs. baseline-1 |
|---|---|---|---|
| baseline-1 | (default) | 46.160 | — |
| proto-ll128 | `NCCL_PROTO=LL128` | 31.150 | -32.5% |
| proto-simple | `NCCL_PROTO=Simple` | 46.389 | +0.5% |
| ofi-sendrecv | `OFI_NCCL_PROTOCOL=SENDRECV` | 31.568 | -31.6% |
| ofi-rdma | `OFI_NCCL_PROTOCOL=RDMA` | 46.356 | +0.4% |
| channels-1 | `NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1` | 19.230 | -58.3% |
| channels-8 | `NCCL_MIN_NCHANNELS=8 NCCL_MAX_NCHANNELS=8` | 46.529 | +0.8% |
| baseline-2 | (default, repeated) | 46.409 | +0.5% |

Only the `OFI_NCCL_PROTOCOL` rows have a log line that directly confirms the setting took hold: `ofi-sendrecv` alone shows `Using transport protocol SENDRECV (user set)` (every other row shows `RDMA`, `ofi-rdma` as `(user set)` too, the rest as `(platform set)`). `NCCL_PROTO` and the channel-count rows have no equivalent confirming log line at `NCCL_DEBUG=INFO`; for them, only the busbw itself is evidence. `proto-ll128`'s clearly-worse busbw is consistent with `LL128` actually having been used rather than silently overwritten back to `Simple` by aws-ofi-nccl's own override (a silently-overwritten run would be expected to match the baseline instead of regressing), but this is an inference from the number, not a logged confirmation.

**None of the three tuned knobs showed a clear, reproducible improvement.** `proto-simple` and `ofi-rdma` landed within baseline-1/baseline-2's own run-to-run spread (0.54%), as expected since both reselect what the default already uses. `channels-8` measured slightly above both baselines (+0.8%/+0.26%), but by a margin of the same order as that baseline-to-baseline spread itself, with only one measurement of each — not enough to call it a real gain rather than noise. `proto-ll128`, `ofi-sendrecv` and `channels-1` regressed clearly (-32.5%, -31.6%, -58.3%). This is consistent with the expectation set by test 6's own result: once a link is already running at ~93% of its rated one-way ceiling, there is little room left for these particular software-level knobs to find.

**`channels-8` repeated** (`results/20261215T203212Z-10-nccl-tuning-2node/`, image tag `p6-b200-580d874`, run to resolve the open question above): baseline-1 46.430, `channels-8` 46.348 (**-0.18%**, below baseline this time), baseline-2 46.377. The first run's +0.8% and this run's -0.18% straddle zero by about the same margin on either side — exactly what noise around no real effect looks like, not what a real gain with run-to-run variance looks like (which would stay on one side of zero). No tuning change is recommended from this test; `channels-8` is noise, not a gain.

## Test 11: broadening test 9 along size and parallelism, and a falsified assumption about EFA hw_counters

Test 9 ran at a single fixed point: 8 cross-node pairs, `ROUNDS=50`, `ELEMENTS=65536`, `CHUNKS=16`. `tests/eks/jobs/11-srdsim-plugin-sweep-2node.yaml` broadens both axes it left fixed — message size (`small`=4,096, `medium`=65,536, `large`=1,048,576 elements) and parallelism (1, 4, 8 pairs) — into a 3×3, 9-combination sweep of `gin_get` only (not `gin_signal_order`: this is about scaling an already-proven data path, not re-testing ordering semantics test 9 already covers). Each combination gets its own dedicated 8-port block (`port_base = 29500 + combo_index*8`, 72 ports total), so a side that reaches its next combination before its peer can only ever meet a listener for the wrong combination's own ports, never cross-connect into a different combination's rendezvous — a real risk with 9 sequential combinations and no explicit barrier between them, caught in design review before this test ever ran on real hardware.

**The first real-hardware run exposed a second, more interesting problem than the one it set out to check.** The design added an explicit bidirectional-traffic gate on top of test 9's own per-pair checks: `gin_get.cu`'s ring (`down=(rank+1)%nranks`, `up=(rank-1+nranks)%nranks`) is already bidirectional at `nranks=2` (both ranks get from each other every round), and the plan was to confirm that directly from EFA's host-side `hw_counters` rather than leave it an implicit fact. `docs/architecture.md` describes the get as a device-initiated RDMA read at the wire level ("EFA-GDA ... has no get; this path exists for code written against GIN backends that have one, such as aws-ofi-nccl's host-proxy backend, whose iget is `fi_read`"), and `src/device/qp.c`'s `wr_rdma_read` confirms the same at the device level — so the gate checked `rdma_read_bytes` (read-requester side) and `rdma_read_resp_bytes` (read-responder side), not `send_bytes`/`recv_bytes` (two-sided WRs that can move on pure control traffic) or `tx_bytes`/`rx_bytes` (wire totals that move for a one-way read too). On real hardware, that gate **failed on all 9 combinations**: `rdma_read_bytes` and `rdma_read_resp_bytes` were bit-identical before and after on every device, every size, every pair count (`results/20261215T180110Z-11-srdsim-plugin-sweep-2node/`, image tag `p6-b200-580d874`). Every pair still reported 0 wrong elements — the data itself was correct — so this was not a correctness regression.

Dumping all nine `*bytes*` `hw_counters` fields (not just the two gated on) showed what did move: `send_bytes`, `recv_bytes`, `rx_bytes`, `tx_bytes`, `rdma_write_bytes` and `rdma_write_recv_bytes` each increased by **exactly 21,312 bytes per active device, in every one of the 9 combinations** — identical for 4,096-element and 1,048,576-element payloads (a 256x difference in actual data volume), identical for 1 pair and 8 pairs, identical for 50 rounds and 20 rounds. A delta that does not scale with payload size or round count is connection/control-plane traffic, not the GPU-to-GPU RMA payload itself (the same 21,312-byte, single-device signature test 6's and test 9's own `probe_rail` already measured once, at their own single fixed point). **The conclusion this forces: on this cluster's p6-b200 driver/firmware stack, the device-initiated GIN get's actual bulk data transfer is not visible in host-side `/sys/class/infiniband/*/hw_counters` at all** — `docs/architecture.md` and `src/device/qp.c`'s own description of the wire-level operation is not in question, but host-visible hw_counters are not a reliable proxy for this specific path's data volume, only for whether a device was touched at all (which is exactly how test 6/9's own `probe_rail` already used them — a presence check, never a volume check — and is why their passing results were never actually contradicted by this).

The fix dropped the field-specific gate and replaced it with test 9's own presence check (devices with any `hw_counters` movement, summed across all nine fields first), generalized from test 9's single pair ("exactly one device") to this file's N pairs ("exactly N devices"); `rdma_read_bytes`/`rdma_read_resp_bytes` stayed in the log as a named, explicit diagnostic (not a gate), so a future run on different hardware or firmware can still see directly whether that counter pair ever does move. Rerun on real hardware (`results/20261215T181202Z-11-srdsim-plugin-sweep-2node/`, same image tag): **both sides PASS, all 9 combinations.** Every combination's device count matched its pair count exactly (1↔1, 4↔4, 8↔8, no WARN fired on either side), every pair reported 0 wrong elements, and `rdma_read_bytes`/`rdma_read_resp_bytes` stayed at 0 on every combination as the diagnostic confirms the first run's finding was not a fluke. Elapsed time per combination (primary side) ranged from 6.5 s (`large-p1`, fewest rounds and pairs) to 26.3 s (`medium-p8`, full parallelism at the size test 9 itself runs at).

## Test 12: the libraries a live NCCL job loads are the installer's, byte for byte

Every other test here takes for granted that the libfabric and aws-ofi-nccl the image's EFA installer put under `/opt/amazon` are the ones NCCL runs on. Nothing checked it, and on this image it is easy to break without noticing. The image carries a second libfabric, built from upstream source under `/opt/srdsim-libfabric`, and the installer's aws-ofi-nccl has no RPATH, so one `LD_LIBRARY_PATH` entry swaps them (test 5 does this on purpose). NCCL dlopens its net plugin, so `ldd` of the test binaries never shows the plugin, and a file on disk with the right hash says nothing about what a process mapped. `tests/eks/jobs/12-c5-loaded-identity.yaml` checks the loaded side directly. It is the first step of the GPU release check (C5): whatever runs past the plugin's `init()` on a GPU host rests on which binaries were loaded.

The expected side does not come from the image. `run2.sh` renders the installer version and sha256 from the checkout's `versions.env` into the manifest, and each side fails if the image's own `versions.env` pins something else. Each side then downloads that tarball, checks its sha256, unpacks every Ubuntu 24.04 `.deb` in it on its own with `dpkg-deb -x` (no install script runs), and hashes every file named `*.so*`. The GPU pods therefore need outbound HTTPS to `efa-installer.amazonaws.com`; without it the test stops at `IDENTITY FAIL could not download installer`. The pods also add the `IPC_LOCK` capability for EFA memory registration, which Pod Security `baseline` and `restricted` both refuse, so the namespace must enforce `privileged` or nothing. The installer carries two builds of aws-ofi-nccl, and two of its debs ship `libnccl-net-ofi.so` and `libnccl-tuner-ofi.so` with different bytes. Such a path is judged against the deb whose package and version `dpkg` says the image installed; if no deb matches, the test fails. The table's digest is printed on both sides.

The loaded side is read from the running ranks. `all_reduce` runs on 16 ranks across both hosts. While each local rank is alive, a watcher reads its `/proc/<pid>/maps` every 0.2 s and hashes each object of interest the moment it first appears. So the bytes compared are those of the file the live process maps, not whatever sits at that path after the process exits. The watcher keeps the union over all snapshots and records whether a snapshot was taken after NCCL logged `Init COMPLETE`. It also keeps the full list of file-backed paths of one snapshot for audit; rank 0's is printed as `MAPPED` lines.

A rank passes when all of these hold:

- a post-init snapshot exists;
- exactly one libfabric, one net plugin, one `libefa` and one `libibverbs` were mapped;
- nothing under `/opt/srdsim-libfabric` was mapped, and no object came from a deleted file;
- every mapped object that the installer ships at that path, or that is named `libfabric*`, `libnccl-net*`, `libibverbs*`, `libefa*`, `librdmacm*` or lies under `/opt/amazon`, is in the table with the same sha256. This covers the rdma-core providers that `libibverbs` loads, not only `libefa`.

The primary then runs eight controls, each of which must fail for its own reason:

| Control | What it changes | Required failure |
|---|---|---|
| hash | rank 0's real objects, against a table with libfabric's hash altered | `installer ships <hash>` |
| count | rank 0's real objects plus the other libfabric build | `2 libfabric objects mapped` |
| deleted | rank 0's real objects with libfabric marked as a deleted file | `mapped from a deleted file` |
| noinit | rank 0's real objects without the post-init snapshot | `no maps snapshot after Init COMPLETE` |
| nolibefa | rank 0's real objects without `libefa` | `0 libefa.so objects mapped` |
| parse | a maps line whose path holds a space and ends in ` (deleted)` | read as one path, marked deleted |
| swap | two live ranks with `/opt/srdsim-libfabric/lib` first on `LD_LIBRARY_PATH` | that libfabric `not shipped by the installer` |
| plugin | two live ranks with `NCCL_NET_PLUGIN` at a copy of the real plugin | the copy `not shipped by the installer` |

A live control whose substitute is never mapped counts as inconclusive, and that fails the test.

The run on two p6-b200 hosts, with installer 1.52.0, passed on both sides, and every control failed for its own reason. The table held 243 paths from 32 debs, with the same digest on both sides; the two aws-ofi-nccl paths shipped in two builds resolved to `libnccl-ofi 1.23.0-1`, the installed one. Each of the 16 ranks mapped 21 objects in scope, every one with the installer's sha256, among them:

| Object | Package |
|---|---|
| `/opt/amazon/efa/lib/libfabric.so.1.33.0` | `libfabric1-aws_2.7.0amzn4.0` |
| `/opt/amazon/ofi-nccl/lib/libnccl-net.so` | `libnccl-ofi_1.23.0-1` |
| `/usr/lib/x86_64-linux-gnu/libefa.so.1.7.65.0` | `ibverbs-providers_65.0-1` |
| `/usr/lib/x86_64-linux-gnu/libibverbs.so.1.18.65.0` | `libibverbs1_65.0-1` |

The rest are the other rdma-core providers `libibverbs` loads at start (`libmlx5`, `libmlx4`, `libhns`, `libmana`, `libionic` and the `libibverbs/*-rdmav65.so` modules), all from `ibverbs-providers_65.0-1`.

The swap control showed that the other build really gets loaded when the search path changes, which is the case this test exists for. All 512 of NCCL's channel lines read `via NET/Libfabric/<n>/GDRDMA`. They are recorded, not judged: requiring GDRDMA on the cross-host channels is the next C5 step.

Three earlier runs failed, and each time the checker failed closed:

- The table at first read only the debs at the top of the installer's directory, while rdma-core's debs sit in a subdirectory. Every rank then reported `libefa` and `libibverbs` as not shipped.
- A per-rank `timeout(1)` made `$!` the timeout process's pid, so the watcher read a maps file with no libraries in it. Every rank reported that no object of interest was ever mapped. The ranks now get a 600 s watchdog instead.
- Once the duplicate check really compared hashes, it found the two aws-ofi-nccl builds described above and failed until the table resolved them by the installed package.

What this does not show:

- that this node's libraries equal a production image's (a separate check, once a production image is reachable);
- anything about objects outside the scope above (NCCL itself, CUDA);
- what a library maps for less than the 0.2 s polling interval, or loads after the rank's last snapshot;
- that the bytes hashed are the mapped ones in every case: the hash reads the path again through `/proc/<pid>/root` while the process is alive, which a file replaced at that path in that moment would defeat;
- whether the bytes behave correctly beyond one 256 MiB `all_reduce`.

The inode from maps is recorded but not compared with `stat`, because overlayfs reports a different inode for the same file.
