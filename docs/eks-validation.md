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

`tests/eks/run.sh` applies the Job, waits for it, saves its log, its pod's description and its events under `eks-results/<time>-<name>/`, deletes the Job, and exits with the verdict. `tests/eks/run.sh render NAME` prints the manifest without applying it. `tests/eks/run2.sh` does the same for both the primary and secondary Job, saving `primary-*` and `secondary-*` files side by side, and the verdict it checks is each side's own `VERDICT <name>-primary|secondary` line, not the Kubernetes resource name (which carries an `srdsim-` prefix the printed line does not).

`GPU_TAINT` is the key of one of the `NoSchedule` taints the GPU nodes carry, which every Job tolerates along with `workload` and `capacity-reservation` (all three `operator: Exists`, since a shared pool's capacity reservation and workload taints carry values this test does not need to know); `nvidia.com/gpu` is the one distai-platform's own capacity pools set (`accelerator.taint`), so on that platform the other two tolerations are simply unused. The Jobs do not tolerate a node-readiness taint such as `distai.dev/startup-not-ready`: they wait until the node is ready. `NODE_NAMES` is a required comma-separated list of `kubernetes.io/hostname` values every Job's `nodeAffinity` restricts it to; on a shared pool with other tenants' nodes of the same instance type, instance-type alone is not a safe node selector. Test 4 requests nothing, so running it first on a new node also pulls the image there while the node is still busy with other work.

| # | Job | GPUs | EFA | Time | PASS when |
|---|---|---|---|---|---|
| 4 | `4-topology` | 0 | 0 | 2 min (plus the image pull) | GPUs and EFA devices are found with known NUMA nodes, and `tools/hwloc_xml.py` reads the result back with the same EFA count |
| 3 | `3-fi-beside-efa` | 0 | 1 | 2 min | `test_fi_beside_efa` passes: not named, only the device answers to `efa` and carries messages; named, only the provider does; and the device lists the same domains afterwards |
| 1 | `1-gin-backend` | 2 | 1 | 10 min | With `NCCL_GIN_TYPE` unset, `gin_signal_order` finishes on the installer's stack with no wrong element and NCCL's log names the backend, printed as `DEFAULT_BACKEND`. The runs with `NCCL_GIN_TYPE=2` (proxy) and `5` (EFA-GDA), and one through nccl-srdsim's own plugin, are recorded, not judged |
| 2 | `2-gpu-recipe` | 1 | 0 | 15 min | `tests/gpu/recipe.sh 3 5` exits 0: every delivery mode of both GPU tests produced its required outcome |
| 5 | `5-provider-vs-device` | 2 | 1 | 10 min | The 8 MiB `all_reduce` has no wrong element in any row; the device row moved at least its iterations times 8 MiB through the device's byte counters, and no provider row moved any; a device without readable byte counters is `UNMEASURED` and fails |
| 6 | `6-nccl-2node` | 8+8 | 8+8 | 15 min (`run2.sh`, two real hosts) | Every rank of `all_reduce`, `sendrecv` and `all_to_all` (16-rank ring, both hosts) and of `run_pairs`' eight independent 2-rank communicators exits with no wrong element, every rank went through `NET/OFI`, `probe_rail`'s isolated pair exits 0, and both hosts' Jobs complete |

## Test 1: which GIN backend

nccl-srdsim's RMA plugin serves NCCL's GIN proxy backend (`NCCL_GIN_TYPE=2`); a device-side backend, where the GPU drives the NIC (GDAKI, `3`, or EFA-GDA, `5`), bypasses it. In NCCL's own numbering (`nccl_device/core.h`), `2` is the proxy, `3` GDAKI and `5` EFA-GDA. aws-ofi-nccl 1.23.0 exports an EFA-GDA GIN table (`ncclGinPlugin_v15`) and RMA tables for NCCL's proxy (`ncclRmaPlugin_v14` to `_v16`); NCCL skips an external proxy GIN plugin in favour of its own proxy over the RMA table. So the expectation, from the source, is that the unset run uses EFA-GDA where the device supports it. The Job measures it.

Both aws-ofi-nccl's GIN and NCCL's socket RMA need GDRCopy, so the pod must be given `/dev/gdrdrv`: the node loads the `gdrdrv` module and the NVIDIA device plugin hands the device to GPU containers (its `gdrcopyEnabled` setting). The Job prints both before it runs, and prints a `CAUSE` line when NCCL could not open GDRCopy; without it no GIN backend comes up and the question is not answered.

It uses only what the installer provides: NCCL finds `libnccl-net.so` in `/opt/amazon/ofi-nccl/lib` through `ld.so.conf`, and that library carries the GIN and RMA tables. No `NCCL_RMA_PLUGIN` is set.

Measured on p6-b200.48xlarge (`results/20261214T094704Z-1-gin-backend/log.txt`): the expectation above was wrong for this workload. The unset run initializes both backends (`GIN: backend Libfabric using 1 connections` and `GIN: backend Libfabric_GDAKI using 1 connections`), but `gin_signal_order` needs strong GIN signals, and forcing EFA-GDA alone (`NCCL_GIN_TYPE=5`) fails outright (`GIN strong signals are required, but the GIN plugin does not support them` → `ncclDevCommCreate` fails) — so proxy (`2`) is the backend that actually ran, on every successful row including the one where `NCCL_RMA_PLUGIN` was pointed at nccl-srdsim's own plugin (`/opt/srdsim-build/libnccl-rma-srdsim.so` loads there, confirmed by the `RMA/Plugin: Successfully loaded` line; the unset/`2`/`5` rows all load the installer's own `libnccl-net.so` instead, so they exercise the installer's aws-ofi-nccl, not nccl-srdsim's code). GDAKI proper (`3`, distinct from EFA-GDA `5`) was not run, so "GDAKI needs strong signals it cannot give" is not established, only "EFA-GDA does not". Every successful row, including the device stand-in's own, also logs `GIN Proxy will not be using GDRCopy`: the backend that actually works here does not touch GDRCopy at all, so `/dev/gdrdrv` being openable (confirmed, `crw-rw-rw-`) was not what made these rows pass; it would only matter for EFA-GDA/GDAKI, which fails here for the unrelated, software-capability reason above before GDRCopy is reached.

## Test 4: the machine's layout

`tools/capture_profile.py` reads sysfs (every PCI device, its NUMA node and the bridges above it) and writes the `[[device]]` entries of a profile, in the format of `profiles/g7.48xlarge.toml`. The Job prints them between `BEGIN PROFILE` and `END PROFILE`; they are appended to `profiles/p6-b200.48xlarge.toml`, with the `lspci -tv` of the same run in its header comment. The `[expect.nixl]` table comes after, from `ci/nixl_topology.sh` on the captured layout, compared with the EFA devices a NIXL run on the machine reports using.

## Test 5: what the provider costs on this machine

Two ranks on two GPUs, each with its own `NCCL_HOSTID`, so that NCCL goes through aws-ofi-nccl with `OFI_NCCL_PROTOCOL=RDMA`. `tests/gpu/all_reduce.cu` times each `all_reduce` and checks every element. Around each row the Job reads the byte counters of the one EFA device the pod was given, so which path carried the data is measured: the device row must move the data through them, a provider row must not move anything. The counters are read from the host's sysfs, mounted read-only at `/host/sys`, because the pod's own `/sys` belongs to its network namespace, where the kernel shows an RDMA device without its `hw_counters`. When the device has no byte counter to read, the Job prints `UNMEASURED` and fails rather than read the counters as 0, and every row must have gone through the network plugin (`NET/Libfabric`), so a row that fell back to NCCL's socket transport fails instead of passing as a provider row. The host path needs a namespace that does not enforce the baseline Pod Security level. The rows are the ones docs/libfabric-provider.md reports for a p5en.48xlarge, where the device took 0.83 ms, the provider 4.1 s with its defaults and 6.5 ms with 1 MiB chunks.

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

Separately: this test sets no `NCCL_RMA_PLUGIN`, `NCCL_NET_PLUGIN` or `LD_LIBRARY_PATH` override, and `NET/OFI Selected provider is efa` is the installer's own aws-ofi-nccl's standard log line (test 1's "control" run is nccl-srdsim's own RMA plugin; this test never loads it). So test 6 validates the installer's stock aws-ofi-nccl against real two-host EFA hardware — a useful reference point — not nccl-srdsim's own plugin running across two nodes, which is not yet covered by any test here.
