# EKS を通して EFA の実機で確かめる

[English](eks-validation.md) | **日本語**

このページは、nccl-srdsim のうち実機が要る部分を、EFA デバイスを持つ GPU ノードがある EKS クラスタで Kubernetes の Job として動かす方法を説明する。`p6-b200.48xlarge` (NVIDIA B200 が 8 枚、compute capability 10.0、EFA デバイスが 8 個) に向けて書いたが、インスタンスタイプを渡せば EFA を持つほかの GPU ノードでも動く。各テストが何を確かめるかは、RMA プラグインについては [GPU での検証](gpu-validation.ja.md)、プロバイダについては [libfabric プロバイダ](libfabric-provider.ja.md) にある。

テストは 1 つずつ `tests/eks/jobs/` の Job になっている。マニフェストがそのテストの定義のすべてで、要求する GPU と EFA デバイス、動かしてよいノード、コマンド、PASS と FAIL を決める規則が書いてある。どの Job も最後に `VERDICT <名前> PASS` か `VERDICT <名前> FAIL` を出し、PASS のときだけ 0 で終わる。GPU は 2 枚まで、EFA デバイスは 1 個までしか要求しないので、同じノードのほかの仕事と並べて動かせる。

## イメージの中身

`tests/eks/Dockerfile` はリポジトリのルートから 1 つのイメージを作る。版はすべて [`versions.env`](../versions.env) から取る。

| 部品 | 場所 | 使うテスト |
|---|---|---|
| CUDA ツールキット (`CUDA_DEFAULT`)。CI が確かめる keyring を通して NVIDIA のリポジトリから | `/usr/local/cuda` | すべて |
| AWS EFA インストーラ (`EFA_INSTALLER_VERSION`) のユーザ空間: rdma-core、AWS の libfabric、aws-ofi-nccl (`EFA_INSTALLER_OFI_NCCL`、ビルドが確かめる) | `/opt/amazon` | テスト 1 と 5 |
| 固定した libfabric (`LIBFABRIC_TAG`) を `--enable-efa=yes --with-cuda` でビルドし、このリポジトリのプロバイダを並べたもの | `/opt/srdsim-libfabric`、プロバイダは `lib/srdsim/libsrdsim-fi.so` | テスト 3 と 5 |
| GDRCopy のライブラリ (`GDRCOPY_TAG`) | `/usr/local/lib` | libfabric、プラグインの GDRCopy ビルド |
| NCCL の wheel (`NCCL_WHEEL`) と、プラグインのヘッダのための固定した NCCL のソース | `/opt/venv`、`/opt/nccl-src` | すべて |
| RMA プラグイン、`test_fi_beside_efa`、`CUDA_ARCH` (既定 `sm_100`) 向けにコンパイルした GPU のプログラム | `/opt/srdsim-build` | テスト 1、3、5 |
| このリポジトリ | `/opt/nccl-srdsim` | テスト 2 がこの中でビルドし、テスト 4 がツールを読む |

インストーラの aws-ofi-nccl には RPATH が無い。そこでテスト 5 は `/opt/srdsim-libfabric/lib` を `LD_LIBRARY_PATH` の先頭に置き、固定した libfabric の上で aws-ofi-nccl を動かす。デバイスにもプロバイダにも同じ 1 つの libfabric を通して届き、両者の違いは `FI_PROVIDER_PATH` だけになる。これは [プロバイダを動かしてきた条件](libfabric-provider.ja.md) と同じである。

イメージのビルドは `CUDA_ARCH` 向けのコンパイル確認も兼ねる。`tests/gpu/*.cu` を wheel のヘッダに対して GIN のバックエンドをすべて有効にし、警告をエラーにしてコンパイルし、バイナリにそのアーキテクチャのコードが入っていることを確かめる。CI (`gpu-test-compile`) は同じプログラムを `sm_90` と `sm_100` 向けに、ソースのヘッダで、デバイス側のバックエンドを無効にしてコンパイルする。

## イメージを作る

Docker と BuildKit のある機械で (クラスタの外):

```bash
docker buildx build -f tests/eks/Dockerfile -t srdsim-eks .
```

クラスタの中で BuildKit を使う場合は、HTTPS で取れるリポジトリの `.tar.gz` から作る。サービスアカウントは ECR のリポジトリへ push できなければならない。

```bash
export NAMESPACE=srdsim REPOSITORY=111122223333.dkr.ecr.us-east-1.amazonaws.com/nccl-srdsim TAG=p6-b200
export BUILDER_SA=srdsim-builder
export NODE_NAMES=node-a.example.internal,node-b.example.internal
export CONTEXT_URL=https://github.com/littlemex/nccl-srdsim/archive/$(git rev-parse HEAD).tar.gz
tests/eks/run.sh build
```

push していないコミットなら、`git archive --format=tar.gz --prefix=nccl-srdsim/ HEAD` を S3 に置き、その presigned URL を `CONTEXT_URL` にすればよい。キャッシュの無いビルドは 36 vCPU の機械で 4 分ほどで、大半はパッケージの取得である。

`tests/eks/build-image.yaml` は、ふつうの rootless イメージではなく、BuildKit を privileged で動かす。Ubuntu の `apparmor_restrict_unprivileged_userns` が有効な (23.10 以降は既定) ノードプールでは、rootless イメージが自分のユーザ名前空間へ re-exec しようとした時点で弾かれ (`failed to share mount point: /: permission denied`)、`buildkitd` 自体が起動しない。この Job だけ privileged にして、そのユーザ名前空間を最初から作らないことで避けている。ノード側は何も変えておらず、ビルドにかかる数分のあいだだけこの 1 個の build Pod が privileged で動く。

## 動かす

```bash
export NAMESPACE=srdsim IMAGE=111122223333.dkr.ecr.us-east-1.amazonaws.com/nccl-srdsim:p6-b200
export INSTANCE_TYPE=p6-b200.48xlarge GPU_TAINT=nvidia.com/gpu
export NODE_NAMES=node-a.example.internal,node-b.example.internal
tests/eks/run.sh 0-gpu-visible
tests/eks/run.sh 4-topology
tests/eks/run.sh 3-fi-beside-efa
tests/eks/run.sh 1-gin-backend
tests/eks/run.sh 2-gpu-recipe
tests/eks/run.sh 5-provider-vs-device
```

テスト 6 は実機のホストを 2 台跨ぐので、`run.sh` ではなく `tests/eks/run2.sh` (Service 1 個 + Job 2 個、primary が `NODE1`、secondary が `NODE2`) を使う。

```bash
export NAMESPACE=srdsim IMAGE=111122223333.dkr.ecr.us-east-1.amazonaws.com/nccl-srdsim:p6-b200
export INSTANCE_TYPE=p6-b200.48xlarge GPU_TAINT=nvidia.com/gpu
export NODE1=node-a.example.internal NODE2=node-b.example.internal
tests/eks/run2.sh 6-nccl-2node
```

テスト 7・9・10 も同じように実機 2 台を跨ぐので `run2.sh` を使う。テスト 8 は 1 ノードで済むので `run.sh` を使う。

```bash
tests/eks/run2.sh 7-nixl-2node
tests/eks/run.sh 8-gin-weak-only
tests/eks/run2.sh 9-srdsim-plugin-2node
tests/eks/run2.sh 10-nccl-tuning-2node
tests/eks/run2.sh 12-c5-loaded-identity
```

`tests/eks/run.sh` は Job を適用して終わりを待ち、ログと Pod の説明とイベントを `eks-results/<時刻>-<名前>/` に残し、Job を消して、判定どおりの終了コードで終わる。`tests/eks/run.sh render 名前` は適用せずにマニフェストを表示する。`tests/eks/run2.sh` は primary と secondary の両方について同じことをし、`primary-*`・`secondary-*` のファイルを並べて残す。判定に使うのは、Kubernetes 上のリソース名 (`srdsim-` が付く) ではなく、各 Pod 自身が出す `VERDICT <名前>-primary|secondary` の行である。

`GPU_TAINT` は GPU ノードに付いた `NoSchedule` の taint のキーで、どの Job もこれと `workload`・`capacity-reservation` (全部 `operator: Exists`。共有プールの capacity reservation と workload の taint は、このテストが知らなくてよい値を持つため) を許容する。distai-platform の capacity pool が付けるのは `nvidia.com/gpu` (`accelerator.taint`) だけなので、そのプラットフォームでは残り 2 つの toleration は単に使われない。`distai.dev/startup-not-ready` のようなノードの準備待ちの taint は許容しない。ノードの準備ができるまで待つ。`NODE_NAMES` は、各 Job の `nodeAffinity` が縛る `kubernetes.io/hostname` のカンマ区切りの必須リストである。同じインスタンスタイプのノードがほかのテナントにもある共有プールでは、instance-type だけでは安全なノード選択にならない。ノードはクラスタ全体のものなので、一覧 (`kubectl get nodes -l node.kubernetes.io/instance-type=$INSTANCE_TYPE -o jsonpath='{range .items[*]}{.metadata.labels.kubernetes\.io/hostname}{"\n"}{end}' | paste -sd, -` で `NODE_NAMES` の形のまま出る) にはクラスタ全体の読み取り権限が要る。権限が 1 つの namespace の中だけの利用者は、ノード名をクラスタの管理者から受け取る。テスト 4 は何も要求しないので、新しいノードで最初に動かすと、ノードがほかの仕事で埋まっていてもイメージをそこへ取ってこられる。テスト 5・6・7・9 の 2 つの `hostPath` sysfs マウント (下のテスト 5 を参照) には `recursiveReadOnly: Enabled` を付けている。これには Kubernetes 1.31 以上、カーネル 5.12 以上、対応を広告するコンテナランタイム (containerd 2.x。1.7 では不可) がノード側に要る。`kubectl get node -o jsonpath='{.status.runtimeHandlers}'` で確認できる。対応していないノードでは、書き込み可能なまま黙ってフォールバックするのではなく Pod のマウント自体が失敗するので、そこで `FailedMount` が出たらテストでなくクラスタ側を上げる必要があるということである。

| # | Job | GPU | EFA | 時間 | PASS の条件 |
|---|---|---|---|---|---|
| 0 | `0-gpu-visible` | 1 | 0 | 1 分 (とイメージの取得) | Pod の中の `nvidia-smi` が要求した 1 枚の GPU だけを、名前・compute capability・ドライバーのバージョンつきで表示する |
| 4 | `4-topology` | 0 | 0 | 2 分 (とイメージの取得) | GPU と EFA デバイスが NUMA ノードつきで見つかり、`tools/hwloc_xml.py` が結果を同じ EFA の数で読み戻せる |
| 3 | `3-fi-beside-efa` | 0 | 1 | 2 分 | `test_fi_beside_efa` が通る: 名指ししないと `efa` に答えるのはデバイスだけでメッセージを運び、名指しするとプロバイダだけが答える。終わったあともデバイスが同じドメインを返す |
| 1 | `1-gin-backend` | 2 | 1 | 10 分 | `NCCL_GIN_TYPE` を設定せずに、インストーラの部品の上で `gin_signal_order` が誤った要素 0 で終わり、NCCL のログに使ったバックエンドが出る (`DEFAULT_BACKEND` として表示)。`NCCL_GIN_TYPE=2` (proxy) と `5` (EFA-GDA)、および nccl-srdsim 自身のプラグインを通す 1 回の結果は記録するだけで判定しない |
| 2 | `2-gpu-recipe` | 1 | 0 | 15 分 | `tests/gpu/recipe.sh 3 5` が 0 で終わる。つまり両方の GPU テストのすべての配達モードが求められる結果を出した |
| 5 | `5-provider-vs-device` | 2 | 1 | 10 分 | 8 MiB の `all_reduce` がどの行でも誤った要素 0。デバイスの行はデバイスのバイト数カウンタを反復回数 x 8 MiB 以上動かし、プロバイダの行は 1 バイトも動かさない。読めるバイト数カウンタが無ければ `UNMEASURED` で失敗 |
| 6 | `6-nccl-2node` | 8+8 | 8+8 | 15 分 (`run2.sh`、実機 2 台) | `all_reduce`・`sendrecv`・`all_to_all` (16 ランクのリング、両ホスト) と、`run_pairs` の 8 個の独立した 2-rank communicator のすべてのランクが誤った要素 0 で終わり、全ランクが `NET/OFI` を通り、`probe_rail` の単独ペアも 0 で終わり、両ホストの Job が完了する |
| 7 | `7-nixl-2node` | 1 | 1-8 | 10 分 (`run2.sh`、実機 2 台) | `nixlbench` 自身の結果表を EFA 1 本と 8 本・512 MiB で取得でき、両側の Job が 0 で終わる |
| 8 | `8-gin-weak-only` | 2 | 1 | 10 分 | `ginStrongSignalsRequired`・`ginVaSignalsRequired` を両方 false にした状態で `gin_signal_order`・`gin_get` が proxy バックエンドで通る。EFA-GDA の行は (別の無関係な理由での失敗を) 記録するだけで判定しない |
| 9 | `9-srdsim-plugin-2node` | 2+2 | 1+1 | 15 分 (`run2.sh`、実機 2 台) | nccl-srdsim 自身の RMA プラグインを通す `gin_signal_order`・`gin_get` が、両側 8 ペアすべてで 0 で終わり、各ペアのログに `GIN: backend srdsim` (他のバックエンド名は出ない) と `[srdsim] device delivery` が出て、`probe_rail` はちょうど 1 本の EFA デバイスだけがバイトを動かしたことを示す |
| 10 | `10-nccl-tuning-2node` | 2 | 1 | 10 分 (`run2.sh`、実機 2 台) | 各行の `all_reduce` (ベースライン 2 回+チューニング 6 回) が両ランクとも誤った要素 0 で終わり `NET/OFI` を通る。busbw 自体は記録するだけで判定しない |
| 12 | `12-c5-loaded-identity` | 8+8 | 8+8 | 5 分 (`run2.sh`、実機 2 台) | 両ホストで、イメージの installer の固定がチェックアウトと一致し、`all_reduce` (16 ランク) が全ランクで `efa` プロバイダを通って 0 で終わり、全ランクが libfabric・ネットプラグイン・`libefa`・`libibverbs` をちょうど 1 つずつマップしていて、そのどれもが固定した installer の出荷するファイルと sha256 まで一致する。primary では 8 つの対照がそれぞれ自分の理由で落ちる |

## テスト 1: どの GIN バックエンドか

nccl-srdsim の RMA プラグインが受け持つのは NCCL の GIN の proxy バックエンド (`NCCL_GIN_TYPE=2`) である。GPU が NIC を直接動かすデバイス側のバックエンド (GDAKI の `3`、EFA-GDA の `5`) はプラグインを通らない。NCCL 自身の番号 (`nccl_device/core.h`) では `2` が proxy、`3` が GDAKI、`5` が EFA-GDA である。aws-ofi-nccl 1.23.0 は EFA-GDA の GIN の表 (`ncclGinPlugin_v15`) と、NCCL の proxy 用の RMA の表 (`ncclRmaPlugin_v14` から `_v16`) を出している。NCCL は外部の proxy の GIN プラグインを使わず、RMA の表の上の自前の proxy を使う。だからソースから見た予想は、デバイスが対応していれば設定なしの実行は EFA-GDA を使う、である。Job はそれを実測する。

aws-ofi-nccl の GIN も NCCL のソケットの RMA も GDRCopy を使うので、Pod には `/dev/gdrdrv` が渡っていなければならない。ノードが `gdrdrv` モジュールを読み込み、NVIDIA の device plugin が GPU のコンテナにその装置を渡す (`gdrcopyEnabled` の設定) ことが要る。Job は実行の前に両方を出し、NCCL が GDRCopy を開けなかったときは `CAUSE` の行を出す。GDRCopy が無いと GIN のバックエンドは 1 つも立たず、この問いには答えが出ない。

使うのはインストーラが入れたものだけである。NCCL は `ld.so.conf` を通して `/opt/amazon/ofi-nccl/lib` の `libnccl-net.so` を見つけ、そのライブラリが GIN と RMA の表を持つ。`NCCL_RMA_PLUGIN` は設定しない。

p6-b200.48xlarge での実測 (`results/20261214T094704Z-1-gin-backend/log.txt`): 上の予想はこのワークロードでは外れていた。設定なしの実行は両方のバックエンドを初期化する (`GIN: backend Libfabric using 1 connections` と `GIN: backend Libfabric_GDAKI using 1 connections`) が、`gin_signal_order` は strong な GIN signal を要り、EFA-GDA だけを強制する (`NCCL_GIN_TYPE=5`) と失敗する (`GIN strong signals are required, but the GIN plugin does not support them` → `ncclDevCommCreate` が失敗)。そのため proxy (`2`) が実際に動くバックエンドであり、これは `NCCL_RMA_PLUGIN` を nccl-srdsim 自身のプラグイン (`/opt/srdsim-build/libnccl-rma-srdsim.so`、`RMA/Plugin: Successfully loaded` の行で確認) に向けた行でも同じだった。設定なし・`2`・`5` の 3 回はどれもインストーラ自身の `libnccl-net.so` を読み込んでおり、nccl-srdsim 自身のコードは通っていない。GDAKI そのもの (`3`、EFA-GDA の `5` とは別) は走らせていないので、「GDAKI は strong signal に非対応」とまでは言えない。成功した行はどれも (device stand-in 自身の行も含めて) `GIN Proxy will not be using GDRCopy` を出しており、実際に通る経路は GDRCopy を使っていない。つまり `/dev/gdrdrv` が開けること (確認済み、`crw-rw-rw-`) は、これらの行が通った理由そのものではない。GDRCopy が要るとすれば EFA-GDA/GDAKI 側だが、そちらは上記の無関係な理由で先に失敗するため、GDRCopy が実際に使われる場面はまだ検証できていない。

## テスト 4: 機械の配置

`tools/capture_profile.py` は sysfs (すべての PCI デバイス、その NUMA ノード、上にあるブリッジ) を読み、`profiles/g7.48xlarge.toml` と同じ形式でプロファイルの `[[device]]` を書く。Job はそれを `BEGIN PROFILE` と `END PROFILE` のあいだに出す。これを `profiles/p6-b200.48xlarge.toml` に足し、同じ実行の `lspci -tv` を先頭のコメントに入れる。`[expect.nixl]` の表はそのあとで、取った配置に `ci/nixl_topology.sh` を流した結果を、実機の NIXL が使うと報告した EFA デバイスと突き合わせて作る。

## テスト 5: この機械でプロバイダにかかる費用

2 枚の GPU に 2 ランクを置き、それぞれに別の `NCCL_HOSTID` を与えて、NCCL に aws-ofi-nccl を `OFI_NCCL_PROTOCOL=RDMA` で使わせる。`tests/gpu/all_reduce.cu` が `all_reduce` を 1 回ずつ時間を測り、要素を全部確かめる。Job は各行の前後で、Pod に割り当てられた 1 つの EFA デバイスのバイト数カウンタを読むので、どの経路がデータを運んだかを測って決められる。デバイスの行はカウンタを動かさなければならず、プロバイダの行は何も動かしてはならない。カウンタはホストの sysfs から読む。Pod 自身の `/sys` は Pod のネットワーク名前空間のもので、そこではカーネルが RDMA デバイスを `hw_counters` 無しで見せるからである。Job がマウントするのは `/sys` 全部ではなく `/sys/class/infiniband` と `/sys/devices` の 2 つだけを読み取り専用にしたものである。`/sys` の他の枝 (`/sys/fs/cgroup`・`/sys/kernel/debug`・`/sys/fs/bpf` など) はそれ自体が別のマウントで、`/sys` 全部を 1 本で bind すればそれらは一緒にコンテナへ持ち込まれてしまうが、その外側の bind に付けた `readOnly` はそれらの枝には及ばず、中からは書き込めてしまう。今回の 2 つの部分木だけを選ぶのは、そうした別マウントを下に持たないマウント元を選ぶことで同じ問題を避ける方法であり (検証したノードでは、9 本あった別マウントのどれも `/sys/class` と `/sys/devices` の下には無かった。ただしこれはそのノードの構成についての実測であって、全ノードで保証されるものではない。だからこそ両方のマウントに `recursiveReadOnly: Enabled` も付けていて、もし別マウントを持つノードがあれば、気づかず書き込み可能なままにする代わりに Pod の起動そのものを失敗させる)。読めるバイト数カウンタが無いときは、カウンタを 0 と読まずに `UNMEASURED` と出して失敗にする。また、どの行もネットワークのプラグイン (`NET/Libfabric`) を通っていなければならないので、NCCL のソケットの経路に落ちた行は、プロバイダの行として通らずに失敗する。ホストのパスを使うので、Pod Security の baseline を強制しない名前空間が要る。この方法で `/sys/devices` を読めるようにすると、同じノードの他のテナントのホスト側ネットワークインタフェースや他の EFA デバイスのバイト数カウンタ (転送量であって中身ではない) も Pod から見えてしまう。これは読み取りだけの低リスクな副経路で、このテストハーネスでは許容している。`recursiveReadOnly` が塞ぐのは書き込みの経路であり、こちらの読み取りの経路とは別の話である。行の組み方は docs/libfabric-provider.ja.md の p5en.48xlarge の測定と同じで、そこではデバイスが 0.83 ms、既定のプロバイダが 4.1 秒、1 MiB のチャンクで 6.5 ms だった。

## テスト 6: 実機 2 台を EFA で跨ぐ

16 ランク、1 ホストあたり GPU 8 枚・EFA 8 本で、1 つの NCCL communicator が 2 台のホストに跨る (primary がランク 0-7、secondary がランク 8-15)。unique id の受け渡しは、単一ノードのテストが同じ Pod 内のランク間でやっているのと同じ方法 (`tests/gpu/common.h` の `exchange_id`) だが、2 つの Pod の間には共有ファイルシステムが無いので、書き込み先のファイルを Service の後ろに立てた素の `python3 -m http.server` で配る。どのランクもプロセスから見えるローカルの GPU 0 であり (`CUDA_VISIBLE_DEVICES` が実際の GPU を選ぶ、`all_reduce.cu` の作法を `sendrecv.cu`・`all_to_all.cu` も共有する)、コマンドラインに渡す NCCL のランク番号は GPU 選びには一切使わない。secondary 側のランク 8 は、存在しない「GPU 番号 8」ではなく必ずローカル GPU 0 に乗らなければならないからである。

2 種類のケースを動かす。

- **リング系** (`all_reduce` を 4 サイズ、`sendrecv`、`all_to_all`): 16 ランクを 1 本のリングか全対全でつなぐ。リングの 16 辺のうち 14 辺は同じホストの GPU 同士を NVLink でつなぎ、ホストの境界を跨ぐのは 2 辺だけの EFA なので、これらの busbw は NVLink と EFA が混ざった数字であり、単独ではホスト間ファブリックの数字にならない (512 MiB の `all_reduce` は 481-498 GB/s を測り、これはこのホストの EFA が送受信を合わせても出せる容量 (下記) すら上回る。NVLink 分を足さないと説明がつかない)。それでも残すのは、遅延支配から帯域支配までの本物のサイズ掃引であること、そして 16 ランクのホスト間 communicator としての最も単純な正しさの確認になるからである。
- **`run_pairs` 系** (`all_reduce-pairs`、`sendrecv-pairs`): 8 個の独立した 2-rank communicator で、primary の GPU `g` は secondary の GPU `g` とだけ組む。どのペアが動かすバイトも必ずホストの境界を跨ぐので、8 個の速度の合計はそのままホスト間の実測合計になり、インスタンス自身の EFA の数字と比べられる。

実測 (512 MiB、10 反復、`results/20261214T103044Z-6-nccl-2node/primary-log.txt`): `all_reduce-pairs` の 8 ペアはそれぞれ 46.3-46.8 GB/s (ばらつき 1% 未満) で、合計 **370.850 GB/s**。`sendrecv-pairs` の合計は **372.622 GB/s**。別の実行 (`results/20261214T105251Z-6-nccl-2node/`) でも誤差の範囲で再現 (370.481/372.370 GB/s)。

**正しい片方向の理論値は、AWS の公開ページによれば EFA 1 本あたり 400 Gbit/s (= 50 GB/s) であり、このページの前の版が使っていた 200 Gbit/s ではない。** p6-b200.48xlarge は 8 本の network card を持ち、各カードは EFA 側で最大 400 Gbit/s、同じカードの ENA 側では別に最大 200 Gbit/s をサポートする (EFA と ENA は同じ物理ハードウェアを共有するが上限が異なる): [EFA configuration for P6-B200 instances](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa-acc-inst-types.html) ("each network card supports up to 400 Gbps EFA bandwidth and 200 Gbps ENA bandwidth")、[P6 instance page](https://aws.amazon.com/ec2/instance-types/p6/) ("400 Gbps per GPU of EFAv4 networking ... 3.2 Tbps per P6-B200 instance")、[UltraClusters page](https://aws.amazon.com/ec2/ultraclusters/) ("up to 3.2 terabits per second of EFAv4 networking") で確認できる。`DescribeInstanceTypes` の `NetworkCards[].PeakBandwidthInGbps: 200.0` は同じカードの **ENA 側**の値であって EFA 側ではない。このページの前の版はこの ENA の値を EFA の理論値として比べ、「186% で説明がつかない」としていたが、比べる相手を取り違えていたので撤回する。

正しい EFA 1 本 50 GB/s (片方向) に対して: 単独ペア (`probe_rail`、下記) の実測 46.3-46.8 GB/s は**約 93%**。8 ペア合計 (370.850/372.622 GB/s) を EFA 8 本の片方向合計 (8 x 400 Gbit/s = 3,200 Gbit/s = 400 GB/s) と比べると **92.7%/93.2%**。どちらも実機として妥当な効率であり、異常な超過ではない。

`all_reduce.cu` は `busbw = bytes * 2*(nranks-1)/nranks / time` を計算しており、`nranks=2` では係数が `2*(2-1)/2 = 1` になるので、ここでの `busbw` はそのまま `bytes/time` であり、NCCL の設計では片方向のリンクのレートと直接比べるための量である (この部分は Fable 5.2 のレビューでソースを裏取りした結果そのまま正しく、だから比べる相手は全二重でなく片方向であるべき、という判断自体は変わらない)。

1 つの GPU の通信が Pod から見える 8 本の EFA のうち複数本に分散している (マルチレール) かどうかは、議論でなく実機で決着させた: `tests/eks/jobs/6-nccl-2node.yaml` の `probe_rail` が、host の sysfs を読み取り専用でマウントし (テスト 5 と同じ方法)、8 ペア同時ではなく 1 ペア (GPU 0 のみ) だけを単独で走らせて、ホストが持つ 8 本の EFA 全部のバイト数カウンタを前後で読む。実測 (`results/20261214T105251Z-6-nccl-2node/primary-log.txt`・`secondary-log.txt`): 両ホストとも、バイトが動いたのは 8 本中ちょうど 1 本 (`rdmap79s0`) だけで、残り 7 本は 0 だった。マルチレールはこの実機測定で否定された: 1 つの GPU の通信は 1 本の EFA に閉じている (single-rail)。

8 ペアの合計 (370-372 GB/s) についても一言: これは 8 本の独立したペアをほぼ同時に起動して測った値の単純な合計であり、8 本が実際に同時に動いていたことをバリアや時刻で確認してはいない (ここは未解決のまま)。1 ペアあたりの測定区間は約 11.5 ms x 10 反復 ≈ 116 ms と短く、全部を同じループで同時に起動しているので同時に動いていた可能性は高いが、独立に確認した証拠ではない。単独ペアの 46.5 GB/s・single-rail・約 93% という事実は、他のペアの有無によらず単独で成立する。16 ランクのリングで見えた 481-498 GB/s は、前述のとおり NVLink 分を含むので、上のどちらの数字とも比較できないままである。

なお、このテストは `NCCL_RMA_PLUGIN`・`NCCL_NET_PLUGIN`・`LD_LIBRARY_PATH` のどれも上書きしておらず、`NET/OFI Selected provider is efa` という行もインストーラ自身の aws-ofi-nccl が出す標準の行である (nccl-srdsim 自身の RMA プラグインはテスト 1 の `srdsim-proxy` control でのみロードされ、このテストでは一度もロードしていない)。つまりテスト 6 が検証しているのは実機 EFA とインストーラの標準 aws-ofi-nccl の組み合わせであり、nccl-srdsim 自身を 2 ノードで検証したものではない。

## テスト 7: NIXL で実機 2 台を跨ぐ

NIXL と `nixlbench` を LIBFABRIC バックエンドだけでビルドし (`tests/eks/Dockerfile`)、テスト 6 と同じ実機 2 台のあいだで GPU メモリ同士を動かす。環境変数は ergo の PD の KV 転送と同じ設定 (`FI_EFA_USE_DEVICE_RDMA=1`、`FI_EFA_ENABLE_SHM_TRANSFER=0`) を使う。結果表が実際に保存される PASS まで、以下の 4 回の実機の試行それぞれで、コードを読むだけでは分からない修正が 1 つずつ必要だった。

1. `nixlbench --num_initiator_dev 8 --num_target_dev 8` は既定の `--mode SG` だと `determineTotal()` が `total = num_initiator_dev + num_target_dev = 16` を計算し、ASIO ランタイムは `total == 2` しか受け付けないため "Invalid total 16" で落ちる。`--mode MG` (1 プロセスが複数デバイスを自分で扱う) ならこの経路を通らない (`benchmark/nixlbench/src/worker/worker.cpp` で確認)。
2. このホストの `/host/sys/class/infiniband/*/` は 10 エントリ (8 本の `rdmap*` に加えて 2 本の `ibp*`) を持つ。単純なアルファベット順の top-8 だと `ibp*` が先頭に来て、本来の `rdmap*` を 2 本取りこぼす。テスト 6・9・10 の `efa_snapshot` と同じ「実際に `hw_counters` を持つものだけ」フィルタで直した。
3. 最後の `wait_for ready-efa8` がほぼ毎回タイムアウトした。primary は自分の efa8 が終わった直後にやることが無く、`ready-efa8` を書くのと HTTP サーバを kill するのをほぼ同時に行うため、secondary 側の 1 秒粒度のポーリングが追いつかない。この最後の同期は不要であり (secondary 自身の `run_bench` の終了コードで十分)、削除した。
4. この修正のあとも、固定の `tail -40`/`-60` が efa8 の 16 レール分の後片付けログに押し出されて、結果表が保存される前に窓から外れていた。nixlbench 自身の表の見出し行 (`"Block Size (B)"`) から EOF まで出す方式に変えたところ、4 回のうち最後の試行でようやく表自体も保存できた。

512 MiB (536,870,912 バイト) での実測 (`results/20261214T121835Z-7-nixl-2node/{primary,secondary}-log.txt`):

| EFA 本数 | 帯域 (GB/s) | 片方向理論値との比 |
|---|---|---|
| 1 本 | 48.50 | 48.50/50 = 97.0% |
| 8 本 | 384.43 | 384.43/400 = 96.1% |

1 本の値はテスト 6 の単独ペア (46.3-46.8 GB/s) よりやや高く、8 本の値はテスト 6 の 8 ペア合計 (370.85-372.62 GB/s、92.7-93.2%) よりやや高い。別実装 (NIXL と NCCL) が別の種類の転送をしているので、どちらが優れているという主張はしない。数字は並べて記録するだけである。

## テスト 8: GIN の signal 要求の宣言と、EFA-GDA が実際にぶつかる失敗

`tests/gpu/gin_signal_order.cu` と `gin_get.cu` は `ginStrongSignalsRequired`・`ginVaSignalsRequired` をどちらも `true` と宣言していたが、どちらのカーネルのデータパスも weak な ready/free signal 以上のものを使っていない。この宣言こそが、テスト 1 の設定なしの実行で EFA-GDA が `gin_host.cc` 自身の早期チェックで即座に拒否されていた原因であり ("GIN strong signals are required, but the GIN plugin does not support them" → `ncclDevCommCreate` が失敗)、本当の能力不足ではなかった。両方の宣言を `false` に直して実機で再実行したところ (`tests/eks/jobs/8-gin-weak-only.yaml`、`results/20261214T115857Z-8-gin-weak-only/log.txt`、PASS)、この修正の効果が確認できた: その早期拒否はこの実行のログには出ていない。EFA-GDA (`NCCL_GIN_TYPE=5`) はその早期チェックを通り過ぎ、代わりに aws-ofi-nccl 自身の `createContext` の中まで到達したうえで、そこで失敗する。失敗の理由は別の無関係なもので、ログ自身が直接そう述べている: `gdaki_mmio_region: host_register_iomem failed (this mapping of the EFA doorbell BAR into the GPU address space requires the NVIDIA driver to be loaded with NVreg_RegistryDwords="PeerMappingOverride=1")`。`ncclDevCommCreate` 自体はどちらの場合も失敗する (どちらの失敗も同じ汎用の `ncclGinDevCommSetup` ラッパーを通って表に出る。後述)。変わったのは、その手前のどの理由で失敗するかである。このパラメータはノードのドライバロード時に決まるものであり、共有クラスタの Pod からは変更できない — このリポジトリのスコープ外で、クラスタ管理者の判断が要る。つまり「signal 要求の宣言の誤りを直せば EFA-GDA が通る」は誤りで、1 つの失敗を、このリポジトリ自身では解決できない別の本物の失敗に置き換えただけである。このテストでもう 1 つ見つけて直したのは、プラグイン側ではなくこのテスト自身のコードの分類ミスである: `gin_host.cc` の "DevComm setup failed" は、早期拒否のチェックとこの後者の無関係な `createContext` の失敗の両方が通る汎用のラッパーであり、このテストの以前の分類器はその区別を付けずに後者まで「拒否された」と誤って表示していた (このバグ自体は 5484cbf で修正済み)。

## テスト 9: nccl-srdsim 自身のプラグインで実機 2 台を跨ぐ

テスト 1〜8 のうち、nccl-srdsim 自身の RMA プラグインを少しでも動かしたのはテスト 1 の `srdsim-proxy` control の行だけで、しかも単一ノードに限られる。テスト 6 が動かしたのはインストーラ標準の aws-ofi-nccl を実機 2 台で、である。このテストより前には、nccl-srdsim 自身のプラグインをテスト 6 が確立したホスト間の境界を跨いで動かしたものは無かった。`tests/eks/jobs/9-srdsim-plugin-2node.yaml` はそれを行う。`NCCL_RMA_PLUGIN` を `/opt/srdsim-build/libnccl-rma-srdsim.so` に向け、8 個の独立したホスト間 GPU ペア (テスト 6 の `run_pairs` と同じ形) で `gin_signal_order`・`gin_get`・`probe_rail` 配下の単独ペアを動かす。信頼できる PASS に至るまで、実際に流して初めて分かった実機での修正が 3 回必要だった。

**最初の版の `all_reduce` ベースのチェックは、構造上そもそも検証できないことを検証したつもりになっていた。** `NCCL_RMA_PLUGIN` は、GIN のバックエンドが RMA の表を要求したときだけ NCCL が参照する別枠のプラグインスロットであり、普通の `ncclAllReduce` 呼び出しは `NCCL_GIN_TYPE` の値に関係なくこれを一切参照しない。最初の実行の `all_reduce-srdsim` の行は ~46 GB/s/ペア (テスト 6 のストック実装の基準の範囲 46.3-46.8 GB/s に収まる) を測りながら、一度も `[srdsim] device delivery` をログに出していなかった。この行は (ラベルを変えるのではなく) 丸ごと削除し、`probe_rail` は `all_reduce` から、プラグインのデータパスを実際に通る `gin_get` に差し替えた。

**同じ実行の PASS 条件は、正真正銘の成功を不合格にしていた。** ペアのログに `"NET/OFI Selected provider"` が出ていないことを条件にしていたが、これはこの行が出ればインストーラの aws-ofi-nccl がデータを運んだはずだという思い込みに基づく。あるペアのログは、この行が `RMA/Plugin: Successfully loaded`・`GIN: backend srdsim using 1 connections`・`[srdsim] device delivery`・`0 wrong elements` と同時に出ていることを示していた — NCCL 自身の bootstrap/制御プレーンは、GIN のデータパス自体が本当に別のプラグインを通っている場合でも、正当にインストーラの aws-ofi-nccl を使う。この条件は削除し、代わりに肯定的で完全一致の条件に置き換えた: 各ペアの重複排除済みの `GIN: backend` 行は、ちょうど `GIN: backend srdsim` でなければならない (他のバックエンドへの無言のフォールバックを排除する)。

**`gin_get.cu` 自身の teardown バリアが、実機 2 台には存在しない共有ファイルシステムを前提にしていた。** 各 rank は `<ID_FILE>.done.<rank>` というファイルを自分の id 交換ファイルの隣に書き、相手の `.done.<rank>` ファイルが同じパスに現れるのを待っていたが、これは両 rank の `ID_FILE` が同じ 1 つの inode を指すとき (テスト 1 の「1 ホストの 2 rank を別ホストだと言い聞かせる」構成のときだけ) しか機能しない。テスト 9 の本当に 2 ホストな実行では、各 rank の `ID_FILE` はハーネスがバイナリ起動前に一度だけ作ったローカルコピーであり、実行中に双方向で同期される仕組みは無いため、相手の done ファイルは一生見えない。実機で動かすと、これが直接示された: 各ペアの rank 0 と rank 1 はそれぞれ自分の正しい `"...0 wrong elements"` を独立に出していた (データ転送自体は問題無かった) あと、60 秒ハングしてから `"rank <相手> never finished"` で exit 3 していた。put+signal の設計が対称な `gin_signal_order.cu` にはこのバリア自体が無く、修正の必要も無かった。ファイルベースの待ち合わせは、同じコミュニケータ上の `ncclAllReduce` (int32 1 個) 1 回に置き換えた — これは構造上トポロジーに依存しないので、2 つの rank が同じ Pod にいても実機 2 台にいても同じように動く。

この修正 (commit `d652ce9`) を採用する前のレビューで、修正自体の失敗経路が未検証かつおそらく誤りであることが分かった: `ncclAllReduce` は enqueue するだけなので、本当にハングした相手がいる場合、実際にブロックする呼び出し (直後の `cudaStreamSynchronize`) の方が固まり、`ncclAllReduce` 自体がエラーを返すわけではない。しかも監視スレッドがタイムアウト時に呼ぶ `ncclCommAbort(comm)` のあと、本体スレッドはそのまま中断済みの communicator に対して `ncclDevCommDestroy(comm, ...)` を呼ぶ経路に入ってしまう — これは未定義動作であり、古いファイルベースの待ち合わせとこの置き換え自身のコメントがどちらも約束していた「決定的に exit 3 で落ちる」にはならない。監視スレッドは、タイムアウト時に `std::fprintf` と `std::_Exit(3)` を直接呼ぶ形に書き直し、`ncclCommAbort` もその後のチェックも無くして、古い待ち合わせとまったく同じ決定的・有界な振る舞いに合わせることを狙った。`volatile bool barrier_done` (データ競合) も `std::atomic<bool>` に変えた。再ビルドして実機で再実行 (commit `5fd5ac8`): 監視スレッド自身の失敗経路はこの修正後もまだ一度も実際には踏まれていない (どの実行もタイムアウト内に正常終了している) が、全部の PASS が依存している正常系の方は、直したコードのまま実機で最初から最後まで再検証できた。

最終的に確定した結果は、3 回目の実行 (`results/20261214T124907Z-9-srdsim-plugin-2node/`、image tag `d652ce9`) と 4 回目の実行 (`results/20261214T134638Z-9-srdsim-plugin-2node/`、image tag `5fd5ac8`、上記の watchdog 修正後) のどちらも同じである: **両側・両回とも `VERDICT ... PASS`。** `gin_signal_order`・`gin_get` はどちらも両側 8 ペア全部が exit 0。`probe_rail` は両側ともちょうど 1 本の EFA デバイス (`rdmap79s0`) がちょうど 21,312 バイトだけ動いたことを示す (テスト 6 の `probe_rail` と同じ single-rail の確認を、今回はインストーラ標準の aws-ofi-nccl ではなく nccl-srdsim 自身のプラグインが GIN のデータパスにいる状態で行ったもの)。これでテスト 6 の末尾が名指ししていた穴が埋まった: インストーラ標準の aws-ofi-nccl だけでなく、nccl-srdsim 自身のプラグインについても、実機 2 台をまたぐ結果が揃った。

3 回目と 4 回目のあいだの再ビルドから、もう 1 つ作業手順上の教訓がある: クラスタ内 BuildKit のビルドが、この変更とは無関係な外部の SourceForge からのダウンロード (`asio-1.38.2.tar.gz`) で数分間固まり、その固まった Job を消して再ビルドしたところ、今度は完了した Job が `run.sh` の 10 秒ごとのポーリングが `Complete` 条件を観測する前に、共有クラスタ自身の housekeeping によって消されてしまった — ビルド自体はすでに成功して push 済みだったにもかかわらず、`run.sh` は存在しなくなった Job を自分のタイムアウトまでずっとポーリングし続けた。`run.sh` のポーリングループは「Job が消えた」と「Job がまだ動いている」をいま区別していない。これは実在する頑健性の穴だが、今回はこのテスト自体の結果を妨げなかった (push された image は ECR に対して直接確認した) ので、直さずにここに記録するだけにとどめる。

## テスト 10: テスト 6 のベースラインに対する NCCL チューニング

テスト 6 のホスト間ペア (片方向、EFA 1 本あたり公称 400 Gbit/s の約 93%) を既知の良好なベースラインとして、`tests/eks/jobs/10-nccl-tuning-2node.yaml` は `NCCL_PROTO`・`OFI_NCCL_PROTOCOL`・チャンネル数を 1 つずつ変え、再測定した 2 回のベースライン行と比較する。aws-ofi-nccl には `platform-aws.cpp` に、バイト配送順序の理由で EFA 上の `NCCL_PROTO` を `Simple` に上書きする分岐があるが、`insert_envvar(..., overwrite=false)` (`include/nccl_ofi_environ.h`) はユーザーがすでに設定した値を上書きしない。以下の比較を信用する前に、このソース自体を確認済みである。

実測 (512 MiB、10 反復、`results/20261214T125213Z-10-nccl-tuning-2node/`、image tag `d652ce9`、初回・修正不要で一発 PASS)、primary 側の busbw:

| 行 | 設定 | busbw (GB/s) | baseline-1 比 |
|---|---|---|---|
| baseline-1 | (既定) | 46.160 | — |
| proto-ll128 | `NCCL_PROTO=LL128` | 31.150 | -32.5% |
| proto-simple | `NCCL_PROTO=Simple` | 46.389 | +0.5% |
| ofi-sendrecv | `OFI_NCCL_PROTOCOL=SENDRECV` | 31.568 | -31.6% |
| ofi-rdma | `OFI_NCCL_PROTOCOL=RDMA` | 46.356 | +0.4% |
| channels-1 | `NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1` | 19.230 | -58.3% |
| channels-8 | `NCCL_MIN_NCHANNELS=8 NCCL_MAX_NCHANNELS=8` | 46.529 | +0.8% |
| baseline-2 | (既定、再掲) | 46.409 | +0.5% |

`OFI_NCCL_PROTOCOL` の行だけは、設定が実際に効いたことをログの行が直接裏付ける: `ofi-sendrecv` だけが `Using transport protocol SENDRECV (user set)` を示し (他の行は全部 `RDMA`、`ofi-rdma` も `(user set)`、残りは `(platform set)`)。`NCCL_PROTO` とチャンネル数の行には、`NCCL_DEBUG=INFO` でこれに相当する裏付けの行が無く、busbw の数字そのものしか証拠が無い。`proto-ll128` の busbw が明確に悪いことは、aws-ofi-nccl の `NCCL_PROTO=Simple` 上書きがユーザーの `LL128` の選択を無言で握りつぶしていない (握りつぶされていれば悪化せずベースラインと同じ数字になっていたはずである) という見方と整合するが、これはログで裏付けた確認ではなく数字からの推測である。

**試した 3 種類のノブのうち、はっきり再現性のある改善を示したものは無かった。** `proto-simple` と `ofi-rdma` は baseline-1/baseline-2 自身の実行間のばらつき (0.54%) の範囲に収まった (どちらも既定がすでに選んでいる設定を選び直すだけなので、これは想定通りである)。`channels-8` は両方のベースラインよりわずかに高く測れた (+0.8%/+0.26%) が、その差はベースライン同士のばらつきそのものと同じ程度の大きさで、しかも測定はそれぞれ 1 回ずつしかなく、ノイズでなく本物の改善と呼ぶには足りない。`proto-ll128`・`ofi-sendrecv`・`channels-1` は明確に悪化した (-32.5%、-31.6%、-58.3%)。これはテスト 6 自身の結果が示していた予想と整合する: リンクがすでに公称の片方向上限の約 93% で動いている以上、この種のソフトウェア側のノブに残された余地は乏しい。このテストから採用を勧めるチューニングは無い。`channels-8` を本物の改善と呼べるかどうかは、繰り返し測定しない限り判断できない。

## テスト 12: 動いている NCCL のジョブが読み込んだライブラリが、installer のものとバイト単位で同じか

ここまでのテストはどれも、イメージの EFA installer が `/opt/amazon` に入れた libfabric と aws-ofi-nccl の上で NCCL が動いている、という前提に立っている。この前提を確かめるものは無く、このイメージでは気付かないうちに崩れやすい。

- イメージには、上流のソースから組んだ 2 つ目の libfabric が `/opt/srdsim-libfabric` にある。installer の aws-ofi-nccl には RPATH が無いので、`LD_LIBRARY_PATH` の 1 項目で 2 つが入れ替わる (テスト 5 はわざとそうしている)。
- NCCL はネットプラグインを dlopen で読むので、テストの実行ファイルに `ldd` をかけてもプラグインは出てこない。
- ディスク上のファイルの hash が正しくても、プロセスが実際にマップしたものについては何も言えない。

`tests/eks/jobs/12-c5-loaded-identity.yaml` は、読み込まれた側を直接確かめる。これは GPU のリリース時の確認 (C5) の最初の段階である。GPU のホストでプラグインの `init()` より先に動くものは、どのバイナリが読み込まれたかの上に乗っている。

**期待する側は、イメージから取らない。**

- `run2.sh` が、チェックアウトの `versions.env` にある installer の版と sha256 をマニフェストに埋め込む。イメージ自身の `versions.env` が別のものを固定していれば、その側は失敗する。
- 各側はその tarball を取ってきて sha256 を確かめ、中の Ubuntu 24.04 用の `.deb` を 1 つずつ別々に `dpkg-deb -x` で展開し (install スクリプトは動かさない)、`*.so*` という名前のファイルを全部 hash する。そのため GPU の Pod から `efa-installer.amazonaws.com` への外向きの HTTPS が要る。無いとテストは `IDENTITY FAIL could not download installer` で止まる。また Pod は EFA のメモリ登録のために `IPC_LOCK` の capability を足す。これは Pod Security の `baseline` でも `restricted` でも拒否されるので、namespace は `privileged` を強制するか、何も強制しない設定でなければならない。
- installer には aws-ofi-nccl のビルドが 2 つ入っており、2 つの deb が `libnccl-net-ofi.so` と `libnccl-tuner-ofi.so` を違う中身で入れる。こういうパスは、イメージに実際に入っている (`dpkg` が示す) パッケージと版の deb を基準に判定する。一致する deb が無ければ失敗とする。表そのものの digest を両側で表示する。

**読み込まれた側は、動いているランクから読む。**

- `all_reduce` を両ホストにまたがる 16 ランクで動かす。
- 各ランクが生きている間、見張りが `/proc/<pid>/maps` を 0.2 秒ごとに読み、対象のオブジェクトが初めて現れた時点でそれを hash する。比べるのは、プロセスが終わった後にそのパスにあるものではなく、生きているプロセスがマップしているファイルの中身である。
- 見張りは全スナップショットの和集合を残し、NCCL が `Init COMPLETE` を出した後のスナップショットがあるかを記録する。後から確かめられるよう、1 つのスナップショットにあるファイルのパスを全部残し、ランク 0 の分を `MAPPED` の行として出す。

**ランクが合格する条件**は、次の 4 つが全部成り立つこと。

- 初期化後のスナップショットがある。
- libfabric・ネットプラグイン・`libefa`・`libibverbs` を、ちょうど 1 つずつマップしている。
- `/opt/srdsim-libfabric` の下のものを 1 つもマップしておらず、削除済みのファイルからのものも無い。
- installer がそのパスに入れるもの、`libfabric*`・`libnccl-net*`・`libibverbs*`・`libefa*`・`librdmacm*` という名前のもの、`/opt/amazon` の下にあるものは、どれも表にあり sha256 が一致する。これで `libefa` だけでなく、`libibverbs` が読み込む rdma-core の他のプロバイダも対象になる。

primary はそのあと 8 つの対照を流す。どれも、決まった理由で落ちなければならない。

| 対照 | 何を変えるか | 必要な失敗 |
|---|---|---|
| hash | ランク 0 の実際のオブジェクトを、libfabric の hash を書き換えた表と比べる | `installer ships <hash>` |
| count | ランク 0 の実際のオブジェクトに、もう一方の libfabric を足す | `2 libfabric objects mapped` |
| deleted | ランク 0 の実際のオブジェクトで、libfabric を削除済みのファイルにする | `mapped from a deleted file` |
| noinit | ランク 0 の実際のオブジェクトから、初期化後のスナップショットを外す | `no maps snapshot after Init COMPLETE` |
| nolibefa | ランク 0 の実際のオブジェクトから `libefa` を外す | `0 libefa.so objects mapped` |
| parse | パスに空白を含み ` (deleted)` で終わる maps の行 | 1 つのパスとして読み、削除済みとする |
| swap | `LD_LIBRARY_PATH` の先頭に `/opt/srdsim-libfabric/lib` を置いて、2 ランクを実際に動かす | その libfabric が `not shipped by the installer` |
| plugin | `NCCL_NET_PLUGIN` に本物のプラグインの複製を指定して、2 ランクを実際に動かす | 複製が `not shipped by the installer` |

実際に動かす対照で、差し替えたものが一度もマップされなかった場合は「判定不能」とし、これも失敗にする。

**p6-b200 の 2 台、installer 1.52.0 での結果**は、両側とも合格で、8 つの対照はどれも自分の理由で落ちた。

- 表は 32 個の deb にある 243 のパスで、digest は両側で同じだった。2 つのビルドがある aws-ofi-nccl のパスは、イメージに入っている `libnccl-ofi 1.23.0-1` を基準にした。
- 16 ランクのそれぞれが対象のオブジェクトを 21 個マップしており、どれも installer と同じ sha256 だった。主なものは次の 4 つである。

| オブジェクト | パッケージ |
|---|---|
| `/opt/amazon/efa/lib/libfabric.so.1.33.0` | `libfabric1-aws_2.7.0amzn4.0` |
| `/opt/amazon/ofi-nccl/lib/libnccl-net.so` | `libnccl-ofi_1.23.0-1` |
| `/usr/lib/x86_64-linux-gnu/libefa.so.1.7.65.0` | `ibverbs-providers_65.0-1` |
| `/usr/lib/x86_64-linux-gnu/libibverbs.so.1.18.65.0` | `libibverbs1_65.0-1` |

- 残りは、`libibverbs` が起動時に読み込む rdma-core の他のプロバイダ (`libmlx5`・`libmlx4`・`libhns`・`libmana`・`libionic` と `libibverbs/*-rdmav65.so`) で、どれも `ibverbs-providers_65.0-1` のものである。
- swap の対照から、検索パスを変えると本当にもう一方の libfabric が読み込まれることが分かった。このテストが守るのは、まさにこの場合である。
- NCCL のチャンネルの行は 512 行すべてが `via NET/Libfabric/<n>/GDRDMA` だった。これは記録するだけで判定には使わない。ホスト間のチャンネルに GDRDMA を必須にするのは、C5 の次の段階である。

**それより前の 3 回は失敗したが、どれも確認の側が安全な方 (失敗) に倒れた。**

- 最初は、installer のディレクトリの一番上にある deb だけを表に入れていた。rdma-core の deb は下のディレクトリにあるので、全ランクが `libefa` と `libibverbs` を「出荷されていない」と報告した。
- 次は、ランクごとに `timeout(1)` で包んだため、`$!` が timeout のプロセスの pid になった。見張りはライブラリを 1 つもマップしていないプロセスの maps を読むことになり、全ランクが「対象のオブジェクトが 1 つもマップされなかった」と報告した。今は、600 秒で止める見張り番をランクごとに付けている。
- 重複の確認が本当に hash を比べるようになると、上に書いた aws-ofi-nccl の 2 つのビルドが見つかり、入っているパッケージを基準にするまで失敗した。

**これで分からないこと**

- このノードのライブラリが、本番のイメージと同じかどうか。本番のイメージに届くようになってから、別に確かめる。
- 上の対象に入らないオブジェクト (NCCL 本体、CUDA) について。
- 0.2 秒の間隔より短くだけマップされたもの、またはランクの最後のスナップショットより後に読み込まれたもの。
- hash したバイトが、どの場合もマップされたものと同じであること。hash は、プロセスが生きている間に `/proc/<pid>/root` からそのパスを開き直して読むので、その瞬間にそのパスのファイルを差し替えられると見抜けない。
- 256 MiB の `all_reduce` 1 回を超えて、中身が正しく動くかどうか。

maps の inode は記録するが、`stat` とは比べない。overlayfs では同じファイルでも別の inode が見えるからである。
