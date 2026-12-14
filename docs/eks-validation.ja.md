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

`tests/eks/run.sh` は Job を適用して終わりを待ち、ログと Pod の説明とイベントを `eks-results/<時刻>-<名前>/` に残し、Job を消して、判定どおりの終了コードで終わる。`tests/eks/run.sh render 名前` は適用せずにマニフェストを表示する。`tests/eks/run2.sh` は primary と secondary の両方について同じことをし、`primary-*`・`secondary-*` のファイルを並べて残す。判定に使うのは、Kubernetes 上のリソース名 (`srdsim-` が付く) ではなく、各 Pod 自身が出す `VERDICT <名前>-primary|secondary` の行である。

`GPU_TAINT` は GPU ノードに付いた `NoSchedule` の taint のキーで、どの Job もこれと `workload`・`capacity-reservation` (全部 `operator: Exists`。共有プールの capacity reservation と workload の taint は、このテストが知らなくてよい値を持つため) を許容する。distai-platform の capacity pool が付けるのは `nvidia.com/gpu` (`accelerator.taint`) だけなので、そのプラットフォームでは残り 2 つの toleration は単に使われない。`distai.dev/startup-not-ready` のようなノードの準備待ちの taint は許容しない。ノードの準備ができるまで待つ。`NODE_NAMES` は、各 Job の `nodeAffinity` が縛る `kubernetes.io/hostname` のカンマ区切りの必須リストである。同じインスタンスタイプのノードがほかのテナントにもある共有プールでは、instance-type だけでは安全なノード選択にならない。テスト 4 は何も要求しないので、新しいノードで最初に動かすと、ノードがほかの仕事で埋まっていてもイメージをそこへ取ってこられる。

| # | Job | GPU | EFA | 時間 | PASS の条件 |
|---|---|---|---|---|---|
| 4 | `4-topology` | 0 | 0 | 2 分 (とイメージの取得) | GPU と EFA デバイスが NUMA ノードつきで見つかり、`tools/hwloc_xml.py` が結果を同じ EFA の数で読み戻せる |
| 3 | `3-fi-beside-efa` | 0 | 1 | 2 分 | `test_fi_beside_efa` が通る: 名指ししないと `efa` に答えるのはデバイスだけでメッセージを運び、名指しするとプロバイダだけが答える。終わったあともデバイスが同じドメインを返す |
| 1 | `1-gin-backend` | 2 | 1 | 10 分 | `NCCL_GIN_TYPE` を設定せずに、インストーラの部品の上で `gin_signal_order` が誤った要素 0 で終わり、NCCL のログに使ったバックエンドが出る (`DEFAULT_BACKEND` として表示)。`NCCL_GIN_TYPE=2` (proxy) と `5` (EFA-GDA)、および nccl-srdsim 自身のプラグインを通す 1 回の結果は記録するだけで判定しない |
| 2 | `2-gpu-recipe` | 1 | 0 | 15 分 | `tests/gpu/recipe.sh 3 5` が 0 で終わる。つまり両方の GPU テストのすべての配達モードが求められる結果を出した |
| 5 | `5-provider-vs-device` | 2 | 1 | 10 分 | 8 MiB の `all_reduce` がどの行でも誤った要素 0。デバイスの行はデバイスのバイト数カウンタを反復回数 x 8 MiB 以上動かし、プロバイダの行は 1 バイトも動かさない。読めるバイト数カウンタが無ければ `UNMEASURED` で失敗 |
| 6 | `6-nccl-2node` | 8+8 | 8+8 | 15 分 (`run2.sh`、実機 2 台) | `all_reduce`・`sendrecv`・`all_to_all` (16 ランクのリング、両ホスト) と、`run_pairs` の 8 個の独立した 2-rank communicator のすべてのランクが誤った要素 0 で終わり、全ランクが `NET/OFI` を通り、両ホストの Job が完了する |

## テスト 1: どの GIN バックエンドか

nccl-srdsim の RMA プラグインが受け持つのは NCCL の GIN の proxy バックエンド (`NCCL_GIN_TYPE=2`) である。GPU が NIC を直接動かすデバイス側のバックエンド (GDAKI の `3`、EFA-GDA の `5`) はプラグインを通らない。NCCL 自身の番号 (`nccl_device/core.h`) では `2` が proxy、`3` が GDAKI、`5` が EFA-GDA である。aws-ofi-nccl 1.23.0 は EFA-GDA の GIN の表 (`ncclGinPlugin_v15`) と、NCCL の proxy 用の RMA の表 (`ncclRmaPlugin_v14` から `_v16`) を出している。NCCL は外部の proxy の GIN プラグインを使わず、RMA の表の上の自前の proxy を使う。だからソースから見た予想は、デバイスが対応していれば設定なしの実行は EFA-GDA を使う、である。Job はそれを実測する。

aws-ofi-nccl の GIN も NCCL のソケットの RMA も GDRCopy を使うので、Pod には `/dev/gdrdrv` が渡っていなければならない。ノードが `gdrdrv` モジュールを読み込み、NVIDIA の device plugin が GPU のコンテナにその装置を渡す (`gdrcopyEnabled` の設定) ことが要る。Job は実行の前に両方を出し、NCCL が GDRCopy を開けなかったときは `CAUSE` の行を出す。GDRCopy が無いと GIN のバックエンドは 1 つも立たず、この問いには答えが出ない。

使うのはインストーラが入れたものだけである。NCCL は `ld.so.conf` を通して `/opt/amazon/ofi-nccl/lib` の `libnccl-net.so` を見つけ、そのライブラリが GIN と RMA の表を持つ。`NCCL_RMA_PLUGIN` は設定しない。

## テスト 4: 機械の配置

`tools/capture_profile.py` は sysfs (すべての PCI デバイス、その NUMA ノード、上にあるブリッジ) を読み、`profiles/g7.48xlarge.toml` と同じ形式でプロファイルの `[[device]]` を書く。Job はそれを `BEGIN PROFILE` と `END PROFILE` のあいだに出す。これを `profiles/p6-b200.48xlarge.toml` に足し、同じ実行の `lspci -tv` を先頭のコメントに入れる。`[expect.nixl]` の表はそのあとで、取った配置に `ci/nixl_topology.sh` を流した結果を、実機の NIXL が使うと報告した EFA デバイスと突き合わせて作る。

## テスト 5: この機械でプロバイダにかかる費用

2 枚の GPU に 2 ランクを置き、それぞれに別の `NCCL_HOSTID` を与えて、NCCL に aws-ofi-nccl を `OFI_NCCL_PROTOCOL=RDMA` で使わせる。`tests/gpu/all_reduce.cu` が `all_reduce` を 1 回ずつ時間を測り、要素を全部確かめる。Job は各行の前後で、Pod に割り当てられた 1 つの EFA デバイスのバイト数カウンタを読むので、どの経路がデータを運んだかを測って決められる。デバイスの行はカウンタを動かさなければならず、プロバイダの行は何も動かしてはならない。カウンタは、読み取り専用で `/host/sys` にマウントしたホストの sysfs から読む。Pod 自身の `/sys` は Pod のネットワーク名前空間のもので、そこではカーネルが RDMA デバイスを `hw_counters` 無しで見せるからである。読めるバイト数カウンタが無いときは、カウンタを 0 と読まずに `UNMEASURED` と出して失敗にする。また、どの行もネットワークのプラグイン (`NET/Libfabric`) を通っていなければならないので、NCCL のソケットの経路に落ちた行は、プロバイダの行として通らずに失敗する。ホストのパスを使うので、Pod Security の baseline を強制しない名前空間が要る。行の組み方は docs/libfabric-provider.ja.md の p5en.48xlarge の測定と同じで、そこではデバイスが 0.83 ms、既定のプロバイダが 4.1 秒、1 MiB のチャンクで 6.5 ms だった。

## テスト 6: 実機 2 台を EFA で跨ぐ

16 ランク、1 ホストあたり GPU 8 枚・EFA 8 本で、1 つの NCCL communicator が 2 台のホストに跨る (primary がランク 0-7、secondary がランク 8-15)。unique id の受け渡しは、単一ノードのテストが同じ Pod 内のランク間でやっているのと同じ方法 (`tests/gpu/common.h` の `exchange_id`) だが、2 つの Pod の間には共有ファイルシステムが無いので、書き込み先のファイルを Service の後ろに立てた素の `python3 -m http.server` で配る。どのランクもプロセスから見えるローカルの GPU 0 であり (`CUDA_VISIBLE_DEVICES` が実際の GPU を選ぶ、`all_reduce.cu` の作法を `sendrecv.cu`・`all_to_all.cu` も共有する)、コマンドラインに渡す NCCL のランク番号は GPU 選びには一切使わない。secondary 側のランク 8 は、存在しない「GPU 番号 8」ではなく必ずローカル GPU 0 に乗らなければならないからである。

2 種類のケースを動かす。

- **リング系** (`all_reduce` を 4 サイズ、`sendrecv`、`all_to_all`): 16 ランクを 1 本のリングか全対全でつなぐ。リングの 16 辺のうち 14 辺は同じホストの GPU 同士を NVLink でつなぎ、ホストの境界を跨ぐのは 2 辺だけの EFA なので、これらの busbw は NVLink と EFA が混ざった数字であり、単独ではホスト間ファブリックの数字にならない (512 MiB の `all_reduce` は 481-498 GB/s を測り、これはこのホストの EFA が送受信を合わせても出せる容量 (下記) すら上回る。NVLink 分を足さないと説明がつかない)。それでも残すのは、遅延支配から帯域支配までの本物のサイズ掃引であること、そして 16 ランクのホスト間 communicator としての最も単純な正しさの確認になるからである。
- **`run_pairs` 系** (`all_reduce-pairs`、`sendrecv-pairs`): 8 個の独立した 2-rank communicator で、primary の GPU `g` は secondary の GPU `g` とだけ組む。どのペアが動かすバイトも必ずホストの境界を跨ぐので、8 個の速度の合計はそのままホスト間の実測合計になり、インスタンス自身の EFA の数字と比べられる。

実測 (512 MiB、10 反復、`results/20261214T103044Z-6-nccl-2node/primary-log.txt`): `all_reduce-pairs` の 8 ペアはそれぞれ 46.3-46.8 GB/s (ばらつき 1% 未満。1 本の EFA を複数ペアが奪い合っていないことを示す) で、合計 **370.850 GB/s**。`sendrecv-pairs` の合計は **372.622 GB/s**。

p6-b200.48xlarge の EFA の容量は、`DescribeInstanceTypes` によれば 1 本 200 Gbit/s x 8 本 = **1 ホストあたり片方向合計 200 GB/s**。370 GB/s 超という実測はこれを超えて見えるが、矛盾ではない。`all_reduce` も `sendrecv` も、どちらのランクも同じ瞬間に送信と受信の両方を行う通信であり、比べるべきは片方向ではなく全二重の合計容量で、それはまさに `DescribeInstanceTypes` の `NetworkPerformance: "3200 Gigabit"` という欄そのものである (8 本 x (送信 200 Gbit/s + 受信 200 Gbit/s) = 3200 Gbit/s = **1 ホストあたり全二重合計 400 GB/s**)。この値に対しては、実測の合計は 370.850/400 = 92.7%、372.622/400 = 93.2% の効率であり、1 本あたり 46.3-46.8 GB/s も 1 本の全二重理論値 50 GB/s (=400/8) の 92-94% にあたる。どの段でもほぼ同じ効率で説明がつき、未確認の「マルチレール」(1 枚の GPU の通信が複数の物理 EFA に分かれる仕組み) を持ち出す必要が無い。16 ランクのリングで見えた 481-498 GB/s (片方向 200 GB/s はもちろん、全二重合計 400 GB/s にも迫る数字) も、前述のとおり NVLink 分を含むからで、同じく矛盾しない。ユーザーが当初見積もっていた「3.2 Tbps」は、構造 (8 本分の全二重合計) はそのとおりだったが、単位が 1 桁違っていた: `NetworkPerformance` 欄の値をそのまま Gbit/s として読めば 3.2 Tbit/s になり、そこからさらに 10 倍する必要は無かった。

まとめると、一方向だけのバルク転送と比べるときは 1 ホストあたり 200 GB/s、`all_reduce`・`sendrecv` のように双方向を同時に使う collective と比べるときは 1 ホストあたり 400 GB/s (全二重合計) が正しい理論値である。
