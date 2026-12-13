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

クラスタの中で rootless BuildKit を使う場合は、HTTPS で取れるリポジトリの `.tar.gz` から作る。サービスアカウントは ECR のリポジトリへ push できなければならない。

```bash
export NAMESPACE=srdsim REPOSITORY=111122223333.dkr.ecr.us-east-1.amazonaws.com/nccl-srdsim TAG=p6-b200
export BUILDER_SA=srdsim-builder
export CONTEXT_URL=https://github.com/littlemex/nccl-srdsim/archive/$(git rev-parse HEAD).tar.gz
tests/eks/run.sh build
```

push していないコミットなら、`git archive --format=tar.gz --prefix=nccl-srdsim/ HEAD` を S3 に置き、その presigned URL を `CONTEXT_URL` にすればよい。キャッシュの無いビルドは 36 vCPU の機械で 4 分ほどで、大半はパッケージの取得である。

## 動かす

```bash
export NAMESPACE=srdsim IMAGE=111122223333.dkr.ecr.us-east-1.amazonaws.com/nccl-srdsim:p6-b200
export INSTANCE_TYPE=p6-b200.48xlarge GPU_TAINT=nvidia.com/gpu
tests/eks/run.sh 4-topology
tests/eks/run.sh 3-fi-beside-efa
tests/eks/run.sh 1-gin-backend
tests/eks/run.sh 2-gpu-recipe
tests/eks/run.sh 5-provider-vs-device
```

`tests/eks/run.sh` は Job を適用して終わりを待ち、ログと Pod の説明とイベントを `eks-results/<時刻>-<名前>/` に残し、Job を消して、判定どおりの終了コードで終わる。`tests/eks/run.sh render 名前` は適用せずにマニフェストを表示する。

`GPU_TAINT` は GPU ノードに付いた `NoSchedule` の taint のキーで、どの Job もこれを許容する。distai-platform の capacity pool が付けるのは `nvidia.com/gpu` (`accelerator.taint`) である。`distai.dev/startup-not-ready` のようなノードの準備待ちの taint は許容しない。ノードの準備ができるまで待つ。テスト 4 は何も要求しないので、新しいノードで最初に動かすと、ノードがほかの仕事で埋まっていてもイメージをそこへ取ってこられる。

| # | Job | GPU | EFA | 時間 | PASS の条件 |
|---|---|---|---|---|---|
| 4 | `4-topology` | 0 | 0 | 2 分 (とイメージの取得) | GPU と EFA デバイスが NUMA ノードつきで見つかり、`tools/hwloc_xml.py` が結果を同じ EFA の数で読み戻せる |
| 3 | `3-fi-beside-efa` | 0 | 1 | 2 分 | `test_fi_beside_efa` が通る: 名指ししないと `efa` に答えるのはデバイスだけでメッセージを運び、名指しするとプロバイダだけが答える。終わったあともデバイスが同じドメインを返す |
| 1 | `1-gin-backend` | 2 | 1 | 10 分 | `NCCL_GIN_TYPE` を設定せずに、インストーラの部品の上で `gin_signal_order` が誤った要素 0 で終わり、NCCL のログに使ったバックエンドが出る (`DEFAULT_BACKEND` として表示)。`NCCL_GIN_TYPE=2` (proxy) と `5` (EFA-GDA)、および nccl-srdsim 自身のプラグインを通す 1 回の結果は記録するだけで判定しない |
| 2 | `2-gpu-recipe` | 1 | 0 | 15 分 | `tests/gpu/recipe.sh 3 5` が 0 で終わる。つまり両方の GPU テストのすべての配達モードが求められる結果を出した |
| 5 | `5-provider-vs-device` | 2 | 1 | 10 分 | 8 MiB の `all_reduce` がどの行でも誤った要素 0。デバイスの行はデバイスのバイト数カウンタを反復回数 x 8 MiB 以上動かし、プロバイダの行は 1 バイトも動かさない。読めるバイト数カウンタが無ければ `UNMEASURED` で失敗 |

## テスト 1: どの GIN バックエンドか

nccl-srdsim の RMA プラグインが受け持つのは NCCL の GIN の proxy バックエンド (`NCCL_GIN_TYPE=2`) である。GPU が NIC を直接動かすデバイス側のバックエンド (GDAKI の `3`、EFA-GDA の `5`) はプラグインを通らない。NCCL 自身の番号 (`nccl_device/core.h`) では `2` が proxy、`3` が GDAKI、`5` が EFA-GDA である。aws-ofi-nccl 1.23.0 は EFA-GDA の GIN の表 (`ncclGinPlugin_v15`) と、NCCL の proxy 用の RMA の表 (`ncclRmaPlugin_v14` から `_v16`) を出している。NCCL は外部の proxy の GIN プラグインを使わず、RMA の表の上の自前の proxy を使う。だからソースから見た予想は、デバイスが対応していれば設定なしの実行は EFA-GDA を使う、である。Job はそれを実測する。

aws-ofi-nccl の GIN も NCCL のソケットの RMA も GDRCopy を使うので、Pod には `/dev/gdrdrv` が渡っていなければならない。ノードが `gdrdrv` モジュールを読み込み、NVIDIA の device plugin が GPU のコンテナにその装置を渡す (`gdrcopyEnabled` の設定) ことが要る。Job は実行の前に両方を出し、NCCL が GDRCopy を開けなかったときは `CAUSE` の行を出す。GDRCopy が無いと GIN のバックエンドは 1 つも立たず、この問いには答えが出ない。

使うのはインストーラが入れたものだけである。NCCL は `ld.so.conf` を通して `/opt/amazon/ofi-nccl/lib` の `libnccl-net.so` を見つけ、そのライブラリが GIN と RMA の表を持つ。`NCCL_RMA_PLUGIN` は設定しない。

## テスト 4: 機械の配置

`tools/capture_profile.py` は sysfs (すべての PCI デバイス、その NUMA ノード、上にあるブリッジ) を読み、`profiles/g7.48xlarge.toml` と同じ形式でプロファイルの `[[device]]` を書く。Job はそれを `BEGIN PROFILE` と `END PROFILE` のあいだに出す。これを `profiles/p6-b200.48xlarge.toml` に足し、同じ実行の `lspci -tv` を先頭のコメントに入れる。`[expect.nixl]` の表はそのあとで、取った配置に `ci/nixl_topology.sh` を流した結果を、実機の NIXL が使うと報告した EFA デバイスと突き合わせて作る。

## テスト 5: この機械でプロバイダにかかる費用

2 枚の GPU に 2 ランクを置き、それぞれに別の `NCCL_HOSTID` を与えて、NCCL に aws-ofi-nccl を `OFI_NCCL_PROTOCOL=RDMA` で使わせる。`tests/gpu/all_reduce.cu` が `all_reduce` を 1 回ずつ時間を測り、要素を全部確かめる。Job は各行の前後で、Pod に割り当てられた 1 つの EFA デバイスのバイト数カウンタを読むので、どの経路がデータを運んだかを測って決められる。デバイスの行はカウンタを動かさなければならず、プロバイダの行は何も動かしてはならない。カウンタは、読み取り専用で `/host/sys` にマウントしたホストの sysfs から読む。Pod 自身の `/sys` は Pod のネットワーク名前空間のもので、そこではカーネルが RDMA デバイスを `hw_counters` 無しで見せるからである。読めるバイト数カウンタが無いときは、カウンタを 0 と読まずに `UNMEASURED` と出して失敗にする。また、どの行もネットワークのプラグイン (`NET/Libfabric`) を通っていなければならないので、NCCL のソケットの経路に落ちた行は、プロバイダの行として通らずに失敗する。ホストのパスを使うので、Pod Security の baseline を強制しない名前空間が要る。行の組み方は docs/libfabric-provider.ja.md の p5en.48xlarge の測定と同じで、そこではデバイスが 0.83 ms、既定のプロバイダが 4.1 秒、1 MiB のチャンクで 6.5 ms だった。
