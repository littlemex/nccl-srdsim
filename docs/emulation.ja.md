# エミュレーションの層

[English](emulation.md) | **日本語**

このリポジトリは、GPU から EFA を動かすソフトウェアを、GPU も EFA も無いマシンで試す。以下のすべてを形づくる決まりは一つである。**本物の部品が動く所では本物を動かし、動かない層だけを代役に替える。** 必要以上に置き換えたテストは、ソフトウェアではなく置き換えたものを試すことになる。

部品の重なりを 6 つの層に分ける。代役はどれも 1 つの層だけを置き換え、その上の層はそのまま残す。2 つの代役が出会う所では、相手の内部ではなく、版の番号を持つ契約を通して出会う。本物と代役のどんな組み合わせでも動くわけではなく、どれが動くかを決める制約を下に並べる。

## 層

| # | 層 | 本物 | 代役 | 越える境界 | 替え方 |
|---|---|---|---|---|---|
| L1 | CUDA のドライバとランタイム | NVIDIA の `libcuda.so.1`, `libcudart.so` | `src/gpu`: `libcuda.so.1`, `libcudart.so.13`, `libnvidia-ml.so.1` | `cuda.h` と `cudaTypedefs.h` が宣言する CUDA ドライバ API。入口は `cuGetProcAddress` で引く | ランクのライブラリの探索パスに置くディレクトリ |
| L2 | NCCL のデバイス側 (カーネル、GIN のデバイス API) | GPU の上の NCCL のカーネル | `src/gpuexec`: NCCL 自身のカーネルの PTX を動かすエンジン ([gpu-execution.ja.md](gpu-execution.ja.md))。最初の区切りの fatbinary の読み取りはできている | L1 の代役との契約 `gpuexec/1` と、`__cudaRegisterFatBinary` が受け取る形の NCCL の fatbinary | L1 の代役が読み込む |
| L3 | aws-ofi-nccl | EFA インストーラが配るプラグインを手を加えずに | 無し。試す対象そのものである | NCCL の net プラグインの口 (`ncclNet_v*`) | 替えない |
| L4 | libfabric とその efa プロバイダ | `LIBFABRIC_COMMIT` の libfabric を、ここで CUDA 対応付きでビルドしたもの | `src/fi`: SRD をプロセスの中で模す `efa` という名前のプロバイダ | libfabric API (`fi_*`) | ライブラリの探索パス |
| L5 | EFA デバイス (GPU から直接触る機能を含む) | EFA デバイスとそのカーネルドライバ | `src/device`: 共有の実行ディレクトリの中でデバイスを模す `libibverbs.so.1` と `libefa.so.1` | verbs と efadv のユーザー API (`ibv_*`, `efadv_*`) | ランクのライブラリの探索パスに置くディレクトリ |
| L6 | ホストの配置 | マシンの `/sys` と、それを hwloc が見たもの | `profiles/` の機種の記録を、hwloc の XML (`tools/hwloc_xml.py`) と `/sys` の木 (`tools/sysfs_tree.py`) に書き出し、`src/topo` が試すプロセスに見せる | `HWLOC_XMLFILE` と、部品が名前で読む `/sys` のパスを開く C ライブラリの呼び出し | ランクの `LD_PRELOAD` と `HWLOC_XMLFILE` |

このうち 2 つの境界は、本物の部品が使う境界ではない。デバイスの代役は GPU の代役のメモリに、非公開の契約 (`src/gpu/srdsim_gpu_contract.h`) を通して届く。本物の EFA デバイスは本物の GPU メモリにカーネルを通して届く (DMA-BUF または peer memory)。`/sys` の見せ方は、カーネルのファイルシステムではなく C ライブラリの入口で答える。

今どこで何が動くか:

| 実行 | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|
| `ci/gpu_ofi_nccl.sh` (GPU も EFA も無し) | 代役 | 通らない | **本物** (配布されたバイナリ) | **本物** (上流をソースからビルド) | 代役 | 代役 (p6-b200.48xlarge の記録。既定では 8 組の GPU と EFA のうち 2 組) |
| `ci/nixl_two_agent.sh` | 通らない | 通らない | 通らない | **本物** | 代役 | 代役 (g7.48xlarge の記録) |
| GPU での確認 (`docs/gpu-validation.ja.md`) | **本物** | **本物** | 通らない | 代役または本物 | 代役 (ホストのメモリだけ) | **本物** |

1 行目の L4 は、固定したコミットの上流の libfabric であり、EFA インストーラがプラグインと一緒に配る同じ版のビルドではない (制約 2)。

### どの組み合わせが動くか

これは部品の制約であり、こちらが選んだことではない:

1. **NVIDIA の CUDA ランタイムには NVIDIA のドライバが要る。** 13.0.96 で実測した。すべての呼び出しを記録するドライバの上で NVIDIA の `libcudart` (共有版も静的版も) は、まず `cuGetExportTable` に 2 つの非公開の表を求め、それが与えられないと、`cudaGetDriverEntryPointByVersion` を含むすべてのランタイムの呼び出しがエラー 801 を返す。表は文書化されていないので、L1 の代役は自分のランタイムを持ち、本物のランタイムは本物のドライバの上でだけ動く。(表が版ごとに違うというのは、表が非公開であることからの推測であり、測ったことではない。)
2. **配布された libfabric は自分の rdma-core を抱えている。** 実測した。EFA インストーラの `libfabric.so.1` が必要とするライブラリは `libnl-route-3`, `libnl-3`, `libc` だけで、rdma-core は静的に中へ組み込まれている。ユーザー空間の L5 の代役はその下に入れないので、L5 の代役を使う実行では、固定したコミットからソースでビルドした libfabric を使う。配布された libfabric を代役の上に載せるには、もう一段下の、カーネルの uverbs の口を代役にすることになる (「次」を参照)。
3. **普通の NCCL は CUDA ランタイムを静的に組み込む。** NCCL を L1 の代役の上で動かすには、ランタイムを共有ライブラリとして使うようにビルドした NCCL (`CUDARTLIB=cudart`) が要る。
4. **本物のカーネルには本物の GPU が要る。** L2 ができるまでは。
5. **L5 の代役が GPU メモリに届くのは、L1 の代役からだけである。** 本物の GPU と組むときは、ホストのメモリしか運べない。NVIDIA のドライバのデバイスメモリを登録しようとすると `EFAULT` で失敗する。カーネルも、peer memory や DMA-BUF の道が無いデバイスメモリは同じように拒む。libfabric の efa プロバイダは、起動時に CUDA のバッファを 1 つ登録してみて、この拒否から、デバイスは GPU メモリに届かないと判断する。そうなると、`efa-direct` の fabric は GPU メモリ (`FI_HMEM`) を出さず、`efa` の fabric は CUDA の呼び出しを禁じたエンドポイントを断る。aws-ofi-nccl が求めるのはその禁じたエンドポイントである (`FI_OPT_CUDA_API_PERMITTED` を false にする)。こうして、本物の GPU で L5 の代役を使う NCCL は、GPU のバッファにネットワークのプラグインを使えない。NCCL を動かす EKS のジョブは、NCCL のネットワークが `Libfabric` でなければ失敗するので、そうした実行がプラグインの実行として通ることはない。本物のホストでは `/sys` が L6 の代役ではなくそのマシンのものなので、この限界より前に 2 つの設定が要る。`SRDSIM_DEVICE_PCI` にはそのマシンの EFA の PCI アドレスを並べる。そうしないと aws-ofi-nccl は代役のデバイスに対応する PCI のデバイスを見つけられない (`Unexpected topo group size of 0`)。`SRDSIM_DEVICE_NAMES` にはそのマシンの EFA デバイスの名前を並べる。そうしないと `/sys/class/infiniband/名前/node_guid` が見つからない。代役が登録の時点でこのメモリを拒むようになる前は、デバイスのアドレスをそのまま受け付けていた。そのため失敗はもっとあとで起き、その形はプラグインのプロトコルで違った。aws-ofi-nccl 1.23.0 と本物の GPU で実測すると、RDMA のプロトコルは flush 用のバッファの登録に失敗し、NCCL はソケットに戻った。`OFI_NCCL_PROTOCOL=SENDRECV` は起動したものの、実行中に GPU のバッファの登録に失敗し、終了コード 2 で終わった。どの場合も、EFA デバイスのバイト数の計数はゼロのままだった。代役がそのメモリを拒むようにしてから、同じホストと同じ版で測り直した (2 rank、8 MiB の all_reduce を 20 回、そのホストの EFA のアドレスと名前)。aws-ofi-nccl は `Could not disable CUDA API usage for HMEM, disabling GDR` を記録し、RDMA のプロトコルは rail の初期化に、SENDRECV のプロトコルはエンドポイントの初期化に失敗する。どちらのプロトコルでも NCCL はソケットの転送を使い、終了コード 0 で、正しいデータを返す。EFA デバイスのバイト数の計数はゼロのままである。
6. **L6 の代役は、L1 と L5 の代役が名乗るマシンを描く。** GPU のアドレス、EFA のアドレス、`/sys` の木はすべて 1 つの記録から作るので、L6 は本物の L1 や L5 とは組まない。

## 層がほかの層の邪魔をしない仕組み

- **自分から選んだときだけ働く。** GPU の代役は `SRDSIM_GPU=1` が無ければデバイスが無いと答える。その契約は、GPU の代役がすでにそのプロセスの `libcuda.so.1` であるときだけ使われる。デバイスの代役の DMA-BUF の道は `SRDSIM_DEVICE_DMABUF=1` が無ければ閉じている。`/sys` の見せ方は、事前読み込み (preload) されたときだけ働き、読み込まれたら閉じた側に倒れる。`tools/sysfs_tree.py` が作った木が無ければ、ホストの値で答えずに、読み込みの時点で終了する。
- **本物のハードウェアを避ける。** GPU の代役は、NVIDIA のドライバがあるホスト (`/dev/nvidiactl` か `/proc/driver/nvidia/version`) では、強制しない限りデバイスが無いと答える。そのため、うっかり本物の GPU の代わりに拾われることがない。
- **代役が届くのはランクだけである。** `ci/gpu_ofi_nccl.sh` は、代役のライブラリ、事前読み込み、配置を `mpirun -x` でテストのプロセスにだけ渡す。`mpirun` 自身はホストのままで動く。CUDA のヘッダーのパッケージは、インストールせずに `dpkg-deb -x` で展開する。インストールすると `ld.so.conf.d` に項目が増えるからである。インストーラの aws-ofi-nccl と Open MPI のパッケージは、パスが中に焼き込まれているので `/` に展開する。スクリプトをコンテナの中で動かすのはそのためである。
- **代役同士は版の番号を持つ契約でつながる。** デバイスの代役は GPU メモリを `srdsim_gpu_contract_v1` を通して登録し、契約は `dlopen(..., RTLD_NOLOAD)` で探す。ABI の番号や大きさが違えば断って記録する。契約が無ければ、NVIDIA のドライバのデバイスメモリは断り (制約 5)、それ以外のアドレスはすべてホストのメモリとして扱う。
- **閉じた側に倒れる。** GPU の代役が宣言していても実装していない入口はエラーを返し、名前と呼び出し元を報告する。`SRDSIM_GPU_STRICT=1` なら異常終了する。見せる接頭辞の下にあるのに木に無い `/sys` のパスは存在しないものとして扱い、記録する。ホストの本当の項目は決して読まない。書き込みのために開こうとすると失敗する。
- **記号を隠す。** どの代役も隠した可視性でビルドし、代わりをする記号だけを外に出す。GPU の代役はさらに自分の呼び出しを中で結び付け、読み込まれたままにする (`-Bsymbolic`, `-z nodelete`)。そのため、プラグインの記号が代役を結び替えることも、プラグインの `dlclose` が生きている割り当ての下で代役を外すこともない。

`/sys` の見せ方が扱わないもの: 5 つの接頭辞 (`/sys/class/infiniband`, `/sys/bus/pci/devices`, `/sys/class/pci_bus`, `/sys/devices/pci*`, `/sys/devices/virtual/dmi/id`) の外のパス (たとえば `/sys/devices/system/node` や `/sys/class/net`)、`/proc`、`/dev`、接頭辞の外から接頭辞の中へ張られたリンク、C ライブラリを通さないシステムコール。`HWLOC_XMLFILE` が設定されている間、hwloc は `/sys` を読まない。

## 版

上流から取り込むものはすべて `versions.env` で、タグとコミット、またはパッケージの版と SHA-256 で固定する。CUDA のヘッダーは CUDA の版ごと (`GPU_CUDA_VERSIONS`, `GPU_CUDA_HEADERS_<version>`)、libfabric、EFA インストーラとそれが配る aws-ofi-nccl の版、テストを動かす aws-ofi-nccl のリリース、NCCL、rdma-core である。土台のイメージ (`ubuntu:24.04`。glibc、hwloc、libfabric の configure が使う rdma-core のヘッダーを決める) は名前で指しているが、まだダイジェストでは固定していない。

固定したソースから作るものと、手で書くもの:

- **L1 の名前と型は生成する。** `src/gpu/gen_tables.py` が CUDA の版の `cuda.h`, `cudaTypedefs.h`, `driver_types.h` を読み、`src/gpu/gen/cuda-<version>.h` を書く。`cuGetProcAddress` に求められるすべてのドライバの入口と版 (13.0 では 860 個)、すべてのドライバとランタイムのエラー番号が入る。CI は固定したヘッダーからこれを作り直し、違いがあれば失敗する。実装した入口 (860 個のうち 77 個) は、その版のヘッダー自身の関数ポインタの型とコンパイル時に照らし合わせる。そのため、ヘッダーと合わなくなった実装はビルドできない。
- **使う側が何を使うかは、使う側から記録する。** GPU の代役は、呼び出しを呼んだライブラリごとに数える (`SRDSIM_GPU_STATS`)。実装していない入口が呼ばれたら、その実行は失敗する。
- **L5 の面と L6 のパスの一覧は手で書く。** 固定した libfabric と aws-ofi-nccl のソースを読んで書いた。`ci/device_symbols.sh` は、ビルドした libfabric が取り込むすべての verbs と efadv の記号が定義されていることを確かめる。`/sys` の見せ方は、接頭辞の下で木に無かったパスをすべて記録し、一つでもあれば実行は失敗する。

代役が頼る本物の部品についての事実には、どう得たかの印を付ける。`observed` (本物のデバイスやマシンから読み取った)、`documented` (リンク付き)、`assumed` (そのどちらでもない) である。`src/gpu/profile.h`, `src/device/profile.h`, `profiles/*.toml` がこの印を持つ。`/sys` の木の PCIe のリンク速度と幅は仮定である (すべてのデバイスで Gen5 x16)。aws-ofi-nccl はこれを読んで NCCL の配置を書く。

版を足すとは、その版の固定を足し、生成する面が違うならそれを作り直すことである。

## 通るべきでない実行を通してしまう原因

`ci/gpu_ofi_nccl.sh` はテストの終了ステータスだけでは判断しない。テストごとに、DMA-BUF での登録を切ったときと入れたときのそれぞれで、次を求める:

| 確かめること | 防ぐもの |
|---|---|
| 両方のランクが GPU の代役を初期化し、代役に無い入口を呼んでいない | GPU の代役まで届かなかった実行、または必要な呼び出しを飛ばした実行 |
| 両方のランクが `Using CUDA driver version 13000 with runtime 13000` と、記録どおりの N で `Selected provider is efa, fabric is F (found N nics)` を出した。F は、その行の rdma-core でプロバイダが出せるファブリック (下を参照) | 別の CUDA、別のプロバイダ、別のファブリック、少ないデバイスでプラグインが動いた実行 |
| 両方のランクが `Results: N/N passed` を出した (テストの道具の `TestSuite` で書かれたテスト) | ケースを動かさずに 0 で終わったテスト |
| DMA-BUF を切ったときは GPU メモリがアドレスで、入れたときは DMA-BUF でデバイスの代役に登録された | `FI_HMEM` が無いときにプラグインがホストのバッファへ逃げる場合 |
| データを送るテストでは、デバイスの代役自身が GPU メモリから出し入れした中身のバイトを数えた (`gpu_out`, `gpu_in`) | デバイスの道ではなくホストのメモリを経由して運んだ転送 |
| ホストのメモリをバッファにするテスト (`eager_multirecv`) では、デバイスがメッセージを運び、GPU メモリは 1 バイトも動かさなかった | 運ばれなかったメッセージ、または求めていない GPU メモリへの寄り道 |
| 見せる接頭辞の下のパスで、木に無かったものが一つも無い | 記録が与えるべき事実を、プラグインが既定値で埋めた場合 |
| GIN のテスト (`rma`, `rma_duplicate_mr`) では GDRCopy の代役が両方のランクで開かれた。合図付きで書き込む `rma` では、それを通して GPU メモリにバイトが書かれた | GDRCopy に届かなかった GIN の道、または GDRCopy を通らなかった合図 |

DMA-BUF を切るとは、DMA-BUF の無い環境を両方の代役で模すことである。GPU の代役は DMA-BUF に対応していないと答え (`SRDSIM_GPU_DMABUF=0`)、デバイスの代役は `ibv_reg_dmabuf_mr` を断る。DMA-BUF を入れたとき、誰がそれを求めるかはホストのカーネルで決まる。プラグインが自分で DMA-BUF のファイル記述子を渡すのは Linux 5.12 以上のときだけで、それより古ければ libfabric の efa プロバイダが、渡されたアドレスについて CUDA から受け取る。どちらでも登録は DMA-BUF でデバイスの代役に届き、確かめるのはその数である。実行はカーネルの版を `results.txt` に残す。

そして対照実験。どれも失敗しなければならず、なぜ失敗したかを示す行が出なければならない:

| 対照 | 何をわざと間違えるか | 失敗のしかた |
|---|---|---|
| GPU 無し | `SRDSIM_GPU` を設定しない | `cudaErrorNoDevice` |
| 契約無し | GPU の契約を使わないデバイスの代役 (`SD_MUTATION_NO_GPU_CONTRACT`) をビルドし、GPU メモリをデバイスのアドレスで登録させる | `Segmentation fault`。デバイスのメモリはデバイスのアドレスに `PROT_NONE` で確保してあるので、デバイスは契約を通さないと届かない |
| GPU への書き込みを壊す | GPU メモリに置くたびに最初の 1 バイトを変えるデバイスの代役 (`SD_MUTATION_CORRUPT_GPU_WRITES`) をビルドし、GPU メモリで受け取ったものを確かめる `ring` で動かす | `Data validation failed` |
| GDRCopy 無し | ライブラリの探し先に `libgdrapi.so` を置かずに `rma` を動かす | `Failed to initialize GDRCopy` |
| GDRCopy が書き込みを捨てる | GPU メモリへの書き込みを数えるだけで行わない GDRCopy の代役 (`GDR_MUTATION_DROP_WRITES`) で `rma` を動かす。テストが待つ合図が届かない | 時間切れ |
| 外したテスト | 行が外したテスト (下を参照) を 1 回ずつ動かす | 行が挙げた理由: `Provider does not support FI_RX_CQ_DATA` |
| 既知の警告が 2 回 | 通った実行の記録に上流の既知の警告を 2 回足して確認にかける | `the known upstream warning 2 times` (以上) |
| 既知の警告の文面が違う | 通った実行の記録の既知の警告の数を変えて (`there are 2 in-use`) 確認にかける | `1 warnings` |

### 組み立てに使う rdma-core

efa プロバイダがどの efadv の関数を呼び、どの機能をあきらめるかは、コンパイルに使う rdma-core のヘッダーで決まる。デバイスの代役も同じヘッダーでコンパイルする (ヘッダーが宣言するものを定義し、記録に無い機能、たとえば完了カウンタについては、その機能を持たないデバイスとして答える)。CI のジョブは rdma-core ごとに 1 回ずつ動く (`RDMA_CORE`):

| 行 | ヘッダー | ファブリック | テスト |
|---|---|---|---|
| `efa-installer` | EFA インストーラが同梱する rdma-core (`EFA_INSTALLER_RDMA_CORE`)。EFA のホストにあるもの | `efa-direct` | すべて |
| `distribution` | ビルドするマシンのもの (Ubuntu 24.04、rdma-core 50) | `efa` | `rma` と `rma_duplicate_mr` 以外 |

GIN には RDMA 付きの efa-direct ファブリックが要り、プロバイダがそれを出すのは `EFADV_DEVICE_ATTR_CAPS_UNSOLICITED_WRITE_RECV` (rdma-core 52 以上) 付きでビルドしたときだけである。行がテストを外せるのは、その機能を名指ししたときだけである (`EXCLUDE_TESTS`, `EXCLUDE_FEATURE`)。その行のヘッダーがその機能を定義していればジョブは失敗し、プロバイダがヘッダーにあるときちょうどその機能付きでビルドされたかも確かめ、外したテストはその理由で失敗しなければならない対照として 1 回ずつ動かす。新しい rdma-core は新しい行として足す。

### GDRCopy の代役

プラグインの GIN の道は、ホストから GDRCopy を通して GPU メモリに合図を書く。プラグインは GDRCopy を `dlopen("libgdrapi.so")` で開く。`src/gdr` は、固定した GDRCopy のヘッダー (`GDRCOPY_TAG`) でビルドした `libgdrapi.so` で、その `gdrapi.c` の関数をすべて定義し (`make -C src/gdr check` が両者を比べる)、固定と写像を GPU の代役の契約を通して行う。固定は `pin_va`、写像はそれが返すホストのアドレス、コピーは固定の範囲内の `memcpy` である。プロセスに GPU の代役が無ければ、`gdr_open` はドライバの無いホストと同じように失敗する。GPU の代役はどの割り当ても 64 KiB の GPU のページ単位で用意する。小さいバッファを固定するとき、GDRCopy を使う側はそれを含むページまで広げて固定するからである。

さらに、どちらかのランクが警告を一つでも出したら実行は失敗する。デバイスの PCI のパスのように配置が与えなかった事実は警告として出るだけで、そうしないと気づかれずに通ってしまう。例外は、行が名指しした上流の既知の警告 (`KNOWN_WARNING_TESTS`, `KNOWN_WARNING`) だけである。これは本物の GPU と EFA でも aws-ofi-nccl が出す警告で、行が挙げたテストで 1 回の実行につき 1 回まで許す。行には、それを見た aws-ofi-nccl の版と証拠も書く。`EFA_INSTALLER_OFI_NCCL` が別の版になると、その版で本物の GPU と EFA で確かめ直すまでジョブは止まる。この許しを 1 行に限るために対照が 2 つある。通った実行の記録にその警告を 2 回足したものと、その文面を変えたものは、確認で落ちなければならない。

## 通るもの、まだ通らないもの

p6-b200.48xlarge の記録の上で、DMA-BUF での登録を切ったときと入れたときの両方で、プラグインの機能テスト (リリース v1.23.0、EFA インストーラ 1.52.0 のプラグイン) のうち次のものが上のすべての確認を通る:

| テスト | GPU メモリで受け取ったものを確かめるか | デバイスの代役が動かした GPU メモリ、出 / 入 (GPU と EFA 2 組) |
|---|---|---|
| `nccl_connection` | いいえ (接続だけ) | 無し |
| `nccl_message_transfer` | いいえ | 1.13 GB / 1.03 GB |
| `ring` | はい | 0.65 MB / 0.64 MB |
| `reuse_listen_comm` | いいえ | 3.65 GB / 3.36 GB |
| `grouped_recv` | はい | 353 MB / 349 MB |
| `rma` (efa-installer の行) | はい。GDRCopy の代役を通して書かれた合図 (264〜368 バイト) も | 0.65 MB / 0.65 MB |
| `rma_duplicate_mr` (efa-installer の行) | はい | 10 kB / 10 kB |
| `eager_multirecv` (efa-installer の行) | はい、20 ケースすべて。バッファはホストのメモリ | 無し (そうでなければならない)。デバイスはメッセージを運び、GPU メモリは動かさなかった |
| `inflight_close` (efa-installer の行) | はい。2 つの場面とも、要求が残ったまま通信路を閉じる (199 回)。警告は下のとおりに許す | 1.26 GB / 0.17 GB |

`ci/gpu_ofi_nccl.sh` は既定で、記録の 8 組の GPU と EFA のうち 2 組を使う (`GPU_OFI_PAIRS`)。EFA デバイスを 1 つ開くたびに、どのランクも libfabric の efa エンドポイントのパケットの置き場の分のメモリを使う。1 つのランクの使用メモリの最大は、2 組で 2.8〜3.8 GB、8 組で 11.2〜14.8 GB だったので、8 組の 2 ランクは 16 GB の実行マシンに収まらない。もっと大きいホストで 8 組すべてを使うと、`nccl_connection` と `nccl_message_transfer` がすべての確認を通り、後者は GPU メモリから 4.4 GB を出し、4.1 GB を入れる。

本物の GPU と EFA (p6-b200.48xlarge、EFA インストーラ 1.52.0 とその aws-ofi-nccl 1.23.0 と libfabric を手を加えずに、1 台で 2 ランク) では、これらの機能のテスト 9 本がすべて DMA-BUF を切っても入れても通る (18 回中 18 回)。上の 7 本と、`inflight_close` と `eager_multirecv` である。そこでも `rma` は 12 回中 12 回、終了時に上の既知の警告を出し、終了コードは 0 である。

`inflight_close` は、要求が残ったまま通信路を閉じるテストである。aws-ofi-nccl はその閉じのたびに警告を出し、freelist に残った要求についても警告を出す。`ci/gpu_ofi_nccl.sh` は、このテストに限ってこれらの警告だけを許し、ほかの警告は許さない。そのような閉じが少なくとも 1 回あることを求め、freelist ごとの警告は閉じの回数までしか許さない。閉じの回数は決め打ちしない。EFA デバイスの多い本物のホストではもっと多く閉じる (p6-b200 で 1 回に 800 本、ここでは約 200 本)。

| テスト | 代役、efa-installer の行 | 代役、distribution の行 | 本物の GPU と EFA |
|---|---|---|---|
| `nccl_connection`, `nccl_message_transfer`, `ring`, `reuse_listen_comm`, `grouped_recv` | 通る | 通る | 通る |
| `rma` | 通る。既知の警告は 1 回まで | 外す (`EFADV_DEVICE_ATTR_CAPS_UNSOLICITED_WRITE_RECV` が無い) | 通る。既知の警告が 12 回中 12 回で 1 回 |
| `rma_duplicate_mr` | 通る | 外す (同上) | 通る |
| `eager_multirecv` | 通る | T25 が時間切れ | 通る |
| `inflight_close` | 通る。意図した警告だけ | 止まる | 通る。40 回中 40 回 (両方のファブリック、DMA-BUF を切っても入れても) |

まだ通らないものと、その理由:

| テスト | 何が起きるか | 原因 |
|---|---|---|
| `eager_multirecv` (distribution の行) | ケース T25 が時間切れになる (`isend never accepted eager tag 40`、相手は `timed out polling grouped recv {30,31}`)。20 ケース中 19 が通る | 原因は未特定。配布されたプラグインでも、ソースからビルドしたプラグインでも、デバイスの代役が順番どおりに届けても同じなので、代役の並べ替えのせいではない。efa-direct ファブリック (efa-installer の行) では 20 ケースすべて通る。本物の EFA のホストはこのテストで efa ファブリックを選ばないので、本物でのこのケースの結果はまだ無い |
| `inflight_close` (distribution の行) | 4 スレッドの場面が、200 回の閉じのうち 130〜190 回のところで止まる。ランク 0 のスレッドは `efa_rdm_cq_progress` の中で `isend` を呼び続ける。受け手がバッファの用意を知らせる書き込みは、届いて確認も返っている。ランク 1 はテストの次の `MPI_Allreduce` で待っている | 原因は未特定。同じテストは本物の GPU と EFA の efa ファブリックで 20 回中 20 回通るので、このファブリックでの代役の足りない点である |

## 次

- **配布された libfabric をデバイスの代役の上で。** `libibverbs` ではなく、カーネルの uverbs の文字デバイスを代役にし、配布された libfabric の中の rdma-core がそれと話すようにする。ABI は、その libfabric に組み込まれた版の rdma-core のカーネルヘッダー (`ib_user_verbs.h`, `ib_user_ioctl_cmds.h`, `efa-abi.h`) のものである。最初の一歩は `open`, `ioctl`, `mmap` を記録する口と、本物の EFA デバイスで同じ呼び出しを記録して見比べることである。
- **L2、GPU 無しの NCCL のデバイス側。** [gpu-execution.ja.md](gpu-execution.ja.md) のエンジンが、共有のランタイムでソースからビルドした NCCL の PTX を、L1 の代役の上で動かす。区切りは、fatbinary の読み取り (済み)、センサスとパーサと起動、ノード内 AllReduce、本物の aws-ofi-nccl を通すネットワークの道の順。
- **模した GPU からの EFA-GDA。** GPU から EFA を動かす仕組みは、仕事の依頼をデバイスのリングに直接書く。デバイスの代役が `efa_io_defs.h` の並び (`efadv_query_qp_wqs`, `efadv_query_cq`) のリングを出し、まず CPU のスレッドから、次に L2 の模した GPU のスレッドから書く。
- **動く組み合わせの表**: 上の実行ごとに 1 行で、固定と層を名指しする。各行を制約と固定に照らす検査を付ける。
