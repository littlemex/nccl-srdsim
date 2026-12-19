# GPU の実行エンジン (L2)

[English](gpu-execution.md) | **日本語**

L2 は NCCL のデバイス側、つまり NCCL が起動するカーネルと、カーネルが呼ぶ GIN のデバイス API である。GPU の無い機械では今はこのカーネルを動かすものが無いので、[emulation.ja.md](emulation.ja.md) の実行のうち NCCL を使うものは、NCCL のホスト側までで止まる。このページは、それを動かすエンジンと、そのうちできているものを書く。

## 何を動かすか

エンジンが動かすのは、固定した版の `nvcc` が、固定した版の NCCL のソースから出す PTX である。NCCL は共有の CUDA ランタイム (`CUDARTLIB=cudart`) でビルドするので、NCCL が呼ぶランタイムは L1 の代役になる。カーネルは NCCL 自身のもののままである。エンジンは、ビルドが `libnccl.so` に埋め込み、NCCL が `__cudaRegisterFatBinary` で登録する fatbinary からカーネルを読む。ソースの段階での書き換えはせず、どのカーネルも自前のものに置き換えない。

入力を PTX にするのは、NVIDIA が文書にしている唯一の形 ([PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)) であり、どの版の NCCL もビルドで載せられる唯一の形だからである。GPU ごとの機械語である SASS は文書が無く、アーキテクチャごとに変わる。リリースされた NCCL の wheel の PTX は別の系統で読み、ソースからのビルドとリリースがずれていないかの確かめに使う。

| 考えた方法 | 採らない理由 |
|---|---|
| NCCL のデバイスのコードをホスト向けにコンパイルする | NCCL のデバイスのコードは、インラインの PTX、ワープの組み込み関数、メモリモデルの注記を含む CUDA C++ で、ホストのコンパイラはどれも受け付けない。動くのは移植したコードで、NCCL ではなくなる |
| カーネルの CPU 版を自分で書く | 確かめるのは写しで、NCCL ではない。NCCL の版ごとに写しを作り直すことになる |
| cudart の非公開のエクスポート表の代役を作り、cudart を中に持つリリースの wheel をそのまま動かす | 表は文書が無く、CUDA の版ごとに変わる |
| PTX を LLVM IR に変換してコンパイルする | 速いので、同じ契約の後ろの将来の実装として残す。先にインタプリタを作るのは、受け付ける PTX の形を 1 つずつ確かめられるからである |

## 設計

- **版を付けた契約の後ろの、別のライブラリ。** エンジンは `libgpuexec.so` で、L1 の代役が `gpuexec/1` という契約を通して読み込む。どちらも相手の内部に手を入れないので、契約を守る限りそれぞれ変えられる。カーネルを起動しない使い方では、L1 の代役はエンジン無しでもこれまでどおり動く。
- **スレッドは別々に予定し、まとめて動かす。** スレッドはそれぞれプログラムカウンタと呼び出しスタックを持つ。sm_70 以降の定義と同じである。同じ命令にいるワープのスレッドは 1 回の歩みで一緒に進むので、そろったワープは 1 命令に 1 歩で済む。`.sync` の操作はマスクのレーンを、ブロックのバリアは決まった数の到着を待つ。メモリを読んで回り続けるスレッドは止めて待たせない。書き手がエンジンの外 (NCCL のプロキシ、別のプロセス、デバイスの代役) にいることがあるからである。
- **動かす前に関数ごとに確かめる。** 関数は、呼び出しが初めて届いたときに読む。最初の命令を動かす前に、その関数の命令の形をエンジンが実装している形と照らし、知らない形があればその関数を拒む (`GX_E_UNKNOWN_FORM`)。読み込み時に全モジュールを確かめる方法は採らなかった。`ncclDevFuncTable` からはすべてのデバイス関数に届くので、最初のリングのカーネルを動かすだけで、すべてのプロトコルの形が要ることになる。
- **メモリはホストのメモリとして扱う。** 読み書きは relaxed で、幅はそのまま保つ。16 バイトの読み書きには SSE を使う。`fence.acq_rel.sys` は完全なフェンスにする。マップしたデバイスのレジスタへの書き込み (`st.mmio`) は、デバイスの代役を同期して呼ぶ。模した GPU のスレッドから EFA を直接動かす (EFA-GDA) ための入り口がここになる。
- **ストリームは作業スレッドにする。** ストリームごとにホストのスレッドを 1 本置き、GPU と同じように、呼び出し側とは非同期に、カーネルを順に動かす。進まないまま上限を超えて回り続けるカーネルは、実行を止めたままにせず `GX_E_SPIN_STALL` で失敗させる。
- **版はデータにする。** エンジンをビルドして確かめる NCCL と CUDA の版を、`lanes.toml` に並べる。版ごとに、取り込む記号、命令の形、カーネルの入口、PTX のダイジェストの表 (`imports.tsv`、`census.tsv`、`entries.tsv`、`ptx.lock`) を手で書かずに生成する。新しい版の NCCL は、これらの表の差として現れる。

## 区切り

| 区切り | 足すもの | 状態 |
|---|---|---|
| S1a | fatbinary の読み取り。`src/gpuexec/fatbin.{h,c}` と `gx-fatbin` で、バイナリの中身を一覧にし、PTX を展開して (LZ4 と zstd) 取り出す | 最初の区切り。CI で `cuobjdump` と照らす |
| S1b-1 | 再配置可能なデバイスコードの読み取り: `src/gpuexec/ptxindex.{h,c}`、`ptxclosure.c` と `gx-index`。`__nv_relfatbin` のすべてのモジュールの PTX を索引にし、PTX ISA の結合の規則でつなぎ、カーネルの閉包とそのセンサスを出す。L1 のランタイムの登録の入口 (`src/gpu/register.c`) | この変更。CI で `cuobjdump` と NCCL の wheel に照らして確かめる |
| S1b-2a | 命令の形の表 (`src/gpuexec/forms.tsv`、`tools/gx_forms.py`)。NCCL のコードに現れる形の文字列ごとに 1 行で、読み解いた属性と状態を持つ。CI で `ncclDevFuncTable` の全項目のセンサスと照らし合わせる | この変更 |
| S1b-2b〜S1b-4 | デコーダと `gx-check`、実行器、L1 を通した起動、各失敗 (`GX_E_UNKNOWN_FORM`、`GX_E_NO_PTX`、`GX_E_FAULT`、`GX_E_SPIN_STALL`) を確かめるカーネル | 次 |
| S2 | エンジンの上の NCCL のノード内 AllReduce | S1b のあと |
| S3 | カーネルをエンジンで動かし、本物の aws-ofi-nccl プラグインを通す NCCL のネットワークの道 | S2 のあと |

## 固定した版での実測

NCCL 2.32.6 を `CUDARTLIB=cudart` と `compute_90` の PTX 付きでソースからビルドすると、fatbinary に PTX が 56 個 (PTX で 21 MB、カーネルの入口 166 個) 残り、共有のランタイムから 75 個の記号を取り込む。その PTX が使う命令の形は 278 種類で、間接呼び出しは無い。NCCL のビルドはすべての中身を圧縮する (`-Xfatbin -compress-all`)。リリースの wheel の PTX 56 個は `compute_120` 向けである。どちらも、`gx-fatbin` が取り出す PTX は `cuobjdump -xptx all` が取り出すものとバイト単位で同じである。

## NCCL の再配置可能なデバイスコードを読む

NCCL は古典的なカーネル (`ncclDevKernel_*`、リングとツリーのアルゴリズム) を `-dc` でコンパイルしてデバイスリンクするので、NCCL が登録する fatbinary にはリンク済みの SASS しか無い。その PTX はオブジェクトごとの再配置可能な fatbinary にあり、デバイスリンクしたライブラリはそれを `__nv_relfatbin` セクションに持って、版 2 のラッパーで `__cudaRegisterFatBinary` に渡す。ラッパーが指すのは、リンク済みのイメージと、オブジェクトの再配置可能な fatbinary を並べて null で終わる配列である。

`gx-index` は、ディスク上のバイナリからこのセクションを読む:

```bash
gx-index -m libnccl.so.2
gx-index -e ncclDevKernel_AllReduce_f32_RING -t ncclDevFuncTable -f '^_Z[0-9]+ncclDevFunc_AllReduce_Sum_f32_RING_(LL|SIMPLE)v$' libnccl.so.2
```

1 つ目はモジュールの一覧を出す。2 つ目はカーネルの閉包を出す。届く関数と変数 (`ncclDevFuncTable` からは式に合う関数だけをたどる)、命令の形ごとの数、特殊レジスタ、組み込み (`vprintf`、`__assertfail`、`malloc`、`free`)、何にも解決しない名前 (終了コード 5) である。索引は宣言だけを読み、関数の本体は閉包が届いたときにだけ読む。本体は 1 文ずつ読む (`src/gpuexec/ptxstmt.{h,c}`、後でデコーダも同じ読み方を使う)。読めるのは、ラベル、宣言 (`.reg`、`.local`、`.param`、`.shared`、`.const`、`.global`)、指示 (`.pragma`、`.callprototype`、`.calltargets`、`.branchtargets`、そして `;` ではなく行の終わりで終わる `.loc`)、スコープ、命令である。本体の中のそれ以外の指示は、読み飛ばさずにモジュールと行を付けて拒む (`GX_E_PTX`)。意味の分からない文を読み飛ばすと、そこに命令が隠れて数から漏れることがあるからである。結合は PTX ISA の規則に従う。結合の指示の無い定義はそのモジュールの中だけのもので、そこでは優先する。`.visible` の定義が 2 つあれば誤り (`GX_E_LINK`)、`.weak` は最初のモジュールのもの、`.common` は一番大きいものを選び (同じ大きさなら初期値のある最初のもの)、大きさの無い `.extern .shared` の配列は動的な共有メモリとする。エンジンは 1 つのターゲットの 1 つの ISA を読むので、`.version`、`.target`、`.address_size` が違うモジュールや、違うアーキテクチャの PTX を持つモジュールが混ざっていれば拒む。1 つのイメージが複数のアーキテクチャを持つときは `-a` で選ぶ。

L1 のランタイムは、登録ごとに渡されたものを記録する (`src/gpu/register.c`)。`SRDSIM_GPU_REGISTRATIONS=FILE` を付けると、登録ごとに、プロセス ID、ラッパーの版、再配置可能なモジュールそれぞれの大きさと FNV-1a を順に、そしてカーネルの名前を、1 回の `write` で追記する。`__cudaUnregisterFatBinary` の後も登録は数と名前を残すが、外されたライブラリの中はもう指さない。ランタイムを通したカーネルの起動は、エンジンがカーネルを動かせるようになるまで、名前を出して拒み、最後の誤りとして `cudaErrorNotSupported` を記録する。

CUDA 13 向けの NCCL 2.32.6 の wheel (`nvidia-nccl-cu13`) で測った。その再配置可能なモジュールは ISA 9.5 の `compute_120` の PTX を持つ。wheel は CUDA ランタイムを静的にリンクしているので、wheel 自身の登録は L1 のランタイムに届かない。そのため登録の記録は、デバイスリンクしたプログラムで確かめる。

| 項目 | 数 |
|---|---|
| `__nv_relfatbin` の再配置可能なモジュール | 129 |
| 索引にした記号 (うち定義) | 2,914 (1,833): エントリ 59、関数 1,473、グローバル変数 1,130、共有変数 252 |
| `ncclDevFuncTable` の項目 | 673 |
| `ncclDevKernel_AllReduce_f32_RING` と Sum f32 RING の LL と SIMPLE の閉包 | 関数 3、変数 6、命令 8,978、形 154、間接呼び出し 1、すべての名前が解決 |
| 同じカーネルと表の全項目の閉包 | 関数 674、変数 879、命令 4,642,405、形 286、すべての名前が解決 |
| 1 つ目の閉包にかかる `gx-index` の時間とメモリ (索引を作る分を含む) | 0.46 秒、222 MB |

### 索引の確かめ方

```bash
tests/gpuexec/index_check.sh /tmp/gx-index "$CUDA_HOME/include" /path/to/libnccl.so.2
```

`nvcc`、`cuobjdump`、`objcopy`、`python3`、`sha256sum` と、liblz4 と libzstd のヘッダが要る。まず手で書いた PTX で索引そのものの試験 (`tests/gpuexec/test_ptxindex.c`、1 つの確かめに 1 つの規則) を流す。次に 2 つの翻訳単位からなるデバイスリンクしたプログラムを作り、gx-index の PTX が `cuobjdump` のものと同じであること、カーネルの閉包が 2 つ目の単位まで届いてすべての名前が解決することを求める。命令の数と形は、`tests/gpuexec/ptx_census.py` が別の読み方 (字句ではなく行) で数えたものと一致しなければならない。`.loc` 行が入る `-lineinfo` 付きでビルドしても、閉包と数は変わってはならない。代役のランタイムで動かしたそのプログラムの版 2 の登録が、gx-index がファイルから読んだのと同じモジュールを、同じ大きさと順で並べること、そしてカーネルの起動が拒まれ、`cudaGetLastError` が `cudaErrorNotSupported` を 1 回だけ返すことも求める。渡した各ライブラリには、`cuobjdump` と同じ PTX と、`ncclDevFuncTable` を通した `NCCL_ENTRY` の閉包がすべての名前を解決することを、`NCCL_FUNCS` と表の全関数の両方で、別の読み方の数と合わせて求める。`NCCL_CENSUS=FILE` を付けると、1 つ目のライブラリの閉包と数が FILE と一致しなければならない。CI は `tests/gpuexec/census/nccl-cu13-<NCCL_WHEEL>.txt` を渡し、wheel を `NCCL_WHEEL_SHA256` と照らすので、NCCL の新しい版はこのファイルの差分として現れる。対照は、`__nv_relfatbin` の無いバイナリ (終了コード 2) と、壊したイメージ (終了コード 3) である。

## 命令の形の表

`src/gpuexec/forms.tsv` は、エンジンが知っている命令の形を、センサスが書く形の文字列 (`ld.volatile.global.v4.u32`、`setp.ne.s32`) ごとに 1 行で並べたものである。各行は、その文字列が何を意味するかを持つ。`tools/gx_forms.py` が一度だけ読み解いたもので、命令の名前、その命令だけの語 (`hi`、`wide`、`satfinite`)、オペランドの型を順に、状態空間、メモリの順序と範囲、ベクトルの数、丸め、比較である。エンジンはこの列を読み、修飾子を自分では解釈しない。

修飾子はそれぞれ種類で分けられ、文法が知らない修飾子は誤りになる (終了コード 4)。新しい版の NCCL が新しい修飾子を出したときは、いちばん近い既知の形として読まれるのではなく、文法のところで失敗する。

行の状態は、エンジンがその形をどう扱うかを表す:
- `exec`: その形を実行する。
- `trap`: その形を使うモジュールは読み込める。スレッドがその形に達すると、起動を `GX_E_UNKNOWN_FORM` で止める。NVLS の無い `multimem` のように、そのホストでは通らない道のための状態である。
- `decode`: その形を使うモジュールを、読み込みの時点で断る。

実行器がその形を実行するまで、どの行も `decode` である。

```bash
tests/gpuexec/forms_check.sh CENSUS
```

CENSUS は `gx-index -e ncclDevKernel_AllReduce_f32_RING -t ncclDevFuncTable -f . libnccl.so.2` で、表の全項目の閉包である。NCCL 2.32.6 では 286 の形になる。確かめるのは次の 2 つである。どの行も、その文字列を文法が読み解いたとおりであること。センサスのどの形にも行があること。行の無い形は名前を挙げ、終了コード 6 (`GX_E_UNKNOWN_FORM`) で失敗する。対照として、知らない修飾子、センサスの形を 1 つ欠いた表、属性が文字列と食い違う行が、それぞれ失敗することも確かめる。CI は固定した wheel のセンサスでこれを流す。

## fatbinary の読み取りを確かめる

```bash
tests/gpuexec/fatbin_check.sh /tmp/gx-check
```

`nvcc`、`cuobjdump`、`objcopy`、liblz4 と libzstd の開発用ヘッダが要る。fatbinary の圧縮の種類ごとと、2 つのアーキテクチャ向けにカーネルをビルドし、取り出した PTX が `cuobjdump` のものと同じであることを求める。次に、拒むべき入力をそれぞれ拒むことを求める。SASS しか無いバイナリと `.nv_fatbin` の節が無いバイナリは 2 (`GX_E_NO_PTX`) で、種類の分からない中身と、大きさが image の外まで伸びる中身は 3 (`GX_E_FATBIN`) で終わる。作業ディレクトリのあとに渡したライブラリ (`libnccl.so` など) も同じように照らす。
