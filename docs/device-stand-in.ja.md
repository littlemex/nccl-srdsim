# デバイスの代役

[English](device-stand-in.md) | **日本語**

`src/device` は `libibverbs.so.1` と `libefa.so.1` を作る。EFA デバイスの無いホストで、rdma-core の同名のライブラリの代わりをする 2 つのライブラリである。手を加えていない libfabric の efa プロバイダは、rdma-core のものと同じようにこれを読み込み、EFA デバイスを見つけ、1 台のホストのプロセス同士で、SRD が許すとおり順番を入れ替えながらデータを運ぶ。そのため fabtests や efa プロバイダ自身のユニットテストのような libfabric より上のコードが、ハードウェア無しで本物の efa プロバイダの上で動く。NIXL が EFA デバイスをどう選ぶかも、記録した機種の配置の上で確かめられる。

[libfabric プロバイダ](libfabric-provider.ja.md) とは置き換える場所が違う。あちらは efa プロバイダを置き換え、こちらは efa プロバイダを残してその下を置き換える。どちらも、示せることは置き換えた部分の範囲に限られる。

## ビルドと実行

```bash
make -C src/device OUT="$HOME/srdsim-device"
export LD_LIBRARY_PATH="$HOME/srdsim-device:$LIBFABRIC_PREFIX/lib"
export FI_EFA_ENABLE_SHM_TRANSFER=0
fi_info -p efa
```

`LIBFABRIC_PREFIX` は efa プロバイダ付き (`--enable-efa=yes`) でビルドした libfabric である。ビルドには verbs と efadv のヘッダー (`libibverbs-dev`) が要る。Makefile はそのヘッダーに 9 組の任意の verbs と efadv の関数があるかを調べ、あるものについて代役の実装を作る。同じヘッダーでビルドしたプロバイダと合わせるためである。`CPPFLAGS=-I<dir>` を渡すと、ビルドするマシンのものではないヘッダー (たとえば EFA インストーラーが同梱する rdma-core のもの。`ci/gpu_ofi_nccl.sh` はこれを使う) で調べてビルドする。結果は `make -C src/device features` で表示できる。あるプロバイダのバイナリが使う verbs と efadv の記号がすべて定義されていることは、`ci/device_symbols.sh` が確かめる。`FI_EFA_ENABLE_SHM_TRANSFER=0` は、同じホストの 2 つのプロセスを共有メモリでなくデバイスでつなぐための設定である。

CI は `versions.env` が固定する libfabric のリリースでだけ動かしている。

## 設定

| 変数 | 既定値 | 働き |
|---|---|---|
| `SRDSIM_DEVICE_COUNT` | `1` | `SRDSIM_DEVICE_PCI` が無いときの EFA デバイスの数 (最大 32) |
| `SRDSIM_DEVICE_PCI` | `0000:00:10.0`, `0000:00:11.0`, ... | デバイスの PCI アドレスをカンマで区切って並べる。数もこれで決まる。`/sys` が L6 の代役ではなくそのホストのものであるホストでは、そのホストの EFA のアドレスにする。aws-ofi-nccl はそこからアドレスでデバイスを探す |
| `SRDSIM_DEVICE_NAMES` | `srdsim0`, `srdsim1`, ... | デバイスの名前を、同じ順にカンマで区切って並べる。そうしたホストでは、そのホストの EFA デバイスの名前にする。aws-ofi-nccl は `/sys/class/infiniband/名前/` を読む |
| `SRDSIM_MODE` | `srd` | `srd`: デバイスの context ごとに、待っている仕事と、RDMA の操作ごとの塊を、一定の範囲の中で乱順に送る。`inorder`: 待ち行列に入った順に送る |
| `SRDSIM_SEED` | プロセス ID から | context ごとの `srd` の選び方の種。選び方は時間の進み方にも依るので、同じ種でも実行をそのままは再現しない |
| `SRDSIM_VERB_TIME` | `draw` | 制御の verb (CQ と QP を作って壊す、QP の INIT・RTR・RTS への遷移、メモリの登録と解除) が、仕事をする前に待つ時間。`draw`: 実機の EFA で記録した分位点 (`profile.h` の `SD_VERB_TIME_US`、0.2 から 0.5 ms) から、`SRDSIM_SEED` の系列で引いた時間。`median`: 毎回、記録の中央値。`off`: 待たない。待つのは呼んだスレッドだけ |
| `SRDSIM_RUN_DIR` | `/tmp/srdsim-EUID` | QP の socket を置くディレクトリ (79 バイトまで)。プロセス同士は同じディレクトリを使うときだけつながる。同じユーザーの 2 つの実行を出会わせたくなければ、別のディレクトリを指定する |
| `SRDSIM_EFA_DEVICE_CAPS` | `profile.h` を参照 | 報告する efadv の capability ビット |
| `SRDSIM_DEVICE_LOG` | 無し | オブジェクトを作る、変える、消す verbs の呼び出しと、すべてのフレームを stderr に記録する |
| `SRDSIM_DEVICE_STATS` | 無し | デバイスの context を閉じるときに 1 行追記する。扱ったフレームの数、同じ QP から同じ宛先への先の操作を追い越したフレームの数、順番を入れ替えて選んだ塊の数、GPU の代役のメモリから読んだバイト数 (`gpu_out`) とそこへ置いたバイト数 (`gpu_in`) |
| `SRDSIM_DEVICE_TRACE` | 無し | `tools/trace_check.py` がデバイスのモデルと照らし合わせる軌跡を書き出す |
| `SRDSIM_DEVICE_EVENTS` | 無し | `tools/device_monitor.py` がデバイスの約束を確かめるイベントの記録を追記する |

`profiles/` にある機種のデバイスを、その機種のアドレスと名前に置く値は、`tools/hwloc_xml.py --device-pci PROFILE` と `--device-names PROFILE` で得られる。

## 仕組み

デバイスの context ごとに 1 本のスレッド (agent) があり、ハードウェアが自分で行う仕事をする。出された仕事のフレームを送り、届いた send を出されている receive に置き、届いた RDMA を登録済みのメモリに置き、read に答え、完了を書く。QP はそれぞれ AF_UNIX のデータグラム socket を 1 つ持つ。socket は `SRDSIM_RUN_DIR` の中のファイルで、名前はデバイスと QP の番号から作る。これらはすべて `libibverbs.so.1` にあり、`libefa.so.1` は efadv の呼び出しをそこへ渡すだけである。そのため、どちらのライブラリを通っても、1 つのプロセスの中でデバイスの状態は 1 つだけになる。`ci/device_symbols.sh` がこれを確かめる。

- **順番。** `srd` では、次に送るフレームを、待っている先頭 16 件から選ぶ。RDMA の 1 つの操作の中の次の塊 (1 つ 32 KiB) も、まだ送っていない先頭 16 個から選ぶ。そのため 2 つの QP の間のメッセージも、1 つの操作の塊も、SRD が許すとおり順不同で届く。
- **メモリ。** ローカルの SGE も相手側の範囲も、その QP の保護ドメインに属し、そのアクセスを許す MR に収まるかを確かめ、MR の IOVA を通して実際のアドレスに直す。SGE が指すメモリは、仕事を出したときではなくそのフレームが出るときに読む。そのため、送られる前に書き換えたバッファは、デバイスから送ったときと同じく書き換えた内容で届く。インラインのデータは、その定義どおり仕事を出したときに写す。read の答えは、相手のメモリをキーを通して塊ごとに読む。GPU の代役 (`src/gpu`) のメモリは、その代役との契約 (`src/gpu/srdsim_gpu_contract.h`、[docs/emulation.md](emulation.md)) を通して登録する。`ibv_reg_mr` ならアドレスで、`SRDSIM_DEVICE_DMABUF=1` のときは `ibv_reg_dmabuf_mr` で DMA-BUF として登録する (この変数がなければ `ibv_reg_dmabuf_mr` は、DMA-BUF に対応しないカーネルと同じく `EOPNOTSUPP` で失敗する)。どちらの場合も、デバイスは GPU の代役が見せるホスト側の写しを通して GPU のメモリを読み書きする。
- **完了。** rdma-core の libefa に合わせている。`vendor_err` はデバイスの状態の値で、完了した RDMA read は `IBV_WC_SEND` として読める。`slid` は受け手が送り手に持つ AH の番号か `0xffff` で、送り手の GID は `slid` が `0xffff` のときだけ付く。仕事を出すときの検査も libefa と同じである。send には QP が RTS (か SQD) であることが要り、`sq_sig_all` が無ければどの WR も完了の通知を求めなければならず、受け付けるフラグは `IBV_SEND_SIGNALED` と `IBV_SEND_INLINE` だけで、待ち行列がいっぱいなら `ENOMEM` を返す。send は efa プロバイダと同じく `ibv_wr_*` で出す。`ibv_post_send` は `EOPNOTSUPP` を返す。
- **隔離。** `SRDSIM_RUN_DIR` はモード `0700` で作り、このユーザーが持ち主で他のだれも入れないときだけ使う。そのため他のユーザーは、QP の名前を先に押さえることも、QP に送ることもできない。さらにフレームは、送り元として名乗る QP の socket から、同じユーザーのプロセスが送ったものでなければならない。プロバイダが読む sysfs の木は、最初に必要としたプロセスが専用のディレクトリに作る。そのプロセスが起動したプロセスも同じ木を使い、最初のプロセスが正常に終わると消える。ほかの木を指す `SYSFS_PATH` は断る。

## しないこと

- **自分から失う、重ねる、遅らせることはしない。** フレームの順番は入れ替わるが、ちょうど 1 回届く。出されている receive が無い send と immediate data 付きの write は、receive が出るまで止めておかれる。送る側の QP の `IBV_QP_RNR_RETRY` が 7 より小さいとき (libfabric の efa プロバイダは 3 にする) は、装置自身の送り直しにかかる時間である 80 us (`SD_RNR_HOLD_US`) だけ待ち、それでも receive が無ければ RNR (status 10) で返す。p6-b200 では、receive の無い相手への send は `rnr_retry` が 0 から 6 のどれでも中央値 0.084 から 0.113 ms で RNR になる (`tests/device/rnr_time.c` で測定、[#81](https://github.com/littlemex/nccl-srdsim/issues/81))。そのためプロバイダの RNR の待ち直しと再送の経路が通る。ただし QP がある送り手の QP に一度も RNR を返していないうちは、その送り手のメッセージを 38.9 ms (`SD_RNR_FIRST_HOLD_US`) 待つ。p6-b200 では、新しいエンドポイントから receive の無い相手への最初の send は RNR になるまで 33.1 から 40.2 ms かかった (8 回の中央値 38.9 ms、#81) ためである。上限無しを表す 7 のときと、`IBV_QP_RNR_RETRY` が一度も設定されていない QP では、receive が出るまで上限無しに待つ。`SRDSIM_MODE=inorder` でも同じで、RNR のあとの送り直しは後のメッセージより遅れて届くため、順番を変えない装置としては RNR を返さない。プロバイダの再送と時間切れの経路は通らない。
- **CQ があふれると完了を落とす。** 入りきらない項目はあふれとして数え、失われる。代役のログにもそう出る。軌跡にはその完了が無くなるので、軌跡の検査はそれを拒否する。
- **direct のデータ経路は無い。** `efadv_query_cq` と `efadv_query_qp_wqs` は、ヘッダーにあれば定義するが `EOPNOTSUPP` を返す。そのため、デバイスのキューのリングを自分で書くプロバイダの `efa-direct` のデータ経路は動かない。`efa-direct` の fabric での試験は、verbs の呼び出しを通る経路を確かめる。
- **幅の広い作業要求、処理のヒント、完了カウンタは無い。** `efadv_get_max_sq_depth` は `inline_buf_size` までのインラインデータについて答え、それを超える要求は断る。`inline_buf_size_ex` が大きくないデバイスと同じである。`efadv_wr_set_processing_hints` は `EFADV_WR_EX_WITH_PROCESSING_HINTS` を付けて作った QP で受け付け、何も変えない。`ibv_query_comp_cntr_caps` と完了カウンタの呼び出しはすべて `EOPNOTSUPP` を返し、`EFADV_DEVICE_ATTR_CAPS_COMP_CNTR` も報告しないので、プロバイダは完了をソフトウェアで数える。これらの関数は、ヘッダーにあるとき (EFA インストーラが入れる rdma-core 65 以降) に定義する。
- **リンク速度は無い。** `ibv_query_port_speed` は、カーネルが答えないときの rdma-core と同じく `EOPNOTSUPP` を返す。呼び出し側は代わりに `ibv_query_port` の `active_speed` と `active_width` を使う (libfabric の EFA プロバイダは v2.8.0 から、ヘッダーにあればこれを呼ぶ。rdma-core 62 以降)。
- **UD の QP はデータを運ばない。** `efa-dgram` の fabric の準備に要るので作成と削除はできる。しかし受信の先頭に GRH が付くことも、配送が信頼できないことも再現していない。
- **1 台のホストだけ。** QP 同士は、1 台のホストの 1 つのディレクトリを通してつながる。
- **推測の値。** `profile.h` とコードで `assumed` と印を付けた上限と状態の値 (たとえば、だれも待っていない QP に送ったときの状態) は、まだハードウェアでの記録が無い ([#81](https://github.com/littlemex/nccl-srdsim/issues/81))。結果がそのどれかに依る試験は、デバイスの振る舞いではなく代役の選んだ値を確かめている。

## 確かめ方

以下はすべて、EFA デバイスの無いホストの CI で動く。`ci/efa_build.sh` の後に、検査の群ごとに別の step として動かす。`ci/efa_device.sh LIBFABRIC_SRC WORK` は、ビルドとすべての群を 1 回で動かし、どれが落ちたかを示す。代役が何もしなくても通ってしまいうる検査には、失敗しなければならない対照を付けている。

| 検査 | 示すこと | 対照 |
|---|---|---|
| `ci/efa_unit_tests.sh`: libfabric の efa ユニットテスト | プロバイダのオブジェクトの作成と破棄、エラーの扱いが代役の上で動く。この libfabric のビルドではプロバイダのデータ経路がテスト用の代わりに置き換わるので、データの移動については何も示さない。失敗とスキップはすべて `tests/efa_unit/expected` か `tests/efa_unit/skipped` に理由と共に載っているものでなければならない。登録されたテストはすべて走らなければならず、クラッシュや時間切れは失敗になる | 代役無しでは `tests/efa_unit/device_free` のテストだけが通る。使用中の CQ を「消した」と報告する代役では、その決まりを確かめる上流のテスト 1 件だけが「通る」から「落ちる」に変わる |
| `ci/efa_fabtests.sh`: `-v` 付きの fabtests | メッセージ、タグ付きメッセージ、RMA の write、データ付き write、read が、手を加えていないプロバイダを通して `efa` の fabric で正しいデータを運ぶ。`efa-direct` ではメッセージ、write、read。`ci/fi_on_device.sh` は、このプロジェクト自身のプロバイダ向けの試験 (`test_fi_transfer`、`test_fi_multipeer`) もこの上で動かす | |
| `ci/device_order.sh`: `tests/device/msg_order.c` | 代役のカウンターが順番を入れ替えたと示す中で、どの receive にもその位置に送ったメッセージが欠けずに入る (EFA-MSG-001) | 順番を戻さないように作ったプロバイダは、`srd` では順番の逆転を表す終了コードで失敗し、`inorder` では通る |
| `ci/device_order.sh`: `srd` での 1 MiB の write | 代役のカウンターが塊を入れ替えて選んだと示す中で、1 MiB の write が `-v` の確認を通る | 各塊を「順番どおりなら次が来る場所」に置く相手側は、`srd` では失敗し、`inorder` では通る |
| `ci/device_trace.sh`: 軌跡の検査 (`tools/trace_check.py`) | send と write について代役が起こした出来事の順番が `models/device/SrdDevice.tla` の振る舞いであり、確かめた操作がすべて完了まで届いている | write 1 つの ack を最後の place より前に動かした軌跡と、write を早く ack する代役は、ack の所で拒否される |
| `ci/device_ack.sh`: `tests/device/ack_first.c` | 受け手の CQ に receive の完了が届くのが遅くても、send は完了する。デバイスはメッセージを置いた時点で、receive の完了を入れる前に ack を返すので、完了を入れたことで起きたスレッドが ack を止めることはない | ack を完了の後ろに並べる代役は失敗する |
| `ci/device_rnr.sh`: `tests/device/rnr_answer.c`, `tests/device/rnr_time.c` | 送る側の `rnr_retry` に上限がある (libfabric の既定は 3) とき、receive の無い send は装置自身の送り直しにかかる時間のあと RNR で返され、それでもプロバイダの待ち直しと再送で全部のメッセージがちょうど 1 回届く。7 なら止めておかれ、RNR は返らない。RNR が返るまでの時間を本物の EFA の記録 (p6-b200 で中央値 0.084 から 0.113 ms、相手への最初の send は 33.1 から 40.2 ms) と比べる | `rnr_retry` によらず止めておく代役は失敗する |
| `ci/device_handshake.sh`: `tests/device/trigger_lost.c`, `tools/trigger_witness.py` | libfabric が handshake のトリガーを失う順番をわざと作る。相手の装置がトリガーを受け取った後、相手のプロバイダがそれを読む前に相手のエンドポイントが閉じると、トリガーを送った書き込みは完了も失敗もしない (libfabric の振る舞い、Issue #125)。装置のイベントで、相手の QP が壊される前にトリガーが相手の受信キューに届き、相手が何も送らなかったことを確かめる。相手が CQ を読めば書き込みは完了する。 |
| `ci/device_monitor.sh`: `tests/device/msg_order.c`、`tests/device/destroy_queued.c`、`tests/device/destroy_acked.c` に `tools/device_monitor.py` | 代役が `SRDSIM_DEVICE_EVENTS` に書くイベントの記録で、デバイスの約束を確かめる。受け付けた操作はどれもちょうど 1 回で終わる (完了するか、理由を書いて捨てる)。受け手は receive の完了を入れる前に ack を返す。QP を壊した後に、その QP で完了するものは無い。`destroy_queued` は受け手を止めるので、壊すときには必ず書き込みがキューに残っており、monitor はそれが起きたことを求める。QP を壊したことは、その QP のソケットに届いていたフレームを処理した後に記録する。本物のデバイスは packet を届いたときに受け取るからである。`destroy_acked` は `-DSD_TEST_ACK_QUEUED_AT_DESTROY` で作った代役の上で、壊すたびに書き込みの ack がソケットに溜まった状態にし、monitor はそこで完了したものがあることを求める | 完了の後に ack を返す代役、壊すときにキューの書き込みを捨てる代役、ソケットに届いていたフレームより先に壊したことを記録する代役、空の記録は、どれも毎回失敗する |
| `ci/device_verb_time.sh`: `tests/device/verb_time.c` | 制御の verb がそれぞれ実機の EFA と同じだけ時間をかける。引いた時間では、どの verb の中央値も記録の p10 から p90 の間に入る。中央値で待たせると、どの verb も記録の中央値から 40 us 以内に入る。対照として、待ちを切るとどの中央値も 60 us 未満になる |
| `ci/device_peer_errors.sh`: `tests/device/write_to_closed.c` | 相手が endpoint を閉じた後、または登録だけを外した後の書き込みと、受け手が一度も登録していない送り手からの書き込みが、同じプログラムで本物の EFA が返したエラーで、同じ順に終わる。endpoint を閉じた後は QP なし (9)、登録を外した後は相手の登録が無効 (7)、`efa-direct` で受け手の QP が生きているときは相手側にアドレスハンドルなし (14)。RDMA の書き込みと読み出しは、受け手の PD が送り手のアドレスハンドルを持つときだけ届く。send には要らない | どの送り手からの RDMA も届けてしまう代役は、送り手を知らない場合のすべてで失敗する |
| `ci/device_isolation.sh` | 別のユーザーとして動かした client は、このユーザーの QP のディレクトリを使えず、転送は終わらない。パスワード無しの sudo があるときだけ動く | |
| `ci/nixl_topology.sh` | `versions.env` が挙げる NIXL のコミットで、`profiles/` の機種の配置の上で NIXL が GPU ごとに選ぶ EFA デバイスと、rail manager が作る rail を、libfabric が NIXL のヒントに対して出すものと突き合わせる。ここでは NIXL を通るデータは動かない | EFA デバイスの NUMA ノードを入れ替えると、選び方もそれに従わなければならない |
| `ci/models.sh` | デバイスのモデルで、禁止の不変条件が成り立ち、許可の証人に到達できる。QP を壊した後、その QP に投げたどの操作にも記録される結果はちょうど一つだけであり、記録が一つも残らずに終わることも、通常の完了と壊した側の記録の両方が残って終わることもないという約束も含む (EFA-QPD-001、`models/device/SrdDeviceDestroy.tla`)。壊す処理が必ず終わるとまでは主張しない。プロバイダの並べ替えバッファのモデルが、順番どおりに渡し、取り残しを出さない | 守りを 1 つずつわざと外すと、それが守る性質だけを確かめたときにその性質が破れる |

軌跡の検査が確かめる範囲は、名前より狭い。代役が報告する出来事 (post、place、match、ack、完了) の順番がモデルの許す順番であることを、送る QP と受ける QP の組ごとに最初の send と write 40 件について確かめる。read とエラーで終わった操作は除き、確かめた操作には完了を求める。データと完了の中身は見ない。モデルの保証は `spec/efa.toml` の記録から取った前提であり、ハードウェアについての結論ではない。
