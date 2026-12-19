# NumPy / CuPy 対応表（総合ガイド）

[English](numpy-mapping.md) | 日本語

このガイドは、mruby GPU 系 5 gem すべてにわたる NumPy・CuPy・SciPy・matplotlib・Pillow・OpenCV・Python 標準ライブラリとの対応を 1 か所にまとめ、高速化のポイント、注意点、および各行を裏付けるテストを記載したものです。

## 各 gem の詳細リファレンス

各 gem は自身のコードと README の隣に、それぞれの詳細な対応表を持っています。

- `mruby-gpu-runtime` — デバイス選択、バッチ処理・同期、メモリプールと GC、プロファイリング、ベンチマーク、帯域幅測定、カウンタ（このリポジトリ。詳細は [README](../README.md)）
- [`mruby-gpu-narray/docs/numpy-mapping.md`](https://github.com/yujiteshima/mruby-gpu-narray/blob/main/docs/numpy-mapping.md) — dtype、配列生成、変換、`.npy`、shape、スライス、算術、リダクション、FFT・窓関数、複素数配列
- [`mruby-gpu-kernel/docs/numpy-mapping.md`](https://github.com/yujiteshima/mruby-gpu-kernel/blob/main/docs/numpy-mapping.md) — `GPU.fuse`、`map`/`map2`、`GPU.kernel`、融合リダクション、制御構文、インデックス、AOT 事前コンパイル、`GPU::RawKernel`
- [`mruby-gpu-image/docs/numpy-mapping.md`](https://github.com/yujiteshima/mruby-gpu-image/blob/main/docs/numpy-mapping.md) — カラーマップ、PNG エンコード／出力、`gaussian_filter`、`zoom`、`correlate`、`convolve`
- [`mruby-gpu-camera/docs/numpy-mapping.md`](https://github.com/yujiteshima/mruby-gpu-camera/blob/main/docs/numpy-mapping.md) — V4L2 および生 YUYV ファイルからの `GPU::UInt8` キャプチャ

> **検証基準コミット:** 以下のテスト記載はすべて次の `origin/main` で確認済みです。
> `mruby-gpu-runtime@617fd02`、`mruby-gpu-narray@a20a1a7`、`mruby-gpu-kernel@6783b66`、`mruby-gpu-image@962475a`、`mruby-gpu-camera@6608b06`

> **共通ルール:**
> - **`[]=` を除く破壊的（in-place）操作はありません:** 演算子、`reshape`、スライス、`cast`、`real`/`imag`、画像フィルタはすべて新しい GPU 配列を返します。中間バッファと余分なディスパッチを減らすには `GPU.fuse` / `GPU.kernel` を使ってください。
> - **デフォルトは遅延バッチ実行:** ディスパッチは全 gem 共有の 1 つのバッチに蓄積され（`GPU.sync_mode == :deferred`、1 バッチあたり最大 256 ディスクリプタセット）、ホスト側での読み出し・`GPU.sync`・バッチ上限のいずれかでまとめて送信されます。
> - **float32 精度:** `float64`・`int64`・`complex128` はありません。浮動小数点配列は `float32`（`GPU::SFloat`）、複素数配列は `complex64`（`GPU::SComplex`）です。
> - **バッファプールと GC:** 解放されたバッファはランタイムのプールに待機し（32 ビットワード単位のサイズと usage が一致するもの、最大 `pool_limit` バイトかつ 4096 個まで）、同じサイズの一時配列を作るループでドライバへの確保・解放呼び出しを回避します。

---

## 1. ランタイム・デバイス・同期・メモリ・プロファイリング (`mruby-gpu-runtime`)

| NumPy / CuPy | mruby | 高速化のポイント | 注意点 | 裏付けテスト |
|---|---|---|---|---|
| `cp.cuda.runtime.getDeviceCount()` / デバイス一覧 | `GPU.devices` | Vulkan を起動しないため、デバイス選択前に安全に確認できます。 | 並び順は Vulkan の列挙順であり環境・ドライバで変わり得ます。`{index:, name:, type:}` の Hash 配列を返します。 | `mruby-gpu-runtime`: `test/runtime_test.rb` (`choosing the device, before it starts`: `"GPU.devices is a non-empty Array"`, `"each device has its index, a name and a type"`, `"GPU.devices does not start the device"`) |
| `cp.cuda.Device(i).use()` | `GPU.device = index_or_name`（または環境変数 `MRUBY_GPU_DEVICE`） | インデックスよりデバイス名（大小文字無視の完全一致／部分一致）の指定を推奨。最初の GPU 操作より前に呼び出してください。 | Vulkan 起動後の別デバイスへの変更はできません（`GPU::Error`）。一致しない名前は `ArgumentError`、不正な `MRUBY_GPU_DEVICE` は `GPU::DeviceError`。 | `mruby-gpu-runtime`: `test/runtime_test.rb` (`choosing the device, before it starts`: `"a device is chosen by index"`, `"a device is chosen by its name"`, `"a name matches without regard to case, and as a part of the device's name"`; `the device in use`: `"the device is the one MRUBY_GPU_DEVICE names"`) |
| `cp.cuda.runtime.getDeviceProperties(i)` | `GPU.info`, `GPU.device_name`, `GPU.info[:features]` | 起動時に一度だけ `:features`（`:storage_8bit`, `:timestamp_query`, `:subgroups`, `:memory_budget`）を確認します。 | Vulkan デバイスを起動します。`:type` は `:integrated` / `:discrete` / `:virtual` / `:cpu` / `:other`。 | `mruby-gpu-runtime`: `test/runtime_test.rb` (`features`, `device information`) |
| *(NumPy/CuPy 固有の上限なし。CUDA は空き VRAM を参照)* | `GPU.info[:max_storage_buffer_size]` | 移植性のため各バッファは 128 MiB（Vulkan 保証値）以内に保つのが安全です。それ以上はドライバ依存（`maxStorageBufferRange`）。 | 32 ビットワード単位で検証し、超過時は確保前に `ArgumentError`。MoltenVK（`4294967295`）での最大サイズは `4294967292` バイト。 | `mruby-gpu-runtime`: `test/runtime_test.rb` (`device information`, `the largest storage buffer`); `test/spinel/test/storage_limit_test.rb` |
| `cp.cuda.Stream.null.synchronize()` / `cp.cuda.Device().synchronize()` | `GPU.sync` | バッファ読み出しなしで完了待ちが必要なときだけ呼び出し、通常は遅延バッチにまとめて送信させます。 | 未実行のディスパッチがなければ `nil` を返します。全 gem 共有のバッチをフラッシュします。 | `mruby-gpu-runtime`: `test/runtime_test.rb` (`the batch, with nothing recorded`; `dispatch into the batch`: `"gpu_rt_sync runs everything"`); `test/spinel/test/gpu_test.rb` |
| `CUDA_LAUNCH_BLOCKING=1` *(相当)* | `GPU.pending`, `GPU.sync_mode`, `GPU.sync_mode = :deferred \| :eager` | 連鎖処理が 1 回で送信されるようデフォルト `:deferred` のままにします。`:eager` はデバッグやエラー箇所特定時のみ使用してください。 | `:eager` を設定すると未実行バッチが即座に送信されます。未知のモードは `ArgumentError`。 | `mruby-gpu-runtime`: `test/runtime_test.rb` (`sync mode`; `dispatch into the batch`: `":eager runs a dispatch before gpu_rt_dispatch returns"`); `test/spinel/test/gpu_test.rb` |
| `cp.get_default_memory_pool().used_bytes()` / `total_bytes()` / `set_limit()` | `GPU.memory`, `GPU.gc_threshold=`, `GPU.memory_limit=`, `GPU.pool_limit=` | バッファプールを有効（デフォルト `pool_limit` = `gc_threshold`）のままにし、ループ内の同サイズ確保でドライバ呼び出しを避けます。`gc_threshold=` / `pool_limit=` はメモリ圧迫を実測したときのみ調整してください。 | `GPU.memory` はデバイスを起動しますが setter は起動しません。`GPU.memory_limit=` はプール内バッファも合算し、設定時にプールを空にします。`pool_limit = 0` でプール無効、`gc_threshold = 0` で早期 GC 無効（OOM 時リトライは維持）。 | `mruby-gpu-runtime`: `test/runtime_test.rb` (`buffer memory: GPU.memory, GPU.gc_threshold=, GPU.memory_limit=, GPU.pool_limit=`, `memory and the GC`, `the pool`) |
| `cp.cuda.runtime.CUDARuntimeError` / `ValueError` | `GPU::Error` (`DeviceError`, `OutOfMemoryError`, `UnsupportedError`, `CompileError`), `GPU::ShapeError < ArgumentError` | `:eager` に切り替えるのではなく、`GPU::OutOfMemoryError` を捕捉して参照解放とリトライで対処します。 | `GPU::Error` の親は `RuntimeError` ではなく `StandardError` です。引数誤りは従来どおり `ArgumentError` / `TypeError`。 | `mruby-gpu-runtime`: `test/runtime_test.rb` (`the exception classes`, `errors`); `test/spinel/test/errors_test.rb` |
| `cupyx.profiler.time_range` / Nsight Systems / Chrome trace | `GPU.profile(timestamps: true, bandwidth: false) { ... }`, `GPU.profiling?`, `#table`/`#to_s`, `#trace`, `#write_trace(path)`, `#dispatches`, `#waits`, `#transfers`, `#fusion_suggestions`, `#counters`, `#measured_bandwidth`, `#clock`, `#time_us` | 非プロファイル時はメモリ確保・時計読み出しゼロ。`#fusion_suggestions` で連続する要素ごと演算を見つけて `GPU.fuse` へ統合し、`#write_trace` を Perfetto で開いて待機と転送を確認します。 | mruby 専用（Spinel 未対応）。入れ子プロファイルは外側の時計を共有します。`timestamps: false` や `timestamp_query` 非対応（および不具合のある KosmicKrisp のタイムスタンプ）では `:cpu` 時計にフォールバックします。`bandwidth: true` は未測定ならブロック前に `GPU.measure_bandwidth` を実行します。 | `mruby-gpu-runtime`: `test/runtime_test.rb` (`the profiler, with nothing dispatched`, `the profiler`, `profiler features (#10): source lines, fusion, benchmark, bandwidth, counters`) |
| `cupyx.profiler.benchmark(func, args, n_repeat=100, n_warmup=5)` | `GPU.benchmark(n: 100, warmup: 5, timestamps: true) { ... }` | パイプライン生成やプール準備を計測から除くため必ず `warmup:` を入れます。CPU / GPU 双方の統計（`:mean_us`, `:stddev_us`, `:median_us`, `:min_us`, `:max_us`, `:times_us`）を併せて確認します。 | `GPU.profile` 内では呼べません（`ArgumentError`）。タイムスタンプ無効・非対応・異常時は `:gpu` が `nil`。`n >= 1`, `warmup >= 0`。 | `mruby-gpu-runtime`: `test/runtime_test.rb` (`the profiler, with nothing dispatched`: `"GPU.benchmark on a block with no GPU work returns CPU stats and nil GPU stats"`; `profiler features (#10)`: `"GPU.benchmark measures CPU mean/spread and GPU time when timestamps are available"`, `"GPU.benchmark(timestamps: false) reports nil GPU time and :cpu clock"`) |
| *(手動の `a.copy()` 計測 / `nvidia-smi`)* | `GPU.measure_bandwidth(bytes: 4 << 20, iterations: 10, timestamps: true)`, `GPU.measured_bandwidth` | 1 度実行（または `GPU.profile(bandwidth: true)`）すると、実デバイスの `vkCmdCopyBuffer` 実測 SI GB/s（`10^9 B/s`）を基準に `:bandwidth_ratio` が算出されます。 | デバイス終了まで中央値をキャッシュし、理論ピーク値を捏造しません。1 反復あたり一時バッファ間で `2 * bytes` を転送します。`GPU.profile` 内では呼べません。 | `mruby-gpu-runtime`: `test/runtime_test.rb` (`the profiler, with nothing dispatched`: `"GPU.measured_bandwidth is nil before GPU.measure_bandwidth runs"`; `profiler features (#10)`: `"GPU.measure_bandwidth returns measured copy bandwidth and caches it"`, `"GPU.measure_bandwidth(timestamps: false) uses CPU wall time"`) |
| CUPTI / Nsight Compute *(利用可否の確認のみ)* | `GPU.counters` | カウンタ情報を期待する前に、ドライバが `VK_KHR_performance_query` を公開しているか確認する用途に使います。 | メタデータ確認のみで `:sampling` は常に `false`。lavapipe や MoltenVK では `:supported` が `false`・`:counters` が空となり、実ハードウェアカウンタでの列挙はここでは検証できていません。 | `mruby-gpu-runtime`: `test/runtime_test.rb` (`the profiler, with nothing dispatched`: `"GPU.counters reports VK_KHR_performance_query honestly"`, `"#table reports hardware counter status"`) |

---

## 2. dtype (`mruby-gpu-narray`)

| NumPy / CuPy | mruby | 高速化のポイント | 注意点 | 裏付けテスト |
|---|---|---|---|---|
| `np.float32` / `cp.float32` | `GPU::SFloat` | GPU ネイティブの 32 ビット幅（4 バイト/要素）。FFT、浮動小数リダクション、`mruby-gpu-image` フィルタの標準型。 | 唯一の浮動小数点 dtype（`float64` / `float16` 非対応）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`construction / host transfer`, `dtype classes`) |
| `np.uint8` / `cp.uint8` | `GPU::UInt8` | `SFloat` の 1/4 のメモリ帯域。カメラ画像や PNG 出力は浮動小数計算が必要になるまで `UInt8` のまま保持します。 | ストレージバッファ上では 32 ビットワードにパックされます。演算は 256 でラップします。 | `mruby-gpu-narray`: `test/narray_test.rb` (`dtype classes`, `integer arithmetic`) |
| `np.uint16` / `cp.uint16` | `GPU::UInt16` | 16 ビットセンサ／深度バッファで `SFloat` の 1/2 のメモリ帯域。 | 32 ビットワードにパックされます。演算は 65536 でラップします。 | `mruby-gpu-narray`: `test/narray_test.rb` (`dtype classes`, `integer arithmetic`) |
| `np.int32` / `cp.int32` | `GPU::Int32` | ネイティブ 32 ビットワード配置でパック負荷がありません。 | 演算は 32 ビットでラップします（`int64` 非対応）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`dtype classes`, `integer arithmetic`) |
| `np.complex64` / `cp.complex64` | `GPU::SComplex` | 8 バイト/要素のインタリーブ `[re, im]` `float32`。FFT・乗算・IFFT を GPU 上に留めます。 | 最大 3 次元（4 次元目が `[re, im]`）。`complex128` 非対応。`.new`・`#fill`・`#[]=` はありません。 | `mruby-gpu-narray`: `test/narray_test.rb` (`complex arrays`, `3-D SComplex (backed by 4-D float32 buffer)`) |
| `a.dtype` | `a.class` | コストゼロ（ホスト側メタデータ）。 | Numo と同様にクラスが dtype を表します。 | `mruby-gpu-narray`: `test/narray_test.rb` (`dtype classes`) |

---

## 3. 配列の生成 (`mruby-gpu-narray`)

| NumPy / CuPy | mruby | 高速化のポイント | 注意点 | 裏付けテスト |
|---|---|---|---|---|
| `np.empty((480, 640), np.float32)` / `cp.empty(...)` | `GPU::SFloat.new(480, 640)`（または `.new([480, 640])`） | 初期化ディスパッチなしで最速。ワードサイズが一致するプール済みバッファを再利用します。 | 中身は未定義（プールに残った前回値の場合あり）。1〜4 次元。`GPU::SComplex.new` は `TypeError`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`two-dimensional constructors, to_a and inspect`, `dtype classes`) |
| `np.zeros((3, 4), np.int32)` / `cp.zeros(...)` | `GPU::Int32.zeros(3, 4)` | 遅延バッチに記録されます（即時待ちなし）。 | 1〜4 次元。要素数は `uint32` と `max_storage_buffer_size` の範囲内。 | `mruby-gpu-narray`: `test/narray_test.rb` (`construction / host transfer`, `two-dimensional constructors, to_a and inspect`) |
| `np.ones((3, 4), np.uint8)` / `cp.ones(...)` | `GPU::UInt8.ones(3, 4)` | 遅延バッチに記録されます。 | `zeros` と同じ shape・サイズ制限。 | `mruby-gpu-narray`: `test/narray_test.rb` (`construction / host transfer`, `two-dimensional constructors, to_a and inspect`) |
| `np.array([[1, 2], [3, 4]], np.uint8)` / `cp.array(...)` | `GPU::UInt8.cast([[1, 2], [3, 4]])` または `GPU::UInt8[[1, 2], [3, 4]]` | ホットループ内で巨大な Ruby 入れ子 `Array` をアップロードしないこと。GPU 上で生成（`seq`, `GPU.fftfreq`, `GPU.fuse`）するか `frombuffer` / `load_npy` を使います。 | ホストからデバイスへコピー。範囲外の整数はラップ（NumPy 2 は `OverflowError`）。整数配列への Float はゼロ方向切り捨て・飽和（NaN → 0）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`construction / host transfer`, `host values into integer arrays`, `two-dimensional constructors, to_a and inspect`) |
| `np.arange(n, dtype=np.float32)` / `cp.arange(...)` | `GPU::SFloat.new(n).seq`（`seq(start, step)`） | ホスト転送なしの 1 ディスパッチで GPU 上に生成。`GPU.fuse` 内で `index`/`row`/`col` を使えば配列確保自体を省けます。 | 多次元では row-major 順。整数 dtype ではラップし、Float の `step` は切り捨てられます。 | `mruby-gpu-narray`: `test/narray_test.rb` (`construction / host transfer`, `dtype classes`, `host values into integer arrays`) |
| `np.full((2, 3), 7, np.uint8)` / `cp.full(...)` | `GPU::UInt8.new(2, 3).fill(7)` | 遅延バッチ内で GPU 実行。 | 整数 dtype では整数はラップ、Float は切り捨て・飽和。`SComplex#fill` は `NoMethodError`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`construction / host transfer`, `host values into integer arrays`, `complex arrays`) |
| `np.frombuffer(b, np.float32, count=-1, offset=0)` / `cp.frombuffer(...)` | `GPU::SFloat.frombuffer(b, count: -1, offset: 0)` | 要素ごとの Ruby オブジェクトを作らず連続バイナリを 1 回でコピー。 | ホストバイトオーダーでコピー（ビューではない）。`GPU::SComplex`（8 バイト/要素）を含む全 dtype と埋め込み NUL に対応。任意バイトオフセット可。`count: -1` では残バイト数が要素サイズの倍数であること。 | `mruby-gpu-narray`: `test/narray_test.rb` (`run_3d_slice_assign_frombuffer_tests`: `"UInt8.frombuffer"`, `"SFloat.frombuffer with embedded NULs"`, `"SComplex.frombuffer"`, `"frombuffer copies bytes"`) |

---

## 4. 変換とホスト転送 (`mruby-gpu-narray`)

| NumPy / CuPy | mruby | 高速化のポイント | 注意点 | 裏付けテスト |
|---|---|---|---|---|
| `a.astype(np.float32)` / `cp` | `GPU::SFloat.cast(a)` または `a.cast_to(GPU::SFloat)` | 遅延バッチ内の 1 ディスパッチ。一時配列を消すには `GPU.kernel` / `GPU.fuse` 内で `float(x)` / `uint8(x)` に融合します。 | 同じ dtype でも常にコピーを作成します。`GPU::SComplex` は渡せません（`TypeError`）。`#real` / `#imag` を使ってください。 | `mruby-gpu-narray`: `test/narray_test.rb` (`cast between dtypes`) |
| `a.astype(np.uint8)`（整数から） | `GPU::UInt8.cast(a)` | 1 ディスパッチ。カーネル内では `uint8(x)` で融合可能。 | NumPy と同様に下位ビットを保持（ラップ：`300` → `44`）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`cast between dtypes`: `"Int32 -> UInt8 wraps"`, `"UInt16 -> UInt8 wraps"`) |
| `a.astype(np.uint8)`（浮動小数から） | `GPU::UInt8.cast(a)` | 1 ディスパッチ。カーネル内では `uint8(x)` で融合可能。 | ゼロ方向切り捨て・範囲飽和・NaN → `0`（`300.7` → `255`）。NaN を除き `np.clip(a, 0, 255).astype(np.uint8)` と一致。 | `mruby-gpu-narray`: `test/narray_test.rb` (`cast between dtypes`: `"SFloat -> UInt8 saturates"`, `"SFloat -> UInt16 saturates"`, `"SFloat -> Int32 saturates"`) |
| `a.tolist()`（CuPy は `a.get()`） | `a.to_a` | 計算は GPU に留め、最終結果だけ `to_a` を呼びます。確認や出力は `head(k)` や `GPU::Image.write_png` を優先します。 | バッチ待機とホストマップが発生し、全要素の入れ子 Ruby Array を確保します。整数配列は Integer を返します。 | `mruby-gpu-narray`: `test/narray_test.rb` (`construction / host transfer`, `dtype classes`, `deferred submission`) |
| `a.flat[:k].tolist()` | `a.head(k)` | 入れ子配列全体を作らず先頭 `k` 要素だけをフラットな Array として取得します。 | `a` に触れるバッチの完了待機は発生します。 | `mruby-gpu-narray`: `test/narray_test.rb` (`construction / host transfer`, `dtype classes`, `complex arrays`) |
| `a[i, j].item()` | `a[i, j]` | Ruby ループ内での連続呼び出しを避けます（毎回バッチ待機し得ます）。まとめて読むなら `to_a`、判定は GPU 上で行います。 | ホストで読み出し。各次元につき 1 つのインデックスが必要です。 | `mruby-gpu-narray`: `test/narray_test.rb` (`slicing`: `"a[i, j] reads one element"`, `"a[-1, -1] reads the last element"`) |

---

## 5. `.npy` ファイル (`mruby-gpu-narray`)

| NumPy / CuPy | mruby | 高速化のポイント | 注意点 | 裏付けテスト |
|---|---|---|---|---|
| `np.save("a.npy", a)` / `cp.save("a.npy", a)` | `a.save_npy("a.npy")` | 要素ごとの Ruby 変換なしの単一バイナリ書き込み。 | v1.0 形式で NumPy とバイト一致。一時ファイル経由で置換するため失敗時も既存ファイルを壊しません。パスはそのまま使用（`.npy` を自動付与しません）。`a` を返します。 | `mruby-gpu-narray`: `test/narray_test.rb` (`.npy files`: `"save_npy #{name}: the bytes that numpy.save writes"`, `"save_npy of a pending result"`); `test/spinel/test/npy_test.rb` |
| `np.load("a.npy")` / `cp.load("a.npy")` | `GPU::NArray.load_npy("a.npy")` | バイナリ本体を GPU バッファへ直接ロード（パイプも可）。 | リトルエンディアン・C 順の `float32`, `uint8`, `uint16`, `int32`（1〜4 次元）および `complex64`（1〜3 次元）、`=f4`、1 列分の Fortran 順に対応。`float64` / `int64` / `bool` / ビッグエンディアン / 多次元 Fortran 順は `GPU::NpyError`（Python 側で `.astype(np.float32)` してから保存）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`.npy files`: `"load_npy #{name}: the class"`, `"load_npy: Fortran order of shape ..."`, `what the gem cannot hold`); `test/spinel/test/npy_test.rb` |
| `np.load("a.npy")`（`dtype == np.float32` 確認） | `GPU::SFloat.load_npy("a.npy")` | 変換コストゼロで直接ロード。 | ファイルの dtype が異なると `TypeError`（暗黙変換なし）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`.npy files`: `"GPU::SFloat.load_npy of float32"`, `"GPU::SFloat.load_npy of uint8 -> TypeError"`) |
| `np.load("a.npy").astype(np.float32)` | `GPU::SFloat.cast(GPU::NArray.load_npy("a.npy"))` | GPU 上で 1 回の遅延ディスパッチで変換。 | 実数 dtype 専用。`GPU::SComplex` は `#real` / `#imag` を使用。 | `mruby-gpu-narray`: `test/narray_test.rb` (`cast between dtypes`: `"cast of an SComplex -> TypeError"`, `.npy files`) |
| `np.save("z.npy", z)` (`complex64`) | `z.save_npy("z.npy")` / `GPU::SComplex.load_npy("z.npy")` | 実部・虚部を分けずにそのままバイナリ往復。 | 1〜3 次元のみ。`complex128` は `GPU::NpyError`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`.npy files`: `"GPU::SComplex.load_npy of complex64"`, `"save_npy of a spectrum round-trips"`) |

---

## 6. shape とスライス (`mruby-gpu-narray`)

| NumPy / CuPy | mruby | 高速化のポイント | 注意点 | 裏付けテスト |
|---|---|---|---|---|
| `a.shape` | `a.shape` | コストゼロ（ホスト側メタデータ）。 | Array を返します（外側次元から）。`SComplex` は末尾の `2` を除いた複素要素数を返します。 | `mruby-gpu-narray`: `test/narray_test.rb` (`shape metadata`, `two-dimensional constructors, to_a and inspect`, `complex arrays`) |
| `a.ndim` | `a.ndim` | コストゼロ（ホスト側メタデータ）。 | 実数は 1〜4、`SComplex` は 1〜3。 | `mruby-gpu-narray`: `test/narray_test.rb` (`shape metadata`, `complex arrays`) |
| `a.size` | `a.size`, `a.length` | コストゼロ（ホスト側メタデータ）。 | 要素数（`SComplex` は複素要素数）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`shape metadata`, `complex arrays`: `c8.length`) |
| `a.reshape(2, 3)` | `a.reshape(2, 3)` | 遅延バッチに記録されます。ブロードキャストで済む場合は内ループでの冗長な `reshape` を避けます。 | 常に GPU 上のコピー（NumPy はビュー）。要素数不一致は `GPU::ShapeError`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reshape`) |
| `a.reshape(2, -1)` | `a.reshape(2, -1)` または `a.reshape(2, nil)` | `reshape` と同様。 | 推論できる次元（`-1` または `nil`）は 1 つだけ。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reshape`: `"reshape(2, -1) infers an extent"`, `"reshape(nil, 2) infers an extent"`) |
| `a.ravel()` | `a.reshape(a.size)` | `reshape` と同様。 | ビューではなく GPU コピー。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reshape`: `"reshape back to one dimension"`) |
| `img[112:368, 192:448]` | `img[112...368, 192...448]` | 遅延バッチの 1 ディスパッチ。FFT やフィルタの前に切り出すことで後段の画素数を減らせます。 | GPU コピーを返します（NumPy はビュー）。範囲外は `RangeError`（NumPy はクリップ）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`slicing`, `Example 1's path`) |
| `a[2:, :3]` | `a[2.., ...3]` | 1 ディスパッチ。 | 同じコピーおよび `RangeError` の仕様。 | `mruby-gpu-narray`: `test/narray_test.rb` (`slicing`) |
| `a[-2:, :]` | `a[-2.., true]` | 1 ディスパッチ。 | `true` がその次元全体を表します。 | `mruby-gpu-narray`: `test/narray_test.rb` (`slicing`) |
| `a[3, :]` / `a[:, 3]` | `a[3, true]` / `a[true, 3]` | 1 ディスパッチ。 | 全次元分の指定が必須（2 次元の `a[3]` は `IndexError`）。整数指定はその次元を落とします。 | `mruby-gpu-narray`: `test/narray_test.rb` (`slicing`: `"an Integer drops its dimension: a row"`, `"an Integer drops its dimension: a column"`, `"too few indices -> IndexError"`) |
| `a[1:3] = x` | `a[1...3] = x` | ホストマップ書き込みでバッチをフラッシュするため、小さなスライス代入の繰り返しより GPU 演算／`GPU.fuse` を優先します。 | ライブラリ中**唯一の破壊的操作**。1〜4 次元実数配列のみ（`SComplex` は `NoMethodError`/`TypeError`）。`x` はスカラ、ブロードキャスト可能な実数 `GPU::NArray`、入れ子 `Array`（整数ラップ・Float 飽和・NaN → 0）。単一要素 `a[i, j] = v` はスカラ必須。空スライスは何もせず、`a[true, true] = a` は安全。 | `mruby-gpu-narray`: `test/narray_test.rb` (`run_3d_slice_assign_frombuffer_tests`: `Slice assignment: 1D / 2D / 3D / 4D`); `test/spinel/test/slicing_test.rb` |
| 3 次元配列 `(d, h, w)` | `GPU::SFloat.new(d, h, w)`（実数 1〜4D、複素数 1〜3D） | 軸指定演算（`axis:`）や `GPU.fuse` で 3 次元テンソル処理を 1 バッチにまとめます。 | `GPU::SComplex` は 3 次元まで（`GPU_CORE_MAX_DIMS` が 4 で末尾が `[re, im]` のため）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`run_3d_slice_assign_frombuffer_tests`: `3-D creation...`, `3-D arithmetic...`, `3-D SComplex...`) |

---

## 7. 算術とブロードキャスト (`mruby-gpu-narray`)

| NumPy / CuPy | mruby | 高速化のポイント | 注意点 | 裏付けテスト |
|---|---|---|---|---|
| `a + b`, `a - b`, `a * b` | `a + b`, `a - b`, `a * b` | 各演算子ごとに 1 ディスパッチ＋一時バッファ 1 個。2 つ以上の要素ごと演算の連鎖は `GPU.fuse`（1 ディスパッチ・中間配列ゼロ）に置き換えてください。 | 最大 4 次元の NumPy ブロードキャスト。整数はラップ。shape 不一致は `GPU::ShapeError`（`ArgumentError` のサブクラス）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`element-wise: array (op) array`, `broadcasting`, `integer arithmetic`) |
| `a / b`（浮動小数） | `a / b` | 前後の演算と `GPU.fuse` で融合します。 | `float32` IEEE 除算。 | `mruby-gpu-narray`: `test/narray_test.rb` (`element-wise: array (op) array`) |
| `a // b`（整数） | `a / b` | 前後の演算と `GPU.fuse` で融合します。 | 整数フロア除算（-∞ 方向丸め、Ruby `Integer#/` と同じ）。0 除算は警告なしで `0`、`INT32_MIN / -1` はラップ（NumPy の整数 `/` は浮動小数）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`integer arithmetic`) |
| `a * 2`, `a + 1` | `a * 2`, `a + 1` | `GPU.fuse { \|a, x, y\| a * x + y }` でスカラをプッシュ定数化（値変更時の再コンパイルなし）。 | **スカラは必ず右側**（`2 * a` は `TypeError`）。整数スカラは整数 dtype を維持。32 ビット範囲外の整数スカラは整数配列で `RangeError`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`scalar ops (array on the left)`, `errors`: `"scalar * narray -> TypeError"`, `integer arithmetic`) |
| `a * 0.5`（整数 `a`） | `a * 0.5` | 後続の浮動小数計算と `GPU.fuse` して中間 `SFloat` バッファを削減します。 | `GPU::SFloat` を返します（NumPy は `float64`）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`type promotion`) |
| `-a` | `-a` | 連鎖する場合は `GPU.fuse` に含めます。 | 符号なし型では NumPy と同様にラップ（`-UInt8[1]` → `255`）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`scalar ops (array on the left)`, `integer arithmetic`) |
| `u8 + u16`, `u8 + i32`, `u16 + i32`, `i32 + f32` | 同じ | 可能な限り狭い整数 dtype に留め、必要な箇所だけ昇格します。 | 順に `UInt16`, `Int32`, `Int32`, `SFloat` へ昇格（NumPy は `i32 + f32` で `float64`）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`type promotion`) |
| `f.reshape(1, 256) + f.reshape(256, 1)` | `f.reshape(1, 256) + f.reshape(256, 1)` | または `GPU.fuse { \|x, y\| ... }`（全 shape 共通の 1 シェーダ）。 | 出力 shape は `[256, 256]`。最大 4 次元。 | `mruby-gpu-narray`: `test/narray_test.rb` (`broadcasting`: `"f.reshape(1, 256) with f.reshape(256, 1)"`) |

---

## 8. リダクションとインデックス変換 (`mruby-gpu-narray`)

| NumPy / CuPy | mruby | 高速化のポイント | 注意点 | 裏付けテスト |
|---|---|---|---|---|
| `a.sum()` | `a.sum` | `a.sum { \|x\| expr }`（`mruby-gpu-kernel`）で要素ごとの式と総和を 1 ディスパッチに融合します。 | `SFloat` は Float、整数 dtype は厳密な Integer。スカラ返却のためバッチ待機が発生。空配列は `0` / `0.0`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reduction: sum / mean`, `sums`, `reductions along an axis...` / `test/fixtures/reduce_numpy.txt`) |
| `a.mean()` | `a.mean` | スカラ読み戻しを伴うためループ内での反復呼び出しを避けます。 | Float を返します。空配列は警告なしで `NaN`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reduction: sum / mean`, `reductions along an axis...` / `test/fixtures/reduce_numpy.txt`) |
| `a.max()`, `a.min()` | `a.max`, `a.min` | 式を変換してから求める場合は `GPU.kernel(reduce: :max)` / `:min` を使用します。 | `SFloat` は Float、整数は Integer。NaN を伝播し、`-0.0` と `0.0` の扱いは arm64 の NumPy と一致。空配列は `GPU::ShapeError`（NumPy は `ValueError`）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reductions along an axis...` / `test/fixtures/reduce_numpy.txt`) |
| `np.argmax(a)`, `a.argmin()` | `a.argmax`, `a.argmin` | GPU 上でリダクションし、ホストへは 1 つの整数のみ転送します。 | フラット配列での Integer インデックス。同値や NaN は先頭を採用。空配列は `GPU::ShapeError`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reductions along an axis...` / `test/fixtures/reduce_numpy.txt`) |
| `a.sum(axis=0)` | `a.sum(axis: 0)` | 2 次元以上では遅延バッチに留まります（読むまで待機なし）。 | `axis:` はキーワード引数必須。整数和は 32 ビットでラップする `Int32`（NumPy は `int64`/`uint64`）。1 次元はスカラ。空軸は `0`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reductions along an axis...` / `test/fixtures/reduce_numpy.txt`) |
| `a.mean(axis=1)` | `a.mean(axis: 1)` | 2 次元以上では遅延バッチに留まります。 | 常に `SFloat` を返します（NumPy は整数入力で `float64`）。空軸は `NaN`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reductions along an axis...`: `"mean(axis: 1) is recorded, not submitted"`, `test/fixtures/reduce_numpy.txt`) |
| `a.max(axis=0)`, `a.min(axis=0)` | `a.max(axis: 0)`, `a.min(axis: 0)` | 2 次元以上では遅延バッチに留まります。 | `a.class` を維持します。空軸は `GPU::ShapeError`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reductions along an axis...` / `test/fixtures/reduce_numpy.txt`) |
| `np.argmax(a, axis=1)`, `a.argmin(axis=1)` | `a.argmax(axis: 1)`, `a.argmin(axis: 1)` | 2 次元以上では遅延バッチに留まります。 | `Int32` を返します（NumPy は `int64`）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reductions along an axis...` / `test/fixtures/reduce_numpy.txt`) |
| `a.sum(axis=-1)` | `a.sum(axis: -1)` | `axis: 0` と同様。 | 負の軸は末尾から数えます。範囲外は `IndexError`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reductions along an axis...` / `test/fixtures/reduce_numpy.txt`) |
| `np.unravel_index(i, a.shape)` | `GPU.unravel_index(i, a.shape)` | 取得済みインデックスへのホスト算術のみで低コスト。 | Integer の Array を返します（NumPy はタプル）。配列入力時は次元ごとの Array の組。範囲外は `IndexError`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reductions along an axis...`: `"unravel_index(22, [7, 6])"` 等) |
| `np.unravel_index(np.argmax(r), r.shape)` | `GPU.unravel_index(r.argmax, r.shape)` | GPU 上で最大位置を求め、1 整数だけホストへ送ります。 | `argmax` および `unravel_index` と同じ注意点。 | `mruby-gpu-narray`: `test/narray_test.rb` (`reductions along an axis...`: `"unravel_index of it is its row and column"`) |

---

## 9. スペクトル／FFT・窓関数 (`mruby-gpu-narray`)

| NumPy / CuPy | mruby | 高速化のポイント | 注意点 | 裏付けテスト |
|---|---|---|---|---|
| `np.fft.fft(x)`（実数 1 次元 `x`） | `x.rfft` | 遅延バッチに留まるため、`magnitude` / `power_spectrum` と待機なしで連鎖できます。 | 要素数が **2 以上の 2 のべき乗** の 1 次元 `SFloat` 専用（それ以外は `GPU::ShapeError`）。`np.fft.rfft` の `n/2 + 1` と異なり全 `n` ビン（`GPU::SComplex`）を返します。 | `mruby-gpu-narray`: `test/narray_test.rb` (`spectral transform: rfft / magnitude / power_spectrum`, `rfft stays one-dimensional`) |
| `np.abs(np.fft.fft(x))[:k]` | `x.rfft.magnitude(k)` | 先頭 `k` ビンだけ GPU 上で振幅を計算します。 | `k` のデフォルトは `n / 2`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`spectral transform: rfft / magnitude / power_spectrum`) |
| `np.abs(np.fft.fft(x))[:k] ** 2` | `x.power_spectrum(k)` | 中間複素数配列を返さずに GPU 上で FFT→パワースペクトルを連続実行。 | `k` のデフォルトは `n / 2`。1 次元 2 のべき乗 `SFloat`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`spectral transform: rfft / magnitude / power_spectrum`) |
| `np.fft.fft2(img)` | `img.fft2` | 多段 FFT を 1 遅延バッチ内で実行。処理対象を 2 のべき乗サイズ（例 `256×256`）へ事前に切り出すと高速です。 | 2 次元 `SFloat`/`SComplex` で `[rows, cols]` ともに **2 のべき乗** 必須（`GPU::ShapeError`）。非正規化 `GPU::SComplex`。RMS 相対誤差 `1e-5` 以内。`s`/`axes`/`norm` 非対応。 | `mruby-gpu-narray`: `test/narray_test.rb` (`fft2 / ifft2 / fftfreq against NumPy`, `256 x 256, the size of Example 1`, `fft2 errors`) |
| `np.fft.ifft2(spec)` | `spec.ifft2` | `fft2` および周波数マスク乗算と同一バッチで実行されます。 | 2 のべき乗 `[rows, cols]`。`1 / (rows * cols)` でスケール。実数入力でも `GPU::SComplex` を返します。 | `mruby-gpu-narray`: `test/narray_test.rb` (`fft2 / ifft2 / fftfreq against NumPy`, `256 x 256, the size of Example 1`) |
| `np.fft.ifft2(np.fft.fft2(img) * mask).real` | `(img.fft2 * mask).ifft2.real` | `mask` は `GPU.fuse` でループ外に 1 回だけ事前計算します。`256×256` では 20 ディスパッチ／1 バッチ。 | 2 次元 2 のべき乗・`float32` 精度（RMS `~1e-5`）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`256 x 256, the size of Example 1`, `complex arithmetic against NumPy`) |
| `np.fft.fftfreq(n, d)` | `GPU.fftfreq(n, d)` または `GPU::SFloat.fftfreq(n, d)` | ループ外で 1 回だけ作成し、`reshape(1, n)` と `reshape(n, 1)` を直接 `GPU.fuse` に渡します。 | `GPU::SFloat`（`float32`、NumPy は `float64`）。`d` のデフォルトは `1.0`。`n == 0` は `ArgumentError`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`fft2 / ifft2 / fftfreq against NumPy`: `"fftfreq(8)"`, `"GPU.fftfreq gives an SFloat"`) |
| `np.fft.fft(x, axis=k)`（実数 `x`） | `x.rfft(axis: k)` | `axis` に沿って遅延バッチ処理。他の軸は 2 のべき乗でなくても構いません。 | 1〜3 次元 `SFloat`、`axis` 方向の長さは **1 以上の 2 のべき乗**。全 `n` ビンの `GPU::SComplex` を返します。負の `axis` 可、範囲外は `IndexError`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`FFT along an axis, inverse FFT, fftshift, rfftfreq, window functions`) |
| `np.fft.fft(x, axis=-1)` | `x.fft(axis: -1)` | `rfft(axis:)` と同様。 | 1〜3 次元 `SFloat`/`SComplex`、`axis` 方向の長さは 1 以上の 2 のべき乗。非正規化 `GPU::SComplex`。デフォルト `axis: -1`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`FFT along an axis...`) |
| `np.fft.ifft(x, axis=-1)` | `x.ifft(axis: -1)` | `fft(axis:)` と同様。 | 1〜3 次元 `SFloat`/`SComplex`、`axis` 方向の長さは 1 以上の 2 のべき乗。`1 / len` でスケールし `GPU::SComplex` を返します。 | `mruby-gpu-narray`: `test/narray_test.rb` (`FFT along an axis...`) |
| `np.fft.ifft(spec, axis=-1).real` | `spec.irfft(axis: -1, n: nil)` | `ifft.real` と比べて `.real` コピーディスパッチを 1 回省略できます。 | 全 `n` ビン `rfft` の逆変換（`GPU::SFloat` を返す）。`n` 指定時は `axis` 長と一致必須（不一致は `GPU::ShapeError`、`n < 1` は `ArgumentError`）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`FFT along an axis...`) |
| `np.fft.fftshift(x, axes=...)` | `x.fftshift(axes: nil)` | 遅延バッチ内の 1 ディスパッチ（パック型 `UInt8`/`UInt16` にも対応）。 | 全 dtype（実数 1〜4D、`SComplex` 1〜3D）。偶数・奇数長とも NumPy 一致。`axes:` は `nil`・Integer・Integer 配列。 | `mruby-gpu-narray`: `test/narray_test.rb` (`FFT along an axis...`: `"fftshift matches NumPy"`, `"UInt8 fftshift keeps class and shifts"`) |
| `np.fft.ifftshift(x, axes=...)` | `x.ifftshift(axes: nil)` | `fftshift` と同様。 | 偶数・奇数長とも `fftshift` の逆変換。 | `mruby-gpu-narray`: `test/narray_test.rb` (`FFT along an axis...`: `"ifftshift matches NumPy"`, `"UInt8 ifftshift(fftshift(x)) == x"`) |
| `np.fft.rfftfreq(n, d)` | `GPU.rfftfreq(n, d)` または `GPU::SFloat.rfftfreq(n, d)` | ループ外で 1 回だけ生成します。 | 長さ `n / 2 + 1` の `GPU::SFloat`（`float32`、NumPy は `float64`）。`d` のデフォルトは `1.0`。 | `mruby-gpu-narray`: `test/narray_test.rb` (`FFT along an axis...`: `"matches numpy.fft.rfftfreq"`) |
| `np.hanning(m)` | `GPU.hanning(m)`, `GPU.hann(m)`（`GPU::SFloat` 側も可） | フレームループ外で 1 回だけ生成し、ブロードキャストで適用します。 | `GPU::SFloat`（`float32`）。`m == 0` は空、`m == 1` は `[1.0]`、`m < 0` は `ArgumentError`（NumPy は空）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`FFT along an axis...`: `wname = "hanning"` の `"#{name}: matches numpy.#{wname}"`, `"#{name}: hann alias matches hanning"`) |
| `np.hamming(m)` | `GPU.hamming(m)` または `GPU::SFloat.hamming(m)` | `hanning` と同様。 | shape・dtype・`m < 0` の挙動は `hanning` と同じ。 | `mruby-gpu-narray`: `test/narray_test.rb` (`FFT along an axis...`: `wname = "hamming"` の `"#{name}: matches numpy.#{wname}"`) |
| `np.blackman(m)` | `GPU.blackman(m)` または `GPU::SFloat.blackman(m)` | `hanning` と同様。 | shape・dtype・`m < 0` の挙動は `hanning` と同じ。 | `mruby-gpu-narray`: `test/narray_test.rb` (`FFT along an axis...`: `wname = "blackman"` の `"#{name}: matches numpy.#{wname}"`) |

---

## 10. 複素数配列 (`mruby-gpu-narray`)

| NumPy / CuPy | mruby | 高速化のポイント | 注意点 | 裏付けテスト |
|---|---|---|---|---|
| `np.array([[1+2j, 3-4j]], np.complex64)` | `GPU::SComplex.cast([[[1, 2], [3, -4]]])` | 大規模配列は入れ子 Ruby ペアではなく `GPU::SComplex.frombuffer` を使います。 | 各複素要素は `[re, im]`。1〜3 次元のみ。 | `mruby-gpu-narray`: `test/narray_test.rb` (`complex arrays`: `"SComplex.cast of nested pairs"`) |
| `z.tolist()` | `z.to_a` | 計算は GPU に留め、必要なら `.real`/`.imag`/`.abs` やリダクション後に読み出します。 | 入れ子の `[re, im]` Float ペアを返し、バッチをフラッシュします。 | `mruby-gpu-narray`: `test/narray_test.rb` (`complex arrays`: `"SComplex to_a round trip"`) |
| `z.shape`, `z.ndim`, `z.size` | `z.shape`, `z.ndim`, `z.size` | コストゼロ（ホスト側メタデータ）。 | 内部 `float32` バッファ末尾の `2` ではなく複素要素数を数えます。 | `mruby-gpu-narray`: `test/narray_test.rb` (`complex arrays`: `"a spectrum counts complex elements"`) |
| `z.real`, `z.imag` | `z.real`, `z.imag` | 遅延 GPU コピー（1 ディスパッチ）。逆 FFT の実部のみなら `ifft.real` ではなく `irfft` を使用。 | ビューではなく常にコピー（`GPU::SFloat`）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`complex arrays`: `"real"`, `"imag"`) |
| `z * mask`, `mask * z`（実数 `mask`） | `z * mask`, `mask * z` | 遅延バッチ内の 1 ブロードキャストディスパッチ。 | 複素 shape（最大 3 次元）基準でブロードキャスト。Inf/NaN や符号付きゼロで NumPy と異なる場合があります。 | `mruby-gpu-narray`: `test/narray_test.rb` (`complex arrays`: `"complex * real array"`, `"real array * complex"`) |
| `z * 2.0`, `z / 2.0`, `-z` | `z * 2.0`, `z / 2.0`, `-z` | 遅延 GPU ディスパッチ。 | スカラは右側のみ。 | `mruby-gpu-narray`: `test/narray_test.rb` (`complex arrays`: `"complex * number"`, `"complex / number"`, `"-complex"`) |
| `z + w`, `z - w`, `z * w`, `z / w`（双方複素数） | `z + w`, `z - w`, `z * w`, `z / w` | 遅延 GPU ディスパッチ。shape をまたいでパイプラインをキャッシュします。 | FMA なし、Smith の除算を使用。`0 + 0i` 除算の inf/NaN は NumPy 準拠。 | `mruby-gpu-narray`: `test/narray_test.rb` (`complex arrays`, `complex arithmetic against NumPy`) |
| `z + 1`, `z - 1.5`, `z + x`, `x - z`, `z / x`, `x / z`（実数 `x`） | 同じ | 遅延 GPU ディスパッチ。 | `x` は `(x, 0)` 扱い。整数配列は `SComplex`（NumPy は `int32` で `complex128`）。数値は右側。 | `mruby-gpu-narray`: `test/narray_test.rb` (`complex arrays`, `complex arithmetic against NumPy`) |
| `np.conj(z)`, `z.conj()`, `z.conjugate()` | `z.conj`, `z.conjugate` | 遅延 GPU ディスパッチ。 | `SComplex` 専用（実数配列には未定義）。 | `mruby-gpu-narray`: `test/narray_test.rb` (`complex arrays`: `"conj"`, `"conjugate is conj"`) |
| `np.abs(z)` | `z.abs` | 遅延 GPU ディスパッチ（`hypot` でオーバー／アンダーフロー回避）。1 次元スペクトルの先頭 `k` ビンは `magnitude(k)` / `power_spectrum(k)` を優先。 | `SComplex` 専用で `GPU::SFloat` を返します。 | `mruby-gpu-narray`: `test/narray_test.rb` (`complex arrays`: `"abs"`, `"abs of 3e30 + 4e30i is 5e30..."`) |

---

## 11. カスタムカーネル・融合・AOT (`mruby-gpu-kernel`)

| NumPy / CuPy | mruby | 高速化のポイント | 注意点 | 裏付けテスト |
|---|---|---|---|---|
| `np.where(x * x + y * y < 0.01, 1.0, 0.0)` / `cupy.fuse(...)` | `f = GPU.fuse { \|x, y\| where(x * x + y * y < 0.01, 1.0, 0.0) }`, `f.call(x, y)` | **最優先の高速化手法:** 式全体を **1 ディスパッチ**・中間配列ゼロに融合。`f` はループ外で一度だけ定義し、shape ではなく呼び出しシグネチャ（スカラか配列か、ブロードキャスト軸）ごとに 1 度だけコンパイルされます。 | 式は左側（`2 * x` でなく `x * 2`）。ブロードキャスト対応（`GPU.fuse` は最大 16 引数）、`SComplex` 非対応。捕捉ローカル変数は呼び出し時でなくトレース時に読み取られます。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`GPU.fuse: whole arrays, one dispatch`, `GPU.fuse in two dimensions`); `test/spinel/test/fuse_test.rb` |
| `a * x + y` / `cupy.fuse(lambda a, x, y: a * x + y)` | `GPU.fuse { \|a, x, y\| a * x + y }.call(2.0, x, y)` | スカラ引数は **プッシュ定数** になるため、`a` の値が変わってもシェーダは再コンパイルされません。 | 同じ引数位置にスカラと配列を混在させると別バリアントとしてコンパイルされます。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`GPU.fuse: whole arrays, one dispatch`: `"a scalar's value is a push constant: one shader for every value"`) |
| `a * 2 + np.sin(a)` / `cupy.ElementwiseKernel` | `a.map { \|x\| x * 2 + sin(x) }` | 遅延バッチ内の 1 ディスパッチ。同一 GLSL はキャッシュされます。 | `a` と同 shape。出力 dtype は式の結果型に従います。`2 * x` は `TypeError`。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`values`, `the generated shader is public surface`) |
| `a * b + 1` / `cupy.ElementwiseKernel` | `a.map2(b) { \|x, y\| x * y + 1 }` | ストライド計算なしの 1 ディスパッチ。 | 同一 shape 必須（不一致は `GPU::ShapeError`）。ブロードキャストは `GPU.fuse` を使用。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`two inputs`, `GPU.fuse in two dimensions`: `"map2 compares shapes, not sizes..."`) |
| 再利用可能な `cupy.ElementwiseKernel` | `k = GPU.kernel { \|x, y\| x - y }`, `k.call(a, b)` | 1 度生成して使い回します。`k.glsl` で生成ソースを確認でき、AOT（`GPU_KERNEL_PRECOMPILE`）で事前コンパイルも可能です。 | 全入力が同一 shape 必須。上限は `GPU::Kernel.max_storage_buffers - outputs`。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`the generated shader is public surface`, `two inputs`); `test/spinel/test/kernel_call_test.rb` |
| 3 入力以上・複数出力 (`ElementwiseKernel`) | `GPU.kernel { \|a, b, c\| [a + b, b * c] }.call(a, b, c)` または `GPU.fuse { ... }` | 入力および共通の `iterate` ループを共有しつつ複数出力を **1 ディスパッチ** で計算。 | `GPU.fuse` は最大 16 入力、`GPU.kernel` はデバイス上限まで。各出力は個別の dtype を維持（パック型混在可）。`reduce:` との併用不可。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`three or more inputs and multiple outputs (ElementwiseKernel)`) |
| `np.sum(a * 2 + 1)` / `cupy.ReductionKernel` | `a.sum { \|x\| x * 2 + 1 }` | map と総和を **1 ディスパッチ** に融合（`a * 2 + 1` の一時配列なし）。 | 常に `float32` で計算し `Float` を返します（ブロックなし整数 `a.sum` は厳密な Integer）。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`reductions: the expression and the sum in one dispatch`, `integer dtypes...`: `"sum { } over a UInt8 is a Float"`); `test/spinel/test/reduce_test.rb` |
| `np.max(np.abs(a))`, `np.min(...)` / `cupy.ReductionKernel` | `GPU.kernel(reduce: :max) { \|x\| abs(x) }.call(a)` | map と `:sum`/`:min`/`:max` を 1 ディスパッチに融合。 | 常に `Float`（`float32`）を返します。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`reductions: the expression and the sum in one dispatch`); `test/spinel/test/reduce_test.rb` |
| `np.sum(a * 2 + 1, axis=0)` / `cupy.ReductionKernel(..., axis=0)` | `a.sum(axis: 0) { \|x\| x * 2 + 1 }` または `GPU.kernel(reduce: :sum, axis: 0) { ... }.call(a)` | 1 ディスパッチ。2〜4 次元は遅延バッチに留まります（`GPU::SFloat`）。 | `float32` 計算（1 次元は `Float`、2〜4 次元は `GPU::SFloat`）。`:sum`/`:min`/`:max`・同 shape 多入力対応。空軸の `:min`/`:max` は `GPU::ShapeError`。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`reductions along an axis (like cupy.ReductionKernel's axis)`) |
| `np.dot(a, b)` / `cupy.dot(a, b)` | `a.dot(b)` | 乗算と総和を 1 ディスパッチに融合（`a * b` の一時配列なし）。 | 1 次元配列専用。`Float`（`float32`）を返します。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`reductions: the expression and the sum in one dispatch`: `"dot product"`, `integer dtypes...`: `"dot of two Int32"`) |
| `np.where(c, a, b)` / `cupy.where(c, a, b)` | ブロック内の `where(c, a, b)`（または `select`） | 融合シェーダ内で GLSL の三項演算子 `?:` にコンパイルされます。 | 条件式は `> < >= <= == !=` と `&`, `\|`, `!` のみ（数値は `TypeError`）。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`control flow: where, & \| !, iterate`, `control-flow errors are Ruby errors, not glslang's`) |
| `np.sin`, `np.sqrt`, `np.minimum`, `np.clip`, ... | ブロック内の `sin`, `sqrt`, `min`, `max`, `abs`, `clamp`, ... | ホスト往復なしで SPIR-V 上でネイティブ実行。 | GLSL 名を使用（`clip` でなく `clamp`、`minimum`/`maximum` でなく `min`/`max`）。超越関数は `float32`（`sqrt(int)` → `SFloat`）。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`values`, `integer dtypes...`) |
| `np.where(img > 128, 255, 0).astype(np.uint8)` | `img.map { \|x\| where(x > 128, 255, 0) }` | パックワードの 1 ディスパッチで完結し、浮動小数変換や別キャストを回避。 | 整数式＋整数リテラルならキャストなしで `GPU::UInt8` を維持。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`integer dtypes...`: `"a threshold of a UInt8 image is a UInt8"`) |
| `(a * 1.5).clip(0, 255).astype(np.uint8)` | `a.map { \|x\| uint8(x * 1.5) }`（`uint16`, `int32` も同様） | 演算と飽和キャストを 1 ディスパッチに融合。 | Float 入力は飽和（NaN → `0`）。整数入力は格納時にラップ（例：`uint8(x + 10)`）。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`integer dtypes...`: `"uint8() of a float truncates and saturates; NaN is 0"`, `"uint16() and int32() of a float"`) |
| `a.astype(np.float32) / 255` | `a.map { \|x\| x / 255.0 }`（または `float(x) / 2`） | キャストと除算を 1 ディスパッチに融合。 | 整数と Float リテラルの演算結果は `GPU::SFloat`。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`integer dtypes...`: `"an integer array with a Float is an SFloat"`, `"float() of an integer"`) |
| `np.arange(a.size).reshape(a.shape)` / `ElementwiseKernel` 内の `i` | ブロック内の `index` | レジスタ内でインデックスを生成し、インデックス配列の確保を省けます。 | 浮動小数式では Float、整数式では Integer。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`the element's index`) |
| `r, c = np.indices(a.shape)` | ブロック内の `row`, `col`, `index(d)` | shape をプッシュ定数で渡すため、**全 shape 共通の 1 シェーダ**で座標バッファ不要。 | `d` は `0..3`、`ndim - 1` を超える次元は `0`。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`the element's index`: `"row and col of [3, 4]"`, `"index(d) in three dimensions"`, `"one shader for every shape: the shape is push constants"`) |
| カーネル C 本体内の固定回数ループ | ブロック内の `iterate(init, n) { \|acc, i\| ... }` | 実 GLSL の `for` ループを生成（SPIR-V を小さく保ち、複数出力間で共有可能）。 | `n` はトレース時に確定する非負 Integer 必須。ループ変数をブロック外へ出せません（Ruby の `times` は展開されます）。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`control flow: where, & \| !, iterate`, `control-flow errors...`) |
| *(CUDA `cubin` / NVRTC 事前コンパイルキャッシュ)* | `GPU_KERNEL_PRECOMPILE` + `GPU::Kernel.aot_mode`（`:auto`/`:warn`/`:strict`/`:off`）, `GPU::Kernel.precompiled`, `GPU::Kernel.signature_for` | **実行時の `glslangValidator` 起動コストをゼロにし**、SPIR-V をバイナリに埋め込むため実行時に GLSL コンパイラ不要。 | ビルド時に `glslangValidator` を使用。`:strict` は未登録カーネル（`RawKernel` 含む）を `GPU::CompileError` で拒否し `aot_misses` を加算。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`kernels compiled when the program was built`); `test/aot/run.sh`; `test/spinel/table/test/hits_test.rb` |
| `cupy.RawKernel(src, 'main')` *(NumPy 相当なし)* | `k = GPU::RawKernel.new(glsl, buffers: 2, push_constants: 4)`（または `GPU.raw_kernel`）, `k.call(a, b, groups: gx, push: [n].pack("V"))` | 共有メモリ、近傍ステンシル、1〜3 次元ワークグループ、in-place 書き込み、複数出力を単一遅延ディスパッチ（`GPU.profile` では `"raw"`）で自由に実装可能。 | **信頼済みコード専用** — `glslangValidator` を呼び出し任意の GLSL を GPU ドライバで実行するため、信頼できない入力を渡さないこと。ワークグループサイズは GLSL 側（`local_size_x/y/z`）、エントリポイントは `"main"`。`push_constants` は 4 の倍数。`GPU::SComplex` を含む全 `GPU::NArray` を受け付け、`nil` を返します。 | `mruby-gpu-kernel`: `test/kernel_test.rb` (`GPU::RawKernel (hand-written GLSL, for trusted code only)`) |

---

## 12. カラーマップ・PNG 出力・画像フィルタ (`mruby-gpu-image`)

| NumPy / CuPy（SciPy / matplotlib / Pillow / OpenCV） | mruby | 高速化のポイント | 注意点 | 裏付けテスト |
|---|---|---|---|---|
| `matplotlib.colormaps['viridis'](Normalize(vmin, vmax)(a), bytes=True)[..., :3]` | `GPU::Image.colormap(a, :viridis, vmin: vmin, vmax: vmax)`（または `a.colormap(...)`） | **1 ディスパッチ・ホスト読み戻しゼロ。** 範囲が既知なら常に `vmin:` と `vmax:` の両方を渡します。 | 2 次元 `GPU::SFloat` 専用（整数・複素数は `TypeError`）。`GPU::UInt8` `[h, w, 3]`（RGB、alpha なし）。matplotlib 3.9 / NumPy 2 の境界値に一致。`vmin > vmax` や `\|limit\| > float32 max` は `ArgumentError`。 | `mruby-gpu-image`: `test/image_test.rb` (`colormap: the result`, `colormap: values at known points`, `colormap: values on and next to the boundaries between entries`, `colormap, then write_png`) |
| `matplotlib.colormaps['viridis'](Normalize()(a), bytes=True)[..., :3]` | `GPU::Image.colormap(a)`（または `a.colormap`） | **ホスト読み戻し回避:** GPU が同一バッチ内で最小・最大を探索（1 バッチ・5 ディスパッチ・転送ゼロ）。 | 単なる `Normalize()` と異なり NaN と ±inf を除外します。有限値が 1 つもなければ `[0, 1]` を使用。 | `mruby-gpu-image`: `test/image_test.rb` (`colormap: limits that the GPU finds`: `"colormap without limits: no transfer to the host"`, `"all of them in that one batch"`) |
| `Normalize(vmin=0)(a)` | `GPU::Image.colormap(a, vmin: 0)`（または `vmax:`） | 読み戻しゼロの 1 バッチに留めるには、`vmin:` と `vmax:` を**両方指定するか両方省略**します。 | 片方だけ指定すると、もう一方を求めるためにホスト読み戻し（2 バッチ）が発生します。 | `mruby-gpu-image`: `test/image_test.rb` (`colormap: vmin and vmax`, `colormap: limits that the GPU finds`: `"colormap with one limit reads the values: two batches"`) |
| `matplotlib.colormaps['gray' \| 'magma' \| 'inferno' \| 'plasma']`, `list(matplotlib.colormaps)` | `:gray`, `:magma`, `:inferno`, `:plasma`, `GPU::Image.colormaps` | `:viridis` と同じく GPU テーブル比較の 1 ディスパッチ。 | `:gray` は厳密に `[i, i, i]`（matplotlib は丸めで 1 小さいエントリあり）。`_r` 反転マップは未対応。 | `mruby-gpu-image`: `test/image_test.rb` (`colormap: the result`, `colormap: values at known points`) |
| `cmap.set_bad('black')` | *(常に有効)* | 追加コストゼロ。 | NaN は常に `[0, 0, 0]`。`set_under` / `set_over` は変更不可（端の色にクランプ）。 | `mruby-gpu-image`: `test/image_test.rb` (`colormap: NaN and infinity`) |
| `Normalize(3, 3)(a)` | `GPU::Image.colormap(a, vmin: 3, vmax: 3)` | 1 ディスパッチ・読み戻しゼロ。 | matplotlib と同様に NaN / inf も含め全画素が先頭色になります。 | `mruby-gpu-image`: `test/image_test.rb` (`colormap: vmin == vmax, as matplotlib`) |
| `Image.fromarray(rgb).save('out.png')` / `matplotlib.pyplot.imsave('out.png', rgb)` | `GPU::Image.write_png("out.png", rgb)`（または `rgb.write_png("out.png")`） | 遅い SD カード環境ではファイル切り詰め／同期がテールレイテンシを支配するためリアルタイムループ外へ逃がします。固定ハフマン deflate によりエンコード自体は軽量です。 | `GPU::UInt8` `[h, w, 3]` 専用（8 ビット RGB のみ、RGBA/16 ビット非対応）。書き込みバイト数を返します。`rgb` の未実行バッチをフラッシュします。 | `mruby-gpu-image`: `test/image_test.rb` (`write_png`, `colormap, then write_png`, `the methods on the arrays`) |
| `Image.fromarray(gray).save('out.png')` / `imsave('out.png', gray, cmap='gray', vmin=0, vmax=255)` | `GPU::Image.write_png("out.png", gray)` | カラーマップディスパッチを通らず `[h, w]` をそのまま 8 ビットグレースケール PNG として出力。 | `GPU::UInt8` `[h, w]` 専用（`SFloat`/`UInt16`/`Int32`/`SComplex` は拒否）。 | `mruby-gpu-image`: `test/image_test.rb` (`encode_png: the file, byte for byte`, `write_png`, `the methods on the arrays`) |
| `imsave('out.png', a, cmap='viridis', vmin=0, vmax=1)` | `a.colormap(:viridis, vmin: 0, vmax: 1).write_png("out.png")` | `colormap` は遅延バッチに入り、`write_png` が 1 回だけフラッシュします。 | matplotlib では 1 呼び出しですがここでは 2 呼び出しです。 | `mruby-gpu-image`: `test/image_test.rb` (`colormap, then write_png`, `the methods on the arrays`) |
| `buf = io.BytesIO(); Image.fromarray(rgb).save(buf, format='png'); buf.getvalue()` / `cv2.imencode('.png', bgr)[1].tobytes()` | `GPU::Image.encode_png(rgb)`（または `rgb.encode_png`） | ストリーミングやネットワーク送信でファイルシステム I/O を回避。 | チャネル順は RGB（OpenCV は BGR）。固定ハフマン deflate（Pillow より少し大きいが画素は同一）。 | `mruby-gpu-image`: `test/image_test.rb` (`encode_png: the file, byte for byte`, `encode_png: pictures whose filter...`, `the methods on the arrays`) |
| `ndi.gaussian_filter(a, 2.0)` / `cndi.gaussian_filter` | `GPU::Image.gaussian_filter(a, 2.0)`（または `a.gaussian_filter(2.0)`） | 分離フィルタで **2 ディスパッチ**（各軸 1 回）・読み戻しゼロ。`zoom`・`colormap` と同一バッチに連結できます。 | 2 次元 `GPU::SFloat` 専用。デフォルト `mode: :reflect`, `truncate: 4.0`。負の `sigma` は `ArgumentError`（SciPy は無処理）。65536 行以上は `GPU::ShapeError`。 | `mruby-gpu-image`: `test/image_test.rb` (`gaussian_filter, zoom, correlate and convolve against SciPy` / `test/fixtures/ndimage.txt` の `gaussian_filter` 37 件、`the batch`) |
| `ndi.gaussian_filter(a, (2.0, 0.5), order=(0, 1), mode=('reflect', 'nearest'), cval=1.0, radius=5)` | `GPU::Image.gaussian_filter(a, [2.0, 0.5], order: [0, 1], mode: [:reflect, :nearest], cval: 1.0, radius: 5)` | 同じく分離 2 ディスパッチ。 | `order:` は `0..32`、軸別指定は 2 要素 Array、`output:` 非対応。 | `mruby-gpu-image`: `test/image_test.rb` (`test/fixtures/ndimage.txt`, `wrong arguments`) |
| `ndi.gaussian_filter(a, 2.0, axes=(1,))` | `GPU::Image.gaussian_filter(a, [0, 2.0])` | `sigma = 0` の軸はスキップされるため **1 ディスパッチ** で済みます。 | `axes:` キーワードなし。両方 `0` だとコピーディスパッチ（`"gaussian_copy"`）。 | `mruby-gpu-image`: `test/image_test.rb` (`the batch`: `"gaussian_filter with sigma 0 on axis 0: one dispatch"`, `"gaussian_filter with sigma 0: a copy"`) |
| `ndi.gaussian_filter(uint8_image, 2.0)` | `GPU::Image.gaussian_filter(GPU::SFloat.cast(uint8_image), 2.0)` | 複数フィルタを掛ける前に 1 回だけキャストします。 | 結果は常に `GPU::SFloat`（SciPy は `uint8` へ切り捨て）。`UInt8` の直接渡しは `TypeError`。 | `mruby-gpu-image`: `test/image_test.rb` (`wrong arguments`: `"gaussian_filter(uint8) -> TypeError that says how to cast"`) |
| `ndi.zoom(a, 0.5, order=1)` / `order=0` / `grid_mode=True` | `GPU::Image.zoom(a, 0.5, order: 1)` / `order: 0` / `grid_mode: true` | **1 ディスパッチ・読み戻しゼロ。** 重いフィルタや FFT の前に縮小すると後段が速くなります。 | 2 次元 `GPU::SFloat` 専用。デフォルト `order: 3` は `ArgumentError`（B スプライン 2〜5 未実装）。出力 shape は偶数丸め。SciPy の全モードに対応。 | `mruby-gpu-image`: `test/image_test.rb` (`test/fixtures/ndimage.txt` の `zoom` 43 件、`the batch`, `the methods on the arrays`) |
| `ndi.correlate(a, k)` | `GPU::Image.correlate(a, k)` | **1 ディスパッチ・読み戻しゼロ。** 重み 0（または `\|w\| <= 2^-52`, NaN）は省略されます。 | 2 次元 `GPU::SFloat` 専用。モジュール関数のみ（配列メソッドなし）。`float32` 範囲外の重みは `ArgumentError`。 | `mruby-gpu-image`: `test/image_test.rb` (`test/fixtures/ndimage.txt` の `correlate` 26 件、`the batch`) |
| `ndi.convolve(a, k, mode='constant', cval=0.0, origin=(0, -1))` | `GPU::Image.convolve(a, k, mode: :constant, cval: 0.0, origin: [0, -1])` | **1 ディスパッチ・読み戻しゼロ。** | SciPy と同様にカーネルを反転し原点を移動。2 次元 `GPU::SFloat` 専用。 | `mruby-gpu-image`: `test/image_test.rb` (`test/fixtures/ndimage.txt` の `convolve` 18 件、`wrong arguments`) |
| `cndi.convolve(a, k)`（GPU 上の `k`） | `GPU::Image.convolve(a, k)`（`GPU::SFloat` の `k`） | `k` を GPU メモリから直接読むため、ホストアップロード・同期ゼロ。 | `k` は 2 次元 `GPU::SFloat` 必須（`UInt8` は `TypeError`、1 次元は `GPU::ShapeError`）。 | `mruby-gpu-image`: `test/image_test.rb` (`the batch`: `"convolve with a GPU::SFloat kernel: it is read where it is"`, `wrong arguments`) |

---

## 13. カメラキャプチャ (`mruby-gpu-camera`)

NumPy と CuPy にはカメラ API がありません。Python では通常 `cv2.VideoCapture` と `time.clock_gettime` を組み合わせて使います。

| Python (OpenCV / 標準ライブラリ) | mruby | 高速化のポイント | 注意点 | 裏付けテスト |
|---|---|---|---|---|
| `cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)`（幅・高さ・YUYV fourcc 指定含む） | `cam = GPU::Camera.open("/dev/video0", 640, 480)` | デバイスパスで開き、デコードなしで V4L2 から直接 YUYV を取得。 | **V4L2 / YUYV 専用**、偶数幅必須。YUYV 非対応やオープン失敗時は `GPU::Camera::Error`（OpenCV は未オープンのまま返す）。ドライバが別サイズを選ぶことがあります。 | `mruby-gpu-camera`: `test/camera_test.rb` (`devices`, `sizes that cannot be YUYV`, `reading from a device, against a simulated driver`) |
| `cap.get(cv2.CAP_PROP_FRAME_WIDTH)` / `HEIGHT` | `cam.width`, `cam.height` | コストゼロのキャッシュ済みメタデータ（`close` 後も取得可）。 | 要求値でなくドライバが実際に採用したサイズ。 | `mruby-gpu-camera`: `test/camera_test.rb` (`opening a file`, `closing`, `reading from a device...`: `"sim: the size is the driver's"`, `"sim: a driver that chooses another size"`) |
| `cap.isOpened()` | `!cam.closed?` | コストゼロの状態確認。 | `open` / `open_file` は失敗時に閉じたオブジェクトを返さず例外を送出。 | `mruby-gpu-camera`: `test/camera_test.rb` (`opening a file`, `closing`) |
| `ok, frame = cap.read(); gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY); g = cupy.asarray(gray)` | `g = cam.read_gray` | **1 呼び出しで直接 `GPU::UInt8` `[height, width]` を生成**し、BGR 変換や余分なホストコピーを回避。そのままスライス・キャスト・`GPU.fuse` へ渡せます。 | カメラ生の Y 輝度バイトを返すため、OpenCV の YUYV→BGR→GRAY とは値がわずかに異なります。**カラー出力は未対応。** 行パディング（stride）は自動処理。 | `mruby-gpu-camera`: `test/camera_test.rb` (`reading frames`, `frames as arrays`, `a recording with padded rows`, `reading from a device...`) |
| `ok` が `False`（EOF / 受信失敗） | ファイルは `nil`、デバイスは `GPU::Camera::Error` | ステータス用タプル確保が不要。 | ファイル終端は `nil`。デバイスで 5 秒間フレームが届かない／不完全な場合は `GPU::Camera::Error`。読み出し失敗時はフレームを消費しません。 | `mruby-gpu-camera`: `test/camera_test.rb` (`reading frames`, `a read that raises does not use the frame up`, `reading from a device...`: `"sim: an unplugged camera: read_gray gives up"`, `"sim: a camera that stops sending frames"`) |
| `cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)` | *(標準動作)* | キュー内の古いフレームを常に破棄し、遅延なしで最新フレームを返します。 | 最新フレームが 3 フレーム周期以上古ければ次フレームを待ちます。 | `mruby-gpu-camera`: `test/camera_test.rb` (`reading from a device...`: `"sim: no read returns a frame more than three periods old"`, `"sim: after a pause of 0.5 s the old frames are dropped..."`) |
| `t = time.clock_gettime(time.CLOCK_MONOTONIC)`（`read()` 直後） | `t = cam.timestamp`（と `cam.timestamp_source`） | 取得済みフレームのタイムスタンプをゼロコストで読み出し。 | ドライバの `CLOCK_MONOTONIC` 時刻（読み出し時刻よりフレーム経過分だけ前）を返します。信頼できない時計の場合はホスト時刻へフォールバック（`:driver` / `:host` / ファイル時は `:fps`）。最初のフレーム前は `nil`。 | `mruby-gpu-camera`: `test/camera_test.rb` (`timestamps`, `reading from a device...`) |
| `time.clock_gettime(time.CLOCK_MONOTONIC)` | `GPU::Camera.now` | `cam.timestamp` と同一の時計で IMU 等の他センサと時刻同期。 | 単調増加秒（`Float`）。 | `mruby-gpu-camera`: `test/camera_test.rb` (`timestamps`, `reading from a device...`) |
| `cap = cv2.VideoCapture("video.mp4")` | `cam = GPU::Camera.open_file("frames.yuyv", 640, 480)`（任意で `stride`, `fps:`, `start:`） | 動画デコード負荷なしで生録画を決定的に再生。 | 生 **YUYV** 専用（MP4/MJPEG/H.264 等のデコードなし）。サイズはファイル長（または `stride`）と一致必須。 | `mruby-gpu-camera`: `test/camera_test.rb` (`opening a file`, `files that cannot be frames`, `a recording with padded rows`) |
| `cap.get(cv2.CAP_PROP_POS_MSEC) / 1000` | `cam.timestamp`（`open_file(..., fps: 30, start: ...)`） | クロックシステムコールなしで厳密な `start + n / fps` を生成。 | 生 YUYV にはフレームレート情報がないため、`fps:` 省略時の `timestamp` は `nil`。`fps`/`start` の範囲を検証（`ArgumentError`）。 | `mruby-gpu-camera`: `test/camera_test.rb` (`timestamps`) |
| `cap.set(cv2.CAP_PROP_POS_FRAMES, 0)` | `cam.rewind` | 再オープンせずに先頭へ巻き戻し。 | ファイル専用。クローズ済みカメラでは例外。 | `mruby-gpu-camera`: `test/camera_test.rb` (`reading frames`, `closing`, `timestamps`) |
| `cap.release()` | `cam.close` | ファイル・デバイスバッファを即座に解放（冪等）。 | クローズ後の `read_gray` / `rewind` は `GPU::Camera::Error`。 | `mruby-gpu-camera`: `test/camera_test.rb` (`closing`) |

---

## 既知の未実装項目

各 gem の対応表に「未対応」として明記されている Python API です。

| 分野 | 未実装の NumPy / CuPy / Python API | 現在の回避策 |
|---|---|---|
| `mruby-gpu-runtime` | Spinel での `GPU.profile` / `GPU::Profile`、ハードウェアカウンタのサンプリング（`VK_KHR_performance_query` サンプリング） | mruby 上でプロファイルします。`GPU.counters` は対応状況のメタデータを返します。 |
| `mruby-gpu-narray` | `float64`, `int64`, `float16`, `int8`, `int16`, `uint32`, `bool`, `complex128` | `float32` / `uint8` / `uint16` / `int32` / `complex64` に変換（例：`np.save` 前に `.astype(np.float32)`）。 |
| `mruby-gpu-narray` | `np.savez`, `.npz`, `np.load(mmap_mode=...)`, `np.savetxt` | `save_npy` / `load_npy` で単一配列 `.npy` ファイルを使用します。 |
| `mruby-gpu-narray` | ストライドスライス（`a[::2]`）、ファンシーインデックス（`a[[0, 2]]`）、真偽値マスク（`a[mask]`） | 連続範囲（`a[start...stop]`）または `GPU.fuse` の `where` を使用します。 |
| `mruby-gpu-narray` | 複素数リダクション（`z.sum`, `z.max`, `z.argmax`）、`np.angle(z)`、`np.fft.rfft2`、実数の `abs`/`conj`/`imag` | `z.real` / `z.imag` / `z.abs` をリダクション。2 次元は `fft2`。実数の `abs(x)` は `GPU.kernel` / `GPU.fuse` 内で実行。 |
| `mruby-gpu-narray` | 複数軸タプル `axis=(0, 1)`、`keepdims=True`、リダクションの `dtype=`、`nanmax`, `prod`, `std`, `ptp` | 単軸リダクションを連鎖（例：`a.sum(axis: 1).sum(axis: 0)`）。 |
| `mruby-gpu-image` | 反転カラーマップ（`viridis_r`）、`set_under`/`set_over` カスタム、`LogNorm`/`PowerNorm`、RGBA・16 ビット PNG、PNG 読み込み | `colormap` 前に配列をスケーリング。8 ビットグレースケール／RGB PNG の書き出しのみ。 |
| `mruby-gpu-image` | `gaussian_filter(..., output=out)`、`zoom` の B スプライン次数 2〜5、`uniform_filter`, `median_filter`, `shift`, `rotate`, `affine_transform` | `zoom(..., order: 0)` / `order: 1`、`correlate` / `convolve`、または `GPU::RawKernel` を使用。 |
| `mruby-gpu-camera` | カラー BGR/RGB フレーム、圧縮動画デコード（MP4/MJPEG/H.264） | 生 YUYV の輝度（`read_gray`）を読み込みます。 |

*(第 1〜13 節の実装済み行はすべて `origin/main` の自動テストで裏付けられています。なお `mruby-gpu-camera` の V4L2 デバイス行は `test/camera_test.rb` 内のシミュレート V4L2 ドライバで検証されており、`GPU.counters` の列挙経路は lavapipe・MoltenVK 環境では実ハードウェアカウンタ上で実行できていません。)*
