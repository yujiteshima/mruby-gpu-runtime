[English](writing-gpu-gems.md) | [日本語](writing-gpu-gems.ja.md)

# mruby 向け GPU gem の書き方

このガイドは、空のディレクトリから [mruby-gpu-runtime](../README.md) 上で動く
GPU gem を作り、テスト・CI・実機確認を経て公開するまでの手順をまとめたものです。
mruby と Vulkan コンピュートの基礎を知っていれば、このまま動く gem までたどれます。

各手順は、[`examples/minimal_gem/`](../examples/minimal_gem/) にある最小サンプル gem
（`mruby-gpu-scale`）とそのまま対応しています。`mruby-gpu-scale` は
[`include/gpu_runtime.h`](../include/gpu_runtime.h) の公開 C API だけを使って
`out[i] = in[i] * scale` を計算します。

## 目次

1. [実装方法を選ぶ: C API か Ruby だけか](#1-実装方法を選ぶ-c-api-か-ruby-だけか)
2. [gem の構成と `mrbgem.rake`](#2-gem-の構成と-mrbgemrake)
3. [GLSL コンピュートシェーダーを書いて SPIR-V を埋め込む](#3-glsl-コンピュートシェーダーを書いて-spir-v-を埋め込む)
4. [C からシェーダーを呼ぶ（`gpu_runtime.h`）](#4-c-からシェーダーを呼ぶgpu_runtimeh)
5. [C を書かずにシェーダーを呼ぶ（`mruby-gpu-kernel`）](#5-c-を書かずにシェーダーを呼ぶmruby-gpu-kernel)
6. [フィクスチャを使ったテスト](#6-フィクスチャを使ったテスト)
7. [Mesa lavapipe での CI](#7-mesa-lavapipe-での-ci)
8. [実機での確認](#8-実機での確認)
9. [公開と `mruby/mgem-list` への登録](#9-公開と-mrubymgem-list-への登録)
10. [サンプル gem の案内（`examples/minimal_gem/`）](#10-サンプル-gem-の案内examplesminimal_gem)

---

## 1. 実装方法を選ぶ: C API か Ruby だけか

常に C や専用 mrbgem を書く必要はありません。アルゴリズムに合った最も軽い方法を選んでください。

| 方法 | 実行時の `glslangValidator` | 向いている用途 |
|---|---|---|
| [`mruby-gpu-kernel`](https://github.com/yujiteshima/mruby-gpu-kernel): `GPU.fuse` / `GPU.kernel` / `map` / `sum` | 事前コンパイル（AOT テーブル）を使えば不要。なければ必要 | 要素ごとの演算、ブロードキャスト、`where`、固定回数の `iterate`、float32 のリダクション |
| `mruby-gpu-kernel`: `GPU::RawKernel` / `GPU.raw_kernel` | 完全一致する GLSL が AOT テーブルにあれば不要。なければ必要 | 手書き GLSL（近傍ステンシル、共有メモリ、in-place 更新、複数出力）のプロトタイプ。**信頼できる GLSL 専用**（[5 章](#5-c-を書かずにシェーダーを呼ぶmruby-gpu-kernel)参照） |
| `include/gpu_runtime.h` を使う独自 gem（本ガイドの 2〜4 章） | **不要**（SPIR-V を C ヘッダーとしてコミット） | 再利用可能なライブラリ、実行時のシェーダーコンパイラ依存ゼロ、独自の Ruby クラス/メソッド、uniform バッファ、Spinel 向け C コア分離 |

どの方法を選んでも、`mruby-gpu-runtime` が管理する同じ Vulkan デバイス、バッファ、
パイプラインキャッシュ、バッファプール、GC 方針、プロファイラ（`GPU.profile`）、
遅延ディスパッチバッチを共有します。

---

## 2. gem の構成と `mrbgem.rake`

C API を使う最小の gem は [`examples/minimal_gem/`](../examples/minimal_gem/) と同じ構成です。

```
mruby-gpu-scale/
  README.md
  mrbgem.rake              # mruby-gpu-runtime（任意で mruby-gpu-narray）に依存
  mrblib/
    gpu_scale.rb           # C メソッドの上に載せる Ruby のヘルパー
  shader/
    Makefile               # *.comp -> src/shader/*_spv.h を生成（glslang 16.6.0）
    scale.comp             # GLSL コンピュートシェーダー
  src/
    gpu_scale.c            # <gpu_runtime.h> を使う mruby C バインディング
    shader/
      scale_spv.h          # コミット済みの SPIR-V C ヘッダー（ビルド時に glslang 不要）
  test/
    fixtures/
      scale_ref.txt        # 期待値のフィクスチャ（コミット済み）
    scale_test.rb          # "ALL TESTS PASSED" を出力するテストスクリプト
```

### `mrbgem.rake` のテンプレート

```ruby
MRuby::Gem::Specification.new('mruby-gpu-scale') do |spec|
  spec.license = 'MIT'
  spec.authors = 'Your Name'
  spec.version = '0.1.0'
  spec.summary = 'Minimal sample GPU gem: scales a float32 buffer on Vulkan via mruby-gpu-runtime'

  # mruby-gpu-runtime はまだ mgem-list にないため、リポジトリとブランチを明示する。
  # `branch: 'main'` がないと存在しない `master` を clone して失敗する。
  # include パス（gpu_runtime.h）と Vulkan ローダーは依存側から引き継がれる。
  spec.add_dependency 'mruby-gpu-runtime', github: 'yujiteshima/mruby-gpu-runtime', branch: 'main'

  # 任意: GPU::SFloat / GPU::UInt8 / GPU::UInt16 / GPU::Int32 / GPU::SComplex を
  # 入出力にするなら mruby-gpu-narray にも依存する。
  # spec.add_dependency 'mruby-gpu-narray', github: 'yujiteshima/mruby-gpu-narray', branch: 'main'
end
```

ポイント:

- **リンク指定や include パスは不要です。** `mruby-gpu-runtime` が `-lvulkan` を追加し、
  `spec.export_include_paths` で `include/` を公開しているため、mruby 4.0 でも推移的な
  依存先から `<gpu_runtime.h>` が見えます。
- **シェーダー用のビルド手順は不要です。** mruby は `src/*.c` を自動でコンパイルし、
  `#include "shader/scale_spv.h"` は `src/gpu_scale.c` からの相対パスで解決されます。
- **`master` ブランチを持たない GitHub 依存には必ず `branch: 'main'` を書きます。**
- **依存行を一度単体で確認してください。** `build_config.rb` にローカルパスで
  `mruby-gpu-runtime` を書くと、`add_dependency` の取得元設定は読まれません。自分の gem
  だけを書いた `build_config.rb` で一度ビルドし、GitHub から正しく取得できることを確認します。
- **Vulkan を直接呼ばないでください。** `libvulkan` 呼び出しを `mruby-gpu-runtime` に
  集約することで、全 GPU gem が同じデバイス・キュー・バッファプール・遅延バッチを共有できます。

### 任意: Spinel 対応のための `src/core/` 分離

mruby と [Spinel](spinel.md)（VM なしで単一バイナリに AOT コンパイルする環境）の両方で
動かしたい場合は、C のコードを 2 層に分けます。

- **`src/core/*.c` + `src/core/*.h`** — **`mruby.h` も `gpu_runtime.h` も含まない**
  素の C。代わりに `<gpu_core.h>` を呼び、`malloc`/`free` を使い、エラーは `NULL` または
  `-1` で返して `gpu_core_fail(kind, fmt, ...)` に記録します。
- **`src/*.c`** — 薄い mruby バインディング。バッファを作りうるコア関数を呼ぶ前に
  `gpu_mrb_collect_for(mrb)` を呼び、コアが失敗したら `gpu_mrb_raise_last(mrb)` で
  `gpu_rt_` API とまったく同じ `GPU::Error` / `ArgumentError` クラスを発生させます。

`mrbgem.rake` では `spec.cc.include_paths` に `src/core` を追加し、`src/core/*.c` を
`spec.objs` に加え、`spec.export_include_paths` に `src/core` を公開します。あわせて
`mrbgem.rake` の隣に `spin.toml` を置きます。

```toml
[package]
name = "gpu_mygem"
version = "0.1.0"
sources = ["src/core/*.c"]
exclude = ["src/*.c"]
```

Spinel は現時点で依存パッケージのヘッダーを C の include パスに渡さないため、両対応
gem（`mruby-gpu-narray`、`mruby-gpu-kernel`、`mruby-gpu-image`、`mruby-gpu-camera`）は
`src/core/` に `gpu_core.h` のコピーを持ち、CI で `mruby-gpu-runtime` の原本と一致
することを確認しています（[`docs/spinel.md`](spinel.md) と
[`docs/ci-template.md`](ci-template.md) 参照）。mruby だけを対象にするなら `src/core/`
は不要で、`<gpu_runtime.h>` だけで完結します。

---

## 3. GLSL コンピュートシェーダーを書いて SPIR-V を埋め込む

コンパイル済みシェーダーは C ヘッダー（`src/shader/<name>_spv.h`）としてコミットします。
これにより gem のビルド時に `glslangValidator` が不要になり、実行時にも外部ファイルを
読みません。

### GLSL ソース（`shader/scale.comp`）

```glsl
#version 450

layout(local_size_x = 256) in;

layout(set = 0, binding = 0) readonly buffer InBuf  { float src[]; };
layout(set = 0, binding = 1) writeonly buffer OutBuf { float dst[]; };

layout(push_constant) uniform PushConstants {
    uint n;
    float scale;
} pc;

// dst[i] = src[i] * scale: storage buffer 2 個、push constant 8 バイト
void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx < pc.n) {
        dst[idx] = src[idx] * pc.scale;
    }
}
```

Raspberry Pi 5（V3DV）、Apple Silicon（MoltenVK）、lavapipe で共通して動かすための要点:

- **descriptor set 0 の並び。** `mruby-gpu-runtime` では storage buffer が
  `binding = 0 .. storage_buffers - 1`、続いて uniform buffer が
  `binding = storage_buffers .. storage_buffers + uniform_buffers - 1` に配置されます。
  ランタイムは SPIR-V の中身を読まないため、`gpu_rt_layout` をシェーダーと一致させてください。
- **push constant。** 4 の倍数バイトで、`max_push_constant_size` 以下（Vulkan の保証最小値は
  128 バイト）にします。C 側の構造体レイアウトと型を一致させます。
- **末尾ガード。** ワークグループ数を `(n + 255u) / 256u` で計算すると端数スレッドが走るため、
  必ず `if (idx < pc.n)` でガードします。
- **整数オーバーフロー。** 折り返す整数演算を行う場合は `uint` 上で計算してください
  （例: `int(uint(x) + uint(y))`）。Metal（MoltenVK 経由）は符号付き `int` のオーバーフローを
  未定義動作とみなし、`x + 1 > x` のような比較を最適化で消すことがあります。
- **8bit / 16bit バッファ。** すべてのデバイスが 8bit/16bit storage buffer アクセスを有効化
  しているわけではありません。ランタイムのバッファは常に 32bit ワード単位に切り上げられるため、
  `uint data[]` として宣言しシフトとマスクで取り出すか、事前に
  `gpu_rt_context_has_feature(mrb, ctx, GPU_RT_FEATURE_STORAGE_8BIT)` を確認します。
- **`float64` を前提にしない。** Raspberry Pi 5 の V3D など、シェーダーの `double` を
  持たない組み込み GPU があります。

### 埋め込み用 `shader/Makefile`

```make
# シェーダー編集後に実行: make -C shader（.github/workflows/ci.yml の
# GLSLANG_VERSION と同じ glslang 16.6.0 を使用）。ヘッダーも一緒にコミットする。
GLSLANG ?= glslangValidator

all: $(patsubst %.comp,../src/shader/%_spv.h,$(wildcard *.comp))

../src/shader/%_spv.h: %.comp
	@mkdir -p $(@D)
	$(GLSLANG) -V --vn gpu_scale_$*_spv $< -o $@

.PHONY: all
```

守るべきルール:

1. **配列名に gem 名のプレフィックスを付ける**（`--vn gpu_scale_$*_spv`）。生成される
   `const uint32_t` 配列は外部リンケージを持つため、同じ名前のシェーダーを持つ 2 つの gem を
   1 つの mruby にリンクすると衝突します。
2. **各ヘッダーを `#include` する `.c` ファイルは 1 つだけにする**（ヘッダー内に配列定義が
   あるため）。
3. **glslang `16.6.0` に固定する**（`glslangValidator --version` が
   `Glslang Version: 11:16.6.0` を返すもの）。1 行目にバージョンコメント（`// 1116.6.0`）が
   入り、版が違うと出力 SPIR-V も変わりえます。Ubuntu 24.04 の `glslang-tools` は 15.1.0
   なので一致しません。[Khronos の glslang 16.6.0 リリース](https://github.com/KhronosGroup/glslang/releases/tag/16.6.0)
   か macOS の Homebrew を使ってください。
4. **`make -C shader` の後は `.comp` と `*_spv.h` を一緒にコミットする。**
5. **`spirv-val` で検証する:**

   ```sh
   ruby -e 'STDOUT.binmode; STDOUT.write(ARGF.read.scan(/0x\h{8}/).map(&:hex).pack("V*"))' \
     src/shader/scale_spv.h > scale.spv
   spirv-val --target-env vulkan1.1 scale.spv
   ```

   `mruby-gpu-runtime` は Vulkan 1.1 でインスタンスを作るため、`vulkan1.1` で検証します。
   各 `*_spv.h` には 1 モジュールだけを入れ、関係ない 8 桁の 16 進リテラルを混ぜないでください。

---

## 4. C からシェーダーを呼ぶ（`gpu_runtime.h`）

gem が include するランタイムヘッダーは `<gpu_runtime.h>` だけです。すべての関数は
第 1 引数に `mrb_state *mrb` を取り、記述子構造体は designated initializer で埋め、
失敗時は Ruby 例外を発生させます（`gpu_rt_pipeline_create` に非 NULL の `error_out` を
渡した場合を除く）。

### 4.1 `gem_init` での API バージョン確認と `gem_final` での解放

`gem_init` の**最初**でリテラルのバージョン番号（`GPU_RT_API_VERSION_*` マクロではない）を
渡して `gpu_rt_require` を呼び、`gem_final`（`mruby-gpu-runtime` がデバイスを破棄する前に
呼ばれる）でキャッシュしたパイプラインハンドルを解放します。

```c
static gpu_rt_pipeline *g_scale_pipe;

void mrb_mruby_gpu_scale_gem_init(mrb_state *mrb) {
  gpu_rt_require(mrb, 0, 1);

  struct RClass *gpu   = mrb_module_get(mrb, "GPU");
  struct RClass *scale = mrb_define_module_under(mrb, gpu, "Scale");
  struct RClass *buf   = mrb_define_class_under(mrb, scale, "Buffer", mrb->object_class);
  MRB_SET_INSTANCE_TT(buf, MRB_TT_CDATA);
  mrb_undef_class_method(mrb, buf, "new");
  /* クラスメソッド・インスタンスメソッドを定義 ... */
}

void mrb_mruby_gpu_scale_gem_final(mrb_state *mrb) {
  gpu_rt_pipeline_release(mrb, g_scale_pipe);
  g_scale_pipe = NULL;
}
```

clang 9 以降 / GCC 12 以降では `gpu_rt_require` が `__FILE_NAME__` を使うため、
ソースツリーのディレクトリパスはバイナリに埋め込まれません（古いコンパイラは `__FILE__`）。
`gpu_rt_require` は Vulkan を起動しません。

### 4.2 コンテキスト・機能・上限

```c
gpu_rt_context *ctx = gpu_rt_context_get(mrb);   /* 初回呼び出しで Vulkan を起動 */
```

デバイスは gem ではなく利用者が `GPU.device=` または `MRUBY_GPU_DEVICE` で選びます。
任意機能や大きなレイアウトを使う前に次で確認できます。

- `gpu_rt_context_info(mrb, ctx, &info)` — デバイス名、Vulkan API バージョン、
  `max_workgroups`、インデックス、`gpu_rt_device_type`。
- `gpu_rt_context_has_feature(mrb, ctx, feat)` — `GPU_RT_FEATURE_STORAGE_8BIT`、
  `GPU_RT_FEATURE_TIMESTAMP_QUERY`、`GPU_RT_FEATURE_SUBGROUPS`、
  `GPU_RT_FEATURE_MEMORY_BUDGET`。
- `gpu_rt_context_limits(mrb, ctx, &limits)` — `max_storage_buffers`、
  `max_uniform_buffers`、`max_push_constant_size`、`max_uniform_buffer_size`。
- storage buffer 1 個の最大バイト数: `GPU.info[:max_storage_buffer_size]`
  （`maxStorageBufferRange`。Vulkan の保証最小値は 128 MiB）。`gpu_rt_buffer_create` は
  32bit ワードに切り上げたサイズが上限を超える場合に即座に `ArgumentError` を発生させます。

### 4.3 パイプライン（自動キャッシュ）

```c
#include "shader/scale_spv.h"   /* const uint32_t gpu_scale_scale_spv[] */

typedef struct scale_push_constants {
  uint32_t n;
  float    scale;
} scale_push_constants;

static gpu_rt_pipeline *ensure_scale_pipeline(mrb_state *mrb, gpu_rt_context *ctx) {
  if (!g_scale_pipe) {
    gpu_rt_layout layout = {
      .storage_buffers    = 2,
      .push_constant_size = (uint32_t)sizeof(scale_push_constants),
      /* .uniform_buffers = 0（デフォルト） */
    };
    g_scale_pipe = gpu_rt_pipeline_create(
        mrb, ctx, gpu_scale_scale_spv, sizeof(gpu_scale_scale_spv),
        &layout, "scale", NULL);
  }
  return g_scale_pipe;
}
```

- `error_out = NULL` なら失敗時に `GPU::CompileError`（メモリ不足・デバイス異常・機能不足の
  場合は対応するサブクラス）が発生します。例外にせず `operation` / `reason` / `vk_result` /
  `kind` を受け取りたい場合は `gpu_rt_error *` を渡します。
- パイプラインは `(layout, SPIR-V バイト列)` でキャッシュされます。同じ内容で
  `gpu_rt_pipeline_create` を再度呼んでも再コンパイルされず、同じデバイスパイプラインを指す
  別ハンドルが返ります。各ハンドルは `gpu_rt_pipeline_release` で 1 回ずつ解放してください。

### 4.4 バッファ・map・GC 安全性

`size = 0` のまま `dtype`・`ndim`・`shape` を指定する形を推奨します。

```c
gpu_rt_buffer_desc desc = {
  .usage = GPU_RT_BUFFER_STORAGE,
  .dtype = GPU_RT_DTYPE_FLOAT32,
  .ndim  = 1,
  .shape = { n },
};
gpu_rt_buffer *out = gpu_rt_buffer_create(mrb, ctx, &desc);
/* すぐに wrap する: 以降に例外が起きても GC が `out` を解放する */
mrb_value result = gpu_rt_buffer_wrap(mrb, buffer_class(mrb), out);
```

不具合を防ぐ 4 つの原則:

1. **例外が起きうる処理の前に必ず wrap か release する。** wrap しないバッファは
   `gpu_rt_buffer_release(mrb, buf)` で解放します。
2. **`gpu_rt_buffer_create` 中に GC が走る前提で書く。** 使用量が
   `GPU.memory[:gc_threshold]` 分増えたとき、確保に失敗したとき、`GPU_CORE_GC_STRESS=1`
   指定時の毎回に、ランタイムがフル GC を起動します（必要ならバッチもフラッシュします）。
   使用中の `gpu_rt_buffer *` を持つ Ruby オブジェクトは到達可能に保ってください（VM スタック上の
   `self` や引数は安全です。アリーナから外れるオブジェクトは `mrb_gc_protect` 等で保護します）。
   4.0 より後の mruby では、ランタイムがバッファごとに使用量を報告するため、mruby 自身の GC も
   ここで走ることがあります。GPU バッファについて gem から `mrb_gc_adjust_memory_usage()` を
   呼ばないでください（二重に数えられます）。
3. **バッファの内容は未定義とみなす。** バッファプールから以前の所有者のデータが残ったメモリが
   返る場合があります。必ず書いてから読んでください。
4. **安全に map / unmap する。** Ruby の入力検証は `gpu_rt_buffer_map` の前に済ませるか、
   一時 C バッファに `memcpy` してすぐ `gpu_rt_buffer_unmap` してください。map と unmap の
   間で例外が起きるとファイナライザまで map 状態が残り、`GPU.profile` の転送時間も膨らみます。
   二重 map は禁止、ディスパッチ前に unmap、サイズ 0 のバッファのポインタは参照しないでください。
   Ruby の `Array` に多数の要素を積むループは `mrb_gc_arena_save` / `mrb_gc_arena_restore`
   で囲みます。

`mruby-gpu-narray` に依存する場合は独自のバッファクラスを作らず、`gpu_rt_buffer_get(mrb, obj)`
（非バッファは `TypeError`）または `gpu_rt_buffer_check(mrb, obj)`（`NULL` 返却）で取得し、
`gpu_rt_buffer_dtype` / `gpu_rt_buffer_ndim` / `gpu_rt_buffer_shape` / `gpu_rt_buffer_count`
で属性を読み、出力は `gpu_rt_buffer_wrap(mrb, mrb_obj_class(mrb, self), out)` で返します。

### 4.5 ディスパッチと同期

```c
scale_push_constants pc = { .n = n, .scale = (float)factor };
gpu_rt_buffer *bufs[2] = { in, out };   /* set 0, binding 0 と 1 */
gpu_rt_dispatch_desc d = {
  .pipeline           = pipe,
  .buffers            = bufs,
  .buffer_count       = 2,
  .push_constants     = &pc,
  .push_constant_size = (uint32_t)sizeof(pc),
  .groups             = { (n + 255u) / 256u },
  .label              = "scale",
};
gpu_rt_dispatch(mrb, &d);               /* 共有の遅延バッチに記録 */
```

- `groups[1]` / `groups[2]` の `0` は `1` 扱いです。`groups[0] == 0` は何もしないディスパッチです。
- `label` はエラーメッセージと `GPU.profile` に出ます。Ruby メソッドを実装する C 関数から直接
  `gpu_rt_dispatch` を呼ぶと、`GPU.profile` が呼び出し元の `file:line` を記録できます。
- 結果が必要になるまで実行されません。`gpu_rt_buffer_map` / `gpu_rt_buffer_sync` はそのバッファに
  触れるバッチだけを、`gpu_rt_sync` は未実行の全ディスパッチを待ちます。`GPU.sync_mode = :eager`
  では即座に実行されます。
- `gpu_rt_pending(mrb, ctx)` は未実行のディスパッチ数を返します。

### 4.6 エラー処理

例外クラス階層は `mruby-gpu-runtime` が定義しています。

```
StandardError
├── GPU::Error
│   ├── GPU::DeviceError       # デバイスなし、初期化失敗、device lost
│   ├── GPU::OutOfMemoryError  # ホスト/デバイスメモリやプール上限
│   ├── GPU::UnsupportedError  # 拡張・機能・フォーマット非対応
│   └── GPU::CompileError      # シェーダー/パイプライン生成失敗
└── ArgumentError
    └── GPU::ShapeError        # サイズや形状の不一致
```

C 側で同じクラスを発生させるには `gpu_rt_error_class(mrb, kind)` を使います。

```c
mrb_raisef(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE),
           "shape mismatch: %d vs %d", (int)n, (int)m);
```

引数の型や値の誤りは `GPU::Error` ではなく `TypeError` や `ArgumentError` にします。

### 4.7 `mrblib/` での Ruby ラッパー

使いやすいヘルパーは `mrblib/` に置きます（`examples/minimal_gem/mrblib/gpu_scale.rb`）:

```ruby
module GPU
  module Scale
    def self.scale(values, factor)
      Buffer.from_array(values).scale(factor).to_a
    end
  end
end
```

---

## 5. C を書かずにシェーダーを呼ぶ（`mruby-gpu-kernel`）

独自の C バインディングやコンパイラ不要の gem が必要ない場合は、`mruby-gpu-kernel`
（`mruby-gpu-narray` と `mruby-gpu-runtime` 上で動作）に依存して Ruby だけで書けます。

```ruby
spec.add_dependency 'mruby-gpu-narray', github: 'yujiteshima/mruby-gpu-narray', branch: 'main'
spec.add_dependency 'mruby-gpu-kernel', github: 'yujiteshima/mruby-gpu-kernel', branch: 'main'
spec.add_dependency 'mruby-gpu-runtime', github: 'yujiteshima/mruby-gpu-runtime', branch: 'main'
```

### 5.1 トレース方式: `GPU.fuse` / `GPU.kernel` / `map` / `sum`

`mruby-gpu-kernel` は Ruby ブロックをプロキシオブジェクトで 1 回トレースし、GLSL を
生成して SPIR-V にコンパイル（または AOT テーブルから取得）し、共有バッチに積みます。

```ruby
# C も GLSL も書かずに要素ごとのスケール演算:
scale_by = GPU.fuse { |x, s| x * s }
out = scale_by.call(a, 2.5)            # 配列全体とスカラー、形状はブロードキャスト

# 再利用可能なカーネルとリダクション:
k = GPU.kernel { |x, y| where(x > y, x - y, 0) }
d = k.call(a, b)
total = a.sum { |x| x * x }            # 1 ディスパッチの float32 リダクション

# コンパイルせずに生成 GLSL だけ確認:
puts GPU.kernel_source { |x| x * 2 + sin(x) }
```

要点:

- 制御構文は `where(cond, a, b)`（`&`, `|`, `!` と括弧付きの比較）および固定回数の
  `iterate(init, count) { |acc, i| ... }` を使います。
- ブロック内で `index`、`index(d)`、`row`、`col` で要素座標を参照できます。
- `mruby-gpu-kernel` の AOT テーブルで事前コンパイルすると、実行時に
  `glslangValidator` が不要になります（`GPU_KERNEL_AOT=strict` で実行時コンパイルを禁止可能）。
- 制限: トレース方式は出力 1 つで、近傍の任意インデックス参照や共有メモリは書けません。

### 5.2 Ruby から手書き GLSL を実行する: `GPU::RawKernel`

> **警告 — 信頼できるコード専用です。** `GPU::RawKernel` は渡された GLSL 文字列を
> そのまま `glslangValidator` に渡し、生成された SPIR-V を GPU ドライバで実行します。
> シェーダーはバインドされた storage buffer へ直接アクセスします。信頼できない GLSL を
> 渡すと、GPU のハングやリセット、範囲外アクセスによる意図しない GPU メモリの読み書き、
> シェーダーコンパイラの不具合を引き起こす可能性があります。**ユーザー入力や信頼できない
> GLSL を `GPU::RawKernel` / `GPU.raw_kernel` に絶対に入れないでください。**

近傍ステンシル、共有メモリタイル、in-place 更新、複数出力バッファなどトレース方式で
書けない処理には、`GPU::RawKernel`（`mruby-gpu-kernel#31` で追加）が使えます。

```ruby
scale_raw = GPU::RawKernel.new(<<~GLSL, buffers: 2, push_constants: 8)
  #version 450
  layout(local_size_x = 256) in;
  layout(set = 0, binding = 0) readonly buffer InBuf  { float src[]; };
  layout(set = 0, binding = 1) writeonly buffer OutBuf { float dst[]; };
  layout(push_constant) uniform PC { uint n; float scale; } pc;
  void main() {
      uint idx = gl_GlobalInvocationID.x;
      if (idx < pc.n) { dst[idx] = src[idx] * pc.scale; }
  }
GLSL

dst = GPU::SFloat.new(a.size)
scale_raw.call(a, dst, groups: (a.size + 255) / 256, push: [a.size, 2.5].pack("Ve"))
```

仕様の要点:

- エントリポイントは `"main"`、`local_size_x/y/z` は GLSL 内で宣言します。
- `buffers:`（必須）は `set = 0, binding = 0 .. buffers - 1` の storage buffer 数です。
  `GPU::SComplex` を含む任意の `GPU::NArray` を渡せ、in-place 更新や同一バッファの共有もできます。
- `push_constants:`（既定 `0`、4 の倍数）は push constant のバイト数です。`push:` で
  ぴったりそのバイト列（例: `[n, scale].pack("Ve")`）を渡します（`0` のときは省略）。
- `groups:`（必須）は整数 `gx` または `[gx, gy, gz]` です。いずれかが `0` の場合は
  引数検証のみ行ってディスパッチせず `nil` を返します。
- `#call` は `nil` を返し、`"raw"` ラベルで共有の遅延バッチに記録します。
- パイプラインは `mruby-gpu-runtime` 側で `(layout, SPIR-V)` ごとにキャッシュされ、
  `GPU::RawKernel` が GC されるときにハンドルが解放されます。
- 完全一致する GLSL が AOT テーブルにあれば `glslangValidator` なしで読み込まれます。
  なければ実行時にコンパイルします（`GPU_KERNEL_AOT=strict` 時は `GPU::CompileError`）。

---

## 6. フィクスチャを使ったテスト

`mruby-gpu-runtime`、`mruby-gpu-narray`、`mruby-gpu-image` と同じ規約に合わせます。

### 6.1 CI 向けの出力形式

CI テンプレートは終了ステータスだけでなく標準出力を検査します。

- 各アサーションで `PASS <label>` / `FAIL <label>: <detail>` を出力します。
- `<件数> tests, ` で始まる集計行（例: `29 tests, 29 passed, 0 failed`）を出力すると、
  GitHub Actions のジョブサマリーに件数が表示されます。
- `$fail == 0` のときだけ、ちょうど `ALL TESTS PASSED` の行を出力します。
- 意図的にスキップするテストは `SKIP` で始まる行を出します（意図的なスキップがある場合のみ
  CI の `FAIL_ON_SKIP: 'false'` を使います）。

### 6.2 ゴールデンリファレンス（フィクスチャ）

CI に Python / NumPy / SciPy を要求しないよう、期待値は `test/fixtures/` にコミットします。

```
test/
  fixtures/
    scale_ref.txt        # オフラインで生成してコミット
  scale_test.rb          # GPU の結果と scale_ref.txt を比較
```

規模の大きいライブラリでは `tools/` に生成スクリプトを置きます（`mruby-gpu-narray` の
`tools/fft_reference.py`・`tools/npy_fixtures.py`、`mruby-gpu-image` の
`tools/ndimage_fixtures.py` など）。フィクスチャの先頭コメントに生成ツールのバージョンを
記録し、生成結果をリファレンス側で読み直す `--check` モードを用意しておくと安心です。

### 6.3 浮動小数点の許容誤差

float32 の丸めや FMA の扱いは GPU やドライバごとにわずかに異なります。

- 絶対誤差と相対誤差を組み合わせます:

  ```ruby
  tol = eps * (1.0 + expected[i].abs)
  (expected[i] - actual[i]).abs <= tol
  ```

  `scale_test.rb` では `eps = 1e-5` を使っています。多段フィルタやリダクションでは
  生成スクリプト側でケースごとの許容誤差を出力するのが確実です。
- 必要に応じて `NaN`、`+Inf`、`-Inf`、`-0.0` も個別に確認します。
- 非正規化数（denormal）を 0 にフラッシュする GPU がある点に注意してください。

### 6.4 確認したいテスト項目

- **フィクスチャケース**: 0、負数、小数、空配列を含む。
- **ワークグループ境界**: `0`, `1`, `local_size_x - 1`, `local_size_x`,
  `local_size_x + 1`, および `2 * local_size_x` 超の非倍数（`256` なら
  `0, 1, 255, 256, 257, 513`）。
- **入力不変性と連鎖**: 出力が出元バッファを上書きしていないこと。
- **遅延バッチと eager モード**: `:deferred` 時はディスパッチ後に `GPU.pending >= 1`、
  読み取り後に `0` になること。`GPU.sync_mode` は `ensure` で必ず元に戻します。
- **プロファイララベル**: `GPU.profile { ... }` 内で実行し、
  `prof.dispatches.map { |d| d[:label] }` に想定ラベルが含まれること。
- **エラー経路**: `TypeError` / `ArgumentError` / `GPU::ShapeError`（実行時コンパイルありなら
  `GPU::CompileError` も）、`.new` を禁止しているなら `NoMethodError`。
- **連続割り当て**: 入力バッファを保持したまま一時バッファを多数作成するループ。

### 6.5 `GPU_CORE_GC_STRESS=1` での実行

テストは常に通常実行とストレス実行の 2 回流します。

```sh
./build/host/bin/mruby test/scale_test.rb
GPU_CORE_GC_STRESS=1 ./build/host/bin/mruby test/scale_test.rb
```

`GPU_CORE_GC_STRESS=1` を付けると、バッファ作成のたびにフル GC が走り、そこで解放された
バッファはプールに戻さずデバイスへ返され、解放済みホスト管理レコードには固定パターンが
書き込まれて終了時まで保持されます。ダングリングハンドルを持つ C / Spinel バインディングは、
再利用された別バッファを誤読せずその場で失敗します。

`GPU.memory[:gc_runs]` やプールヒット数の厳密な件数を調べるテストは、`GPU_CORE_GC_STRESS`
有効時に条件を緩めるかガードしてください（`test/runtime_test.rb` と
[`docs/ci-template.md`](ci-template.md#gc_stress) 参照）。

### 6.6 `/tmp` を前提にしない（Android・組み込み対応）

テストやフィクスチャに `/tmp/...` を直書きしないでください。Android アプリや一部の組み込み
環境では `/tmp` に書けなかったり存在しなかったりします。

- フィクスチャはスクリプト相対で解決します:
  `File.join(File.dirname(__FILE__), "fixtures", "scale_ref.txt")`。
- 一時ファイルを書くテスト（`mruby-gpu-narray` の `.npy` テストなど）はテストディレクトリ内
  （または引数・環境変数で指定された場所）に書き、`ensure` で削除します。

### 6.7 両対応 gem のツインテスト（`test/spinel/`）

Spinel バインディング（`spin.toml`）を持つ場合は、共通プログラムと `.expected` を
`test/spinel/test/` に置き、`TWIN_TESTS` に列挙することで mruby と Spinel の出力が
バイト単位で一致することを CI で検証できます。

---

## 7. Mesa lavapipe での CI

GitHub ホステッドランナーには GPU がないため、CI では Mesa **lavapipe**（CPU 実装）上で
Vulkan を動かします。[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) を自分の
gem にコピーし、先頭の `Inputs` セクションだけ書き換えてください（詳細は
[`docs/ci-template.md`](ci-template.md)）。

SPIR-V ヘッダーをコミットする単体 gem（`examples/minimal_gem/` 相当）の典型的な設定:

```yaml
env:
  GEM_NAME: mruby-gpu-scale
  TEST_FILE: test/scale_test.rb
  FAIL_ON_SKIP: 'true'
  TEST_GEMS: ''
  MRUBY_MASTER: 'false'      # 'true' で mruby の master ブランチでも自分のスイートを実行
  MRUBY_MASTER_CHECK: ''
  SPIRV_FILES: src/shader/*_spv.h
  SPIRV_TARGET_ENV: vulkan1.1
  SHADER_BUILD: make -C shader
  GLSLANG_VERSION: '16.6.0'
  GLSLANG_SHA256: 2c34071f56ecf39d16233294d3739cf43f981fd39080f2fd9dccb782101191ce
  CORE_SOURCES: ''           # Spinel 用コアを分離したら 'src/core/*.c'
  CORE_LIBRARIES: ''
  SPIN_TEST_DIR: ''          # Spinel バインディングを追加したら 'test/spinel'
  SPINEL_COMMIT: 4aba5e87db417f0a2dfc85a9422798738163a916
  TWIN_TESTS: ''
  GC_STRESS: 'true'
  DOWNSTREAM: ''
```

自動検証される内容:

1. **`Check the SPIR-V`** — `SPIRV_FILES` を一度削除し、固定版の glslang `16.6.0` で
   再生成して差分・未追跡・削除がないことを確認したうえで、各モジュールに
   `spirv-val --target-env vulkan1.1` を実行します。
2. **`Build the core alone`**（`CORE_SOURCES` 指定時） — mruby ヘッダーなしで `gcc` と
   `clang` の両方・`-Wall -Werror` で各コアファイルをコンパイルします。
3. **`spin test`**（`SPIN_TEST_DIR` 指定時） — `ubuntu-24.04` と `ubuntu-24.04-arm` で
   `spin test` を通常と `GPU_CORE_GC_STRESS=1` で実行します。
4. **`test` マトリクス** — `ubuntu-24.04`（x86-64）と `ubuntu-24.04-arm` で mruby
   `3.4.0` と `4.0.0` をビルドし、`VK_ICD_FILENAMES` に lavapipe ICD（`lvp_icd.x86_64.json`
   または `lvp_icd.json`）を設定し、mruby が `GEM_NAME` を別ディレクトリに再 clone して
   いないことを確認して、`TEST_FILE` を通常と `GPU_CORE_GC_STRESS=1` の 2 回実行します。
   `MRUBY_MASTER: 'true'` にすると、mruby の `master` でも同じことをするジョブが 1 つ増えます。

Spinel や下流スイートを含まない最小の CI 例は
[`.github/workflows/minimal-gem.yml`](../.github/workflows/minimal-gem.yml) を参照してください。

なお CI テンプレートでは `mruby-gpu-runtime` が `mrbgem.rake` の `add_dependency`
経由で取得されるため、CI が通ること自体が依存指定の検証にもなります。

---

## 8. 実機での確認

lavapipe でわかるのは正しさだけです。速度、メモリやバッファ上限、シェーダーコンパイラの挙動、
ドライバ固有の癖は実機で確認する必要があります。リリース前に次の実機で動かして記録してください。

- **Raspberry Pi 5**（VideoCore VII / Mesa V3DV）
- **Apple M6**（MoltenVK）
- **Jetson AGX Orin**（`GPU.info` や `vulkaninfo --summary` を実機上で記録）

これまでに確認済みの `max_storage_buffer_size`（`maxStorageBufferRange`）
（[`README.md`](../README.md#the-largest-storage-buffer) より）:

| デバイス | ドライバ | `max_storage_buffer_size` |
|---|---|---|
| Raspberry Pi 5: V3D 7.1.10.2 | V3DV (Mesa 25.2.8) | 1073741824 (1 GiB) |
| Apple M6 | MoltenVK 1.4.2 | 4294967295 (4 GiB − 1 バイト) |
| Apple M6、Android Emulator 37.3.10（`-gpu host`） | KosmicKrisp (Mesa 26.3.0-devel) | 4294967295 |
| CI の `ubuntu-24.04` / `ubuntu-24.04-arm` | lavapipe (Mesa 25.2.8) | 134217728 (128 MiB) |

Vulkan の保証最小値は **storage buffer 4 個**、**uniform buffer 12 個**、
**push constant 128 バイト**、**uniform buffer 16 KiB**、**storage buffer 128 MiB** です。

### 実機確認チェックリスト

1. **デバイス情報と上限を記録する:**
   - `GPU.info`（デバイス名、`api_version`、`max_workgroups`、
     `max_storage_buffer_size`、`device_type`、`features`）
   - `GPU.memory[:heap_bytes]`
   - `gpu_rt_context_limits`（保証最小値を超えるレイアウトを使う場合）
   - `vulkaninfo --summary`、OS バージョン、ボード/ハードウェア、mruby バージョン
2. **テスト一式を実行する**（通常実行と `GPU_CORE_GC_STRESS=1` の両方）。
3. **同一マシン上の別ドライバと比較する**（例: Raspberry Pi 5 で
   `MRUBY_GPU_DEVICE=llvmpipe mruby test/scale_test.rb`）。
4. **`GPU.profile` と `GPU.benchmark` で計測する**（`timestamps: true` と
   `timestamps: false` の両方）。
   - **KosmicKrisp**（Android Emulator `-gpu host` の Mesa 26.3.0-devel）の注意点:
     タイムスタンプクエリが同一値や 0 を返す既知の問題があります
     （[mesa#16668](https://gitlab.freedesktop.org/mesa/mesa/-/issues/16668)）。
     GPU 時間が異常な場合は `timestamps: false` を指定してください。
   - **Raspberry Pi 5（V3DV）**の注意点: シェーダーコンパイル統計は
     `MESA_SHADER_CACHE_DISABLE=true V3D_DEBUG=shaderdb` で確認できます。
5. **確認結果を README と PR 説明に残す**（デバイス名・ドライバ・OS・mruby バージョンを明記）。

---

## 9. 公開と `mruby/mgem-list` への登録

### 公開前チェックリスト

- `spec.license` と一致するライセンスファイル（例: MIT の `LICENSE`）。
- `README.md` に必要環境（`libvulkan-dev` / Homebrew Vulkan、埋め込み SPIR-V なら実行時
  glslang 不要）、`build_config.rb` 例、API 例、テスト実行コマンド、動作確認済み実機を記載。
- `main` ブランチがクリーンで、mruby 3.4.0 / 4.0.0 × x86-64 / arm64 の CI がすべて緑。
- `mruby-gpu-runtime`（や他の GPU gem）をローカルパスで書かない `build_config.rb` でも、
  `mrbgem.rake` の `add_dependency` から GitHub 取得できることを確認済み。
- `spec.version` と一致するバージョンタグ（例: `v0.1.0`）を打つ。
- [`mruby/mgem-list`](https://github.com/mruby/mgem-list) の命名規約:
  - プレフィックスは `mruby-`（例: `mruby-gpu-scale`）。
  - 小文字をハイフン（`-`）で区切り、アンダースコアや CamelCase は使わない。

### `mgem-list` の YAML 形式

`mruby/mgem-list` への PR でリポジトリ直下に `<gem-name>.gem` を追加します。
既存の `mruby-gpu-narray.gem` と `mruby-gpu-kernel.gem` は次の形式です。

```yaml
# mruby-gpu-narray.gem
name: mruby-gpu-narray
description: Numo-like N-dimensional array computed on the GPU via Vulkan Compute
author: Yuji Teshima
website: https://github.com/yujiteshima/mruby-gpu-narray
protocol: git
repository: https://github.com/yujiteshima/mruby-gpu-narray.git
branch: main
license: MIT
```

```yaml
# mruby-gpu-kernel.gem
name: mruby-gpu-kernel
description: Trace a Ruby block into a Vulkan compute shader for mruby-gpu-narray
author: Yuji Teshima
website: https://github.com/yujiteshima/mruby-gpu-kernel
protocol: git
repository: https://github.com/yujiteshima/mruby-gpu-kernel.git
branch: main
dependencies:
  - mruby-gpu-narray
license: MIT
```

`mruby-gpu-scale` のような gem の場合は次のようになります。

```yaml
name: mruby-gpu-scale
description: Scales a float32 buffer on Vulkan via mruby-gpu-runtime
author: Your Name
website: https://github.com/you/mruby-gpu-scale
protocol: git
repository: https://github.com/you/mruby-gpu-scale.git
branch: main
license: MIT
```

`mgem-list` の既定ブランチは `master` なので `branch: main` を必ず書きます。
`dependencies:` にはすでに `mruby/mgem-list` に登録済みの gem だけを書きます
（`mruby-gpu-runtime` は未登録のため、登録されるまでは `mrbgem.rake` 側の
`github: 'yujiteshima/mruby-gpu-runtime', branch: 'main'` を残してください）。

---

## 10. サンプル gem の案内（`examples/minimal_gem/`）

このガイドで説明したファイルはすべて [`examples/minimal_gem/`](../examples/minimal_gem/) に
そのまま動かせる形で置かれています。

- [`mrbgem.rake`](../examples/minimal_gem/mrbgem.rake) — `mruby-gpu-runtime` のみに依存
- [`shader/scale.comp`](../examples/minimal_gem/shader/scale.comp) と [`shader/Makefile`](../examples/minimal_gem/shader/Makefile) — GLSL コンピュートシェーダーと生成用 Makefile
- [`src/shader/scale_spv.h`](../examples/minimal_gem/src/shader/scale_spv.h) — glslang `16.6.0` で生成・コミット済みの SPIR-V ヘッダー
- [`src/gpu_scale.c`](../examples/minimal_gem/src/gpu_scale.c) — `gpu_rt_require`、`gpu_rt_context_get`、`gpu_rt_pipeline_create`、`gpu_rt_buffer_create`、`gpu_rt_buffer_wrap`、`gpu_rt_buffer_map`/`unmap`、`gpu_rt_dispatch`、`gpu_rt_pipeline_release` を使う C バインディング
- [`mrblib/gpu_scale.rb`](../examples/minimal_gem/mrblib/gpu_scale.rb) — `GPU::Scale.scale(values, factor)` ヘルパー
- [`test/fixtures/scale_ref.txt`](../examples/minimal_gem/test/fixtures/scale_ref.txt) と [`test/scale_test.rb`](../examples/minimal_gem/test/scale_test.rb) — フィクスチャ、境界値、遅延/eager バッチ、プロファイララベル、エラー、GC ストレスのテスト
- [`.github/workflows/minimal-gem.yml`](../.github/workflows/minimal-gem.yml) — SPIR-V 再生成 + `spirv-val` + lavapipe マトリクス CI

ローカルでビルド・テストする手順:

```sh
# 任意: SPIR-V の再生成（glslang 16.6.0 が必要）
make -C examples/minimal_gem/shader

# build_config.rb に次を追加:
#   conf.gem '/path/to/mruby-gpu-runtime'
#   conf.gem '/path/to/mruby-gpu-runtime/examples/minimal_gem'
# （macOS + Homebrew Vulkan では /opt/homebrew/include と /opt/homebrew/lib も追加）
cd /path/to/mruby
MRUBY_CONFIG=build_config.rb rake
./build/host/bin/mruby /path/to/mruby-gpu-runtime/examples/minimal_gem/test/scale_test.rb
GPU_CORE_GC_STRESS=1 ./build/host/bin/mruby /path/to/mruby-gpu-runtime/examples/minimal_gem/test/scale_test.rb
```
