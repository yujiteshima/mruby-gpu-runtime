# CI template for mruby GPU gems

`.github/workflows/ci.yml` in this repository is written so that another mruby GPU gem can copy it. It builds mruby with the gem and runs the gem's tests on GitHub-hosted runners, which have no GPU. Vulkan runs on lavapipe, Mesa's CPU implementation.

## What it runs

| | |
|---|---|
| mruby | 3.4.0 and 4.0.0, and the `master` branch for the gem's own suite |
| Runners | `ubuntu-24.04` (x64) and `ubuntu-24.04-arm`; `master` on x64 only |
| Suites | the gem's own tests, and one suite for each line of `DOWNSTREAM` |

Every suite runs on both releases of mruby and on both runners. The gem's own suite runs once more with mruby's `master` ([`MRUBY_MASTER`](#mruby_master-and-mruby_master_check)). Each job:

1. installs the toolchain, the Vulkan loader, lavapipe, `glslangValidator` and `vulkaninfo`
2. prints the Vulkan device (`vulkaninfo --summary`), so the log shows that lavapipe was used
3. clones the downstream gems, if the suite has any
4. builds mruby with the `default` gembox, this checkout, the gems in `TEST_GEMS`, and the downstream gems
5. runs the test script and fails unless its output has the line `ALL TESTS PASSED`; the gem's own suite also fails on a `SKIP` line, unless `FAIL_ON_SKIP` is `'false'`

The job summary shows the test counts of each job.

Three more jobs run once, not per suite:

- `Check the SPIR-V` makes the SPIR-V the repository ships (`SPIRV_FILES`) again from the shader sources (`SHADER_BUILD`), with a fixed glslang release, and fails if the result differs from what is committed. Then it runs `spirv-val` on that SPIR-V and fails if a module is rejected.
- `Build the core alone` compiles the gem's core (`CORE_SOURCES`) with gcc and with clang, with `-Wall -Werror` and no mruby include path, and links it by itself (`CORE_LIBRARIES`). Then it runs the core's own tests (`CORE_TESTS`) on lavapipe, under AddressSanitizer, UndefinedBehaviorSanitizer and Khronos's validation layer.
- `spin test` builds Spinel at a pinned commit (`SPINEL_COMMIT`) and runs the programs of the gem's binding for Spinel (`SPIN_TEST_DIR`) on lavapipe, x64 and arm64.

The gem's own suite also runs the programs of `TWIN_TESTS` under mruby, and fails unless they print what `spin test` expects of Spinel. With `GC_STRESS`, the gem's own suite, the core's own tests and `spin test` run once more with a GC before every creation of a buffer.

## How to copy it

1. Copy `.github/workflows/ci.yml` to the same path in your gem.
2. Change the values under `Inputs`, near the top of the file:

   | Input | Meaning | Value in this repository |
   |---|---|---|
   | `GEM_NAME` | the name in your `mrbgem.rake` | `mruby-gpu-runtime` |
   | `TEST_FILE` | your test script, relative to the repository root | `test/runtime_test.rb` |
   | `FAIL_ON_SKIP` | whether your own suite fails when the test script prints a `SKIP` line | `'true'` |
   | `TEST_GEMS` | test-only gems inside your repository, listed in every suite | `test/capi` |
   | `MRUBY_MASTER` | whether your own suite runs with mruby's `master` too | `'true'` |
   | `MRUBY_MASTER_CHECK` | a Ruby expression that must be true in that build | `GPURuntimeTest.gc_adjust_memory_usage?` |
   | `SPIRV_FILES` | the SPIR-V your repository ships, for `spirv-val` | `test/capi/src/*_spv.h` |
   | `SPIRV_TARGET_ENV` | what `spirv-val` validates against | `vulkan1.1` |
   | `SHADER_BUILD` | a command that writes the files of `SPIRV_FILES` from the shader sources | `make -C test/capi/shader` |
   | `GLSLANG_VERSION` | the glslang release that `SHADER_BUILD` runs with | `'16.6.0'` |
   | `GLSLANG_SHA256` | the sha256 of that release's Linux x86_64 tarball | `2c34071f…191ce` |
   | `CORE_SOURCES` | the C files of your core, which must build with nothing of mruby | `src/core/*.c` |
   | `CORE_LIBRARIES` | the libraries your core links against, without `-l` | `vulkan` |
   | `CORE_TESTS` | C programs that test your core on its own | `test/core/*_test.c` |
   | `SPIN_TEST_DIR` | the spin application whose `test/*.rb` programs `spin test` runs | `test/spinel` |
   | `SPINEL_COMMIT` | the Spinel commit that `spin test` builds | `77102de8…3a3a` |
   | `TWIN_TESTS` | programs of `SPIN_TEST_DIR` that mruby runs too, against the same `.expected` | `test/spinel/test/gpu_test.rb test/spinel/test/errors_test.rb test/spinel/test/storage_limit_test.rb test/spinel/test/profile_test.rb` |
   | `GC_STRESS` | whether your own suite, `CORE_TESTS` and `spin test` run once more with `GPU_CORE_GC_STRESS=1` | `'true'` |
   | `DOWNSTREAM` | the gems that build on yours, one suite per line | mruby-gpu-narray, mruby-gpu-kernel, mruby-gpu-image and mruby-gpu-camera |

3. Nothing else needs to change. The matrix of mruby versions and runners is in the `test` job, if you need a different one.

### The test script

The workflow does not use the exit status of the test script. It checks the output: the script must print the line `ALL TESTS PASSED` when every test passes, and must not print it otherwise. `test/runtime_test.rb` in this repository is a small example.

To show the test counts in the job summary, also print a line that starts with `<number> tests, `, for example `14 tests, 14 passed, 0 failed`.

### `FAIL_ON_SKIP`

A test script can leave tests out and still print `ALL TESTS PASSED`. `test/runtime_test.rb` does this for the C API tests in a build without `test/capi`, and prints a line that starts with `SKIP`. With `FAIL_ON_SKIP: 'true'`, the gem's own suite fails when the output has such a line, so the CI cannot pass without those tests.

Set it to `'false'` if your script skips tests on purpose on lavapipe, for example a test that needs a limit lavapipe does not have. The `DOWNSTREAM` suites never check for `SKIP` lines, because their scripts belong to other gems.

With `'true'`, the first `spin test` also fails when a program skips itself (exit status 77). Only the run with `GPU_CORE_GC_STRESS=1` may skip one, and only for the switch: it fails when the reason a program gives (the line `skip <program>: <reason>`) does not name `GPU_CORE_GC_STRESS`. See `GC_STRESS`.

### `TEST_GEMS`

Gems that exist only for the tests and live inside your repository: directories relative to the repository root, separated by spaces. Each must have an `mrbgem.rake`. Every suite, the downstream ones too, lists them in the build configuration by path, right after your checkout.

This repository uses `TEST_GEMS: test/capi`. That gem gives `test/runtime_test.rb` a way to call the C API, and building it in every suite shows that it builds next to the downstream gems. A gem with no test-only gems sets `TEST_GEMS: ''`.

### `MRUBY_MASTER` and `MRUBY_MASTER_CHECK`

With `MRUBY_MASTER: 'true'`, the gem's own suite runs in one more job, `<gem> (mruby master, ubuntu-24.04)`, on an mruby built from its `master` branch. A gem may use something that only the next release of mruby will have, which the releases cannot test. And what a change in mruby breaks shows up before the release that brings it. The job does all that the other jobs of the gem's own suite do: `TEST_FILE`, `TWIN_TESTS`, and the second run of `GC_STRESS`. The `DOWNSTREAM` suites do not run on `master`.

`master` moves, so this job can fail in a pull request that has nothing to do with it. The build step prints the commit of mruby that it built.

`MRUBY_MASTER_CHECK` is a Ruby expression that must be true in that job; the job runs it before the tests. A gem that uses something of `master` where it finds it, and does without it elsewhere, passes its tests as well when it did not find it. The check fails then.

This repository uses:

```yaml
MRUBY_MASTER: 'true'
MRUBY_MASTER_CHECK: GPURuntimeTest.gc_adjust_memory_usage?
```

Its `mrbgem.rake` looks for `mrb_gc_adjust_memory_usage()` in mruby's headers ([README.md](../README.md#mruby-master-after-411-its-own-gc-counts-the-buffers)), and `GPURuntimeTest`, which `test/capi` defines, says whether the runtime was built to use it. `test/runtime_test.rb` checks the other side: that a runtime on 3.4.0 or 4.0.0 was not.

A gem that has nothing to check sets `MRUBY_MASTER_CHECK: ''`. A gem that tests on the releases only sets `MRUBY_MASTER: 'false'`. When mruby has made its next release, add it to the matrix of the `test` job.

### `SPIRV_FILES`, `SPIRV_TARGET_ENV`, `SHADER_BUILD` and the glslang version

The `Check the SPIR-V` job checks two things on every pull request, on no device at all:

1. **The committed SPIR-V matches its source.** A GPU gem commits its shaders as SPIR-V headers, so that it builds without glslang (see [Shaders in a GPU gem](../README.md#shaders-in-a-gpu-gem)). After a `.comp` is edited, its header has to be written again and committed with it. The job writes every header again and compares.
2. **The SPIR-V is valid.** A Vulkan driver does not have to check the SPIR-V it is given. It may accept an invalid module and misbehave later, and drivers differ in what they accept. `spirv-val`, from SPIRV-Tools, checks a module against the SPIR-V rules and the rules of one Vulkan version.

`SPIRV_FILES` lists file patterns relative to the repository root, separated by spaces. The job fails if a pattern matches no file.

- A file whose name ends in `.spv` is validated as it is.
- Any other file is read as a C header with one embedded module, the way `glslangValidator --vn` writes it. The job takes every `0x........` word of the file, in order, and validates the result. Such a header must hold one module and no other eight-digit hexadecimal constant.

`SPIRV_TARGET_ENV` is passed to `spirv-val --target-env`. mruby-gpu-runtime creates its Vulkan instance for Vulkan 1.1, so the value is `vulkan1.1`.

`SHADER_BUILD` is a shell command, run from the repository root, that writes the files of `SPIRV_FILES` from the shader sources. `glslangValidator` (the version below) and `make` are installed for it. The job:

1. deletes every file that `SPIRV_FILES` matches, so that the command writes each one again (`make` would skip a header that is newer than its `.comp`);
2. runs `SHADER_BUILD`;
3. fails if `git status` then shows any change, and says for each file what to do:

   | `git status` | Meaning |
   |---|---|
   | modified | The file no longer matches its source: run `SHADER_BUILD` and commit the result. If only the first line of a header differs, the header was made with another glslang version. |
   | new (untracked) | `SHADER_BUILD` writes a file that is not committed, for example the header of a new `.comp`. |
   | deleted | A committed file that `SHADER_BUILD` no longer writes, for example the header of a `.comp` that was removed. |

`SHADER_BUILD` must write nothing else that git sees. Files that git ignores are not compared, so a gem that builds its SPIR-V instead of committing it (with `shader/*.spv` in `.gitignore`, say) can use the same command: the job then only builds the files for `spirv-val`.

This repository uses:

```yaml
SPIRV_FILES: test/capi/src/*_spv.h
SHADER_BUILD: make -C test/capi/shader
```

A gem whose SPIR-V has no source in the repository sets `SHADER_BUILD: ''`, and the job only runs `spirv-val`. A gem that ships no SPIR-V sets `SPIRV_FILES: ''`, and the job then does nothing.

`GLSLANG_VERSION` and `GLSLANG_SHA256` fix the glslang that `SHADER_BUILD` runs with. The job downloads `glslang-<version>-linux-x86_64-release.tar.gz` from the [KhronosGroup/glslang releases](https://github.com/KhronosGroup/glslang/releases), checks its sha256, and puts its `bin` first on `PATH`. The version must be the one the committed headers were made with: `glslangValidator --vn` writes its version into the first line of each header (`// 1116.6.0` is generator 11, glslang 16.6.0), and another version may also compile a shader differently. Ubuntu's `glslang-tools` is not used for this: it is 15.1.0 on Ubuntu 24.04.

This repository uses glslang 16.6.0, which Homebrew also had on 2026-12-02. The sha256 is the one GitHub lists for the release asset, and the same as `shasum -a 256` of the downloaded file:

```yaml
GLSLANG_VERSION: '16.6.0'
GLSLANG_SHA256: 2c34071f56ecf39d16233294d3739cf43f981fd39080f2fd9dccb782101191ce
```

To move to another version, change both values, write every header again with that version, and commit the workflow and the headers together. GitHub shows the sha256 of each release asset; `gh api repos/KhronosGroup/glslang/releases/tags/<version> --jq '.assets[] | select(.name | endswith("linux-x86_64-release.tar.gz")) | .digest'` prints it.

The job checks the SPIR-V in the repository. It does not check SPIR-V that a gem generates when the program runs, as mruby-gpu-kernel does.

To run the same check by hand on an embedded module:

```sh
ruby -e 'STDOUT.binmode; STDOUT.write(ARGF.read.scan(/0x\h{8}/).map(&:hex).pack("V*"))' test/capi/src/inc_spv.h > /tmp/inc.spv
spirv-val --target-env vulkan1.1 /tmp/inc.spv
```

### `CORE_SOURCES` and `CORE_LIBRARIES`

A gem that has both forms, for mruby and for Spinel (`docs/spinel.md`), keeps the C they share in a core: `src/core/*.c`, which includes no mruby header and no Spinel header. mruby builds the core with the rest of the gem, so the suites alone would not notice a core file that includes `mruby.h`. The `Build the core alone` job does:

- It compiles each file of `CORE_SOURCES` by itself with `-std=gnu99 -O2 -Wall -Werror`, once with gcc and once with clang. The include path is the directories of the matched files, and nothing else: no mruby, no `include/`. A pattern that matches nothing fails the job.
- With `CORE_LIBRARIES` set, it links the objects and an empty `main()` with those libraries. Every function the core calls must then be in the core or in the libraries, so the core needs nothing from the binding.

This repository uses `CORE_SOURCES: src/core/*.c` and `CORE_LIBRARIES: vulkan`. A core that needs another gem's core to link sets `CORE_LIBRARIES: ''`, and a gem with no core yet sets `CORE_SOURCES: ''`, which skips the job's steps.

To run the same check on your machine (on macOS, add `-I/opt/homebrew/include` and `-L/opt/homebrew/lib`):

```sh
for f in src/core/*.c; do cc -std=gnu99 -O2 -Wall -Werror -Isrc/core -c "$f" -o "/tmp/$(basename "$f" .c).o"; done
echo 'int main(void) { return 0; }' > /tmp/core-main.c
cc /tmp/core-main.c /tmp/gpu_*.o -lvulkan -o /tmp/core-alone
```

### `CORE_TESTS`

C programs that call the core and nothing else, for what is easier to test in C than through a binding: when a handle is released, what the core does between two devices, or what it tells its hooks and in which order. The job `Build the core alone` runs them after it has linked the core:

- It compiles each file with the files of `CORE_SOURCES`, with `-Wall -Werror`, AddressSanitizer and UndefinedBehaviorSanitizer, once with gcc and once with clang. The include path is the core's, so a program that needs another header of the repository includes it by a relative path. A pattern that matches nothing fails the job.
- It runs each program on lavapipe twice: by itself, and with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`. With `GC_STRESS`, it does both once more with `GPU_CORE_GC_STRESS=1`.
- A run passes when the program prints the line `ALL TESTS PASSED` and exits with status 0, and the validation layer reports nothing. A memory error or a leak that the sanitizers find changes the exit status. The layer reports what the driver does not have to notice: a handle of another device, or an object that still exists when its device is destroyed.

This repository uses `CORE_TESTS: test/core/*_test.c`. README.md, "Build and test", says how to run them on your machine. A gem without such tests sets `CORE_TESTS: ''`, which skips the steps.

### `SPIN_TEST_DIR`, `SPINEL_COMMIT` and `TWIN_TESTS`

The binding for Spinel is tested with `spin test`, which compiles each `test/*.rb` of the directory it runs in and compares the program's output with its `test/*.rb.expected`. `SPIN_TEST_DIR` is such a directory: a spin application whose `spin.toml` names the repository root as a path dependency, so the programs run this checkout. A gem's mruby tests stay in `test/*.rb`, where `spin test` at the root would take them for its own, so the application has a directory of its own (`test/spinel` here, with its programs in `test/spinel/test/`).

The `spin test` job, on `ubuntu-24.04` and `ubuntu-24.04-arm`:

1. installs the toolchain, the Vulkan loader's development files and lavapipe
2. restores Spinel from the cache, keyed by `SPINEL_COMMIT`, the OS, the architecture and a hash of how Spinel is built: the job's `SPINEL_RUBY` and `SPINEL_BUILD`. On a miss it runs `SPINEL_BUILD` with Ruby `SPINEL_RUBY` (3.4; building Spinel needs Prism, which Ubuntu's Ruby 3.2 lacks): it clones `https://github.com/matz/spinel` at that commit, runs `make deps && make && make install`, and the installed tree is cached. The installed tree, not the build tree's `bin/` and `lib/`: the compiler also reads `builtins/` and `packages/`. A change to either variable changes the key, so the next run builds Spinel again instead of restoring one built the old way
3. runs `spin test` in `SPIN_TEST_DIR`, with `XDG_CACHE_HOME` in the runner's temporary directory, and fails if a program fails, or skips itself while `FAIL_ON_SKIP` is `'true'`
4. with `GC_STRESS`, runs `spin test` once more with `GPU_CORE_GC_STRESS=1`. It builds nothing again, runs every program, and fails if a program fails, or skips itself for a reason that does not name `GPU_CORE_GC_STRESS` while `FAIL_ON_SKIP` is `'true'`

`TWIN_TESTS` lists the programs that use only what both forms have. The `Test` job of the gem's own suite runs each with the mruby it has built (the gem and `TEST_GEMS`), and compares the output with the same `.expected`. A program that prints anything else under mruby, or that mruby ends with a status other than 0, fails the job, so the two bindings cannot drift apart unnoticed. A program may use what a test gem defines in mruby when `SPIN_TEST_DIR` defines the same in Ruby for Spinel: here `errors_test.rb` raises every kind of error through `GPURuntimeTest.fail_then_raise`, which `test/capi/src/core_test.c` defines for mruby and `test/spinel/gpu_runtime_test.rb` for Spinel.

A gem without a binding for Spinel sets `SPIN_TEST_DIR: ''` and `TWIN_TESTS: ''`, which skips the steps.

Move `SPINEL_COMMIT` in a pull request of its own: the first run after a move builds Spinel (6.5 minutes on these runners, on 2026-12-13), and later runs restore it from the cache.

### `GC_STRESS`

With `GPU_CORE_GC_STRESS=1` in the environment, the runtime's core runs the collect hook, a full GC, before every creation of a buffer (README.md, "Memory and the GC"). A binding that leaves the object of a buffer in use unreachable then frees it at once. Without the switch it frees it only when a GC happens to run inside the call. This is the check of the ownership rule in [docs/spinel.md](spinel.md), section 5.

With `GC_STRESS: 'true'`:

- the gem's own suite runs its test script a second time, with the variable, and fails as the first run does. The `DOWNSTREAM` suites do not run twice.
- `spin test` runs a second time, with the variable, and so does each program of `CORE_TESTS`.

What these GCs free goes back to the device, not to the pool, and the host record of every buffer freed while the switch is on is kept, filled with a fixed pattern, until the device shuts down. So a handle that a binding uses after its buffer was freed does not read the next buffer, as it could if the record and the device buffer came straight back to the creation that freed them (`test/spinel/test/dangling_test.rb`).

These GCs free buffers sooner, and what they free never reaches the pool, so a test that counts the core's GCs or the pool's hits cannot expect the same numbers. `test/runtime_test.rb` notices that a buffer nothing holds is freed at once, and then does not test those counts; where the pool's counts change, it asks the core whether the switch is on (`GPURuntimeTest.gc_stress?`). A Spinel program asks the core (`GPU_CORE_MEMORY_GC_STRESS`) and skips itself with exit status 77, as `test/spinel/test/collect_test.rb` does. The reason it prints must name `GPU_CORE_GC_STRESS`, or the run fails (see `FAIL_ON_SKIP`).

Set it to `'false'` when the gem's tests create no buffers.

### `DOWNSTREAM`

Each line adds one suite. A suite builds other gems on top of your checkout and runs their tests, so a change that breaks them shows up in your pull request, before it is merged.

```
<suite name> <test file> <owner/repository@branch> [<owner/repository@branch> ...]
```

- The suite name appears in the job name.
- The repositories are cloned from GitHub and listed in the build configuration by path, in the order given, after your checkout and `TEST_GEMS`. List a gem after the gems it depends on.
- The test file is relative to the root of the last repository on the line. The test runs from that directory.
- Always name the branch.

This repository uses:

```yaml
DOWNSTREAM: |
  narray test/narray_test.rb yujiteshima/mruby-gpu-narray@main
  kernel test/kernel_test.rb yujiteshima/mruby-gpu-narray@main yujiteshima/mruby-gpu-kernel@main
  image test/image_test.rb yujiteshima/mruby-gpu-narray@main yujiteshima/mruby-gpu-image@main
  camera test/camera_test.rb yujiteshima/mruby-gpu-narray@main yujiteshima/mruby-gpu-camera@main
```

A downstream suite builds the repositories on its line and nothing inside them, so a test-only gem of a downstream repository is not built. mruby-gpu-camera's tests that need its `test/capi` print a `SKIP` line in the `camera` suite and are not run there; its own CI runs them.

A gem that nothing builds on yet sets `DOWNSTREAM: ''`. Then only its own tests run.

## How dependencies are resolved

- **Your checkout is listed by path, and first.** When a downstream gem names your gem as a GitHub dependency (`spec.add_dependency 'your-gem', github: '...', branch: 'main'`), mruby uses the gem that is already in the build configuration and does not fetch it. So the code under test is the code in the pull request. The build step checks this: it fails if mruby fetched its own copy of `GEM_NAME`.
- **Gems that your gem depends on are not listed.** mruby fetches them the way it does for a user, from the `add_dependency` lines in `mrbgem.rake`. The build step prints the commit of each gem it fetched.
- **Name the branch in a GitHub dependency.** mruby clones `master` when `add_dependency` gives `github:` without `branch:`, and the mruby GPU gems have only `main`.
- **Export your headers if other gems include them.** mruby 4.0 adds a dependency's `include/` only to the gems that list it directly. See `spec.export_include_paths` in this repository's `mrbgem.rake`.

## Notes

- lavapipe's ICD file is `lvp_icd.x86_64.json` on x64 and `lvp_icd.json` on arm64. The workflow finds it with a glob and sets `VK_ICD_FILENAMES`.
- lavapipe checks that the code is correct. It says nothing about speed, or about the limits and behavior of a real GPU driver. Runs on devices (Raspberry Pi 5, Jetson, Apple silicon) are still needed for those.
- The `Read the inputs` job exists because a job matrix cannot read `env`. It turns the inputs into the list of suites, and `MRUBY_MASTER` into the job for `master`.
