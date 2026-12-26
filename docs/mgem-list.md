# `mruby-gpu-runtime` in `mruby/mgem-list`

`mruby-gpu-runtime` has been registered in
[`mruby/mgem-list`](https://github.com/mruby/mgem-list) since 2026-12-25
([mruby/mgem-list#583](https://github.com/mruby/mgem-list/pull/583)). mruby
finds it by its name:

```ruby
spec.add_dependency 'mruby-gpu-runtime'    # in the mrbgem.rake of a gem that needs it
conf.gem mgem: 'mruby-gpu-runtime'         # in a build_config.rb
```

mruby then clones the branch that the entry names, `main`, not a release tag.
Checked with mruby 3.4.0 and 4.0.0.

## `mruby-gpu-runtime.gem`

The entry, as it was merged:

```yaml
name: mruby-gpu-runtime
description: Vulkan Compute runtime shared by mruby GPU gems (device, buffers, batched dispatch)
author: Yuji Teshima
website: https://github.com/yujiteshima/mruby-gpu-runtime
protocol: git
repository: https://github.com/yujiteshima/mruby-gpu-runtime.git
branch: main
license: MIT
```

- `name`, `author` and `license` are those of `mrbgem.rake`.
- `description` has no `: ` (unlike `spec.summary` in `mrbgem.rake`, which
  contains `gems: device`): an unquoted `: ` in a YAML plain scalar fails to
  parse.
- `branch` is needed because the default branch is `main`, not `master`.

The entry has no version, so a release changes nothing in it.

## Changing the entry

1. Fork [`mruby/mgem-list`](https://github.com/mruby/mgem-list), or update your
   fork from `upstream/master`.
2. Edit `mruby-gpu-runtime.gem` at the root of the fork.
3. Check that it parses (and run `pre-commit` if it is installed):

   ```sh
   ruby -ryaml -e 'p YAML.safe_load(File.read("mruby-gpu-runtime.gem"))'
   ```

4. Push a branch to your fork and open a pull request against
   `mruby/mgem-list` (`master`).

## The gems that build on it

They are registered as well, and their `mrbgem.rake` names
`mruby-gpu-runtime` without a repository:

| Gem | Registered by |
|---|---|
| `mruby-gpu-narray` | [mruby/mgem-list#527](https://github.com/mruby/mgem-list/pull/527) |
| `mruby-gpu-kernel` | [mruby/mgem-list#546](https://github.com/mruby/mgem-list/pull/546) |
| `mruby-gpu-image` | [mruby/mgem-list#584](https://github.com/mruby/mgem-list/pull/584) |
| `mruby-gpu-camera` | [mruby/mgem-list#585](https://github.com/mruby/mgem-list/pull/585) |
