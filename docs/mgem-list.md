# Registering `mruby-gpu-runtime` in `mruby/mgem-list`

This document holds the ready-to-submit `.gem` entry and submission checklist
for [`mruby/mgem-list`](https://github.com/mruby/mgem-list).

> [!NOTE]
> The `.gem` entry intentionally avoids `: ` inside the `description` value
> (unlike `spec.summary` in `mrbgem.rake`, which contains `gems: device`),
> because an unquoted `: ` in a YAML plain scalar fails to parse.

## `mruby-gpu-runtime.gem`

```yaml
name: mruby-gpu-runtime
description: Vulkan Compute runtime shared by mruby GPU gems (device, buffers, batched dispatch)
author: Yuji Teshima
license: MIT
website: https://github.com/yujiteshima/mruby-gpu-runtime
protocol: git
repository: https://github.com/yujiteshima/mruby-gpu-runtime.git
branch: main
```

Field check against `mruby/mgem-list`'s `README.md` format:

- `name`: matches `MRuby::Gem::Specification.new('mruby-gpu-runtime')` in
  `mrbgem.rake` and uses lowercase dash-separated naming with the `mruby-`
  prefix.
- `description`: concise summary with no unquoted `: ` sequence.
- `author`: matches `spec.authors` in `mrbgem.rake`.
- `license`: matches `spec.license` (`MIT`) and `LICENSE`.
- `website` / `repository`: point to the canonical GitHub repository.
- `protocol`: `git`.
- `branch`: `main` (required because the default branch is `main`, not
  `master`).

## Submission steps (for the maintainer)

1. Confirm the release state first: `v0.1.0` already points to `6cb106b`. If
   you want `mgem-list` users pulling `main` to have a matching tag, decide
   whether to cut `v0.2.0` (with matching `mrbgem.rake` / `spin.toml` versions
   and a GitHub Release) before or alongside submitting the listing.
2. Fork [`mruby/mgem-list`](https://github.com/mruby/mgem-list) (or update your
   existing fork from `upstream/master`).
3. Add the YAML above as `mruby-gpu-runtime.gem` at the root of the fork.
4. Validate YAML parsing locally (and run `pre-commit` if installed):

   ```sh
   ruby -ryaml -e 'p YAML.safe_load(File.read("mruby-gpu-runtime.gem"))'
   ```

5. Commit and push to a branch on your fork, then open a pull request against
   `mruby/mgem-list` (`master`).
6. After the PR is merged into `mruby/mgem-list`, dependent gems
   (`mruby-gpu-narray`, `mruby-gpu-kernel`, `mruby-gpu-image`,
   `mruby-gpu-camera`) can switch from `github:` / `branch: 'main'` to
   `spec.add_dependency 'mruby-gpu-runtime'` once their builds verify against
   the registry entry.
