# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `cfg_specs.reward_id` on monitor formulas and reward machines, and
  `cfg_specs.env_reward_id`: with `multi_objective: true` the reward vector has
  one component per reward id (ascending), each the raw weighted sum of its
  contributors. A contributor without a `reward_id` gets its own id.
- `reward_ids` in the episode record and in `cfg_test.res_file`, so a
  multi-objective result file names its components.
- `examples/cartpole/cfg0tr_mo.yml`, the multi-objective example, and
  `tests/test_multi_objective.py`.

### Removed

- `cfg_specs.keep_old_reward`: the env reward is controlled by
  `env_reward_weight` alone (`0` drops it).

### Fixed

- `multi_objective` sized `reward_dim`/`reward_space` from `keep_old_reward`
  while the returned vector followed `env_reward_weight`, so the two could
  disagree; both now come from the same reward groups.
- The multi-objective reward omitted reward-machine rewards.
- `cfg_test.res_file` crashed on any spec-wrapped config (deep copy of
  `stlrom.STLData` in the episode records).

## [0.3.1] - 2026-11-23

### Added

- **Documentation site** (`docs/`, `mkdocs.yml`, MkDocs Material +
  `mkdocstrings`): install, quickstart, concepts, specifications, reward shaping,
  reward machines, shielding, configuration and command-line references,
  plotting, troubleshooting, one page per example, and generated API pages.
  Built by `.gitlab-ci.yml` with `--strict` on every push and published to GitLab
  Pages from the default branch.
- `tests/test_example_configs.py`: guards that no example uses the retired
  `cfg_specs.cfg_rm` key and that every reward-machine transition condition is
  declared as a monitor formula — the failure mode that made MiniGrid's machine
  inert.

### Changed

- Dependencies: `wandb` and `ir-sim` were removed from the base install (nothing
  referenced them), and the notebook-only stack (`jupyter`, `ipympl`, `plotly`,
  `kaleido`) moved to a `notebooks` extra. `pip install rlrom` pulls 16 packages
  instead of 21.
- Example notebooks carry no stored outputs any more, and no longer import
  `bokeh`: the three heaviest shrink by ~2.5 MB in total.
- `rlrom.wrappers` is a regular package (it had no `__init__.py`), so static
  analysis — `mkdocstrings` among others — can collect it.

### Fixed

- `load_cfg(verbose=0)` expanded no `.yml`/`.stl` reference at all: the verbosity
  flag doubled as the switch that turns expansion off, so a
  `reward_machine: fsm.yml` reference stayed a string and reached the wrapper
  unresolved. `verbose` now only controls what is printed.
- MiniGrid: the reward machine is declared under `cfg_specs.reward_machines` with
  its label formulas in `monitor_formulas`; it was wired through the retired
  `cfg_specs.cfg_rm` key and never ran.

### Removed

- `examples/minigrid/blocked_unlock_pickup/` — an older task family whose configs
  used the retired `cfg_specs.cfg_rm` key, whose entry point imported `bokeh`,
  and whose machine conditions were not labels of the specification it loaded.
- `examples/cartpole/rm_stuck_left.yml` — an inert machine (`weight: 0`, and its
  condition `stuck_left` was never declared as a monitor formula).
- `examples/simglucose/` — needs the `simglucose` package, which is not a
  dependency; its notebook was not valid JSON either.
- `examples/sandbox.ipynb`, `examples/sandbox_analysis.ipynb` — scratch notebooks.

## [0.3.0] - 2026-11-23

Everything below the 0.2.0 entry: this release replaces the STL wrapper with a
unified `SpecWrapper`, adds reward machines and action constraints as
first-class features, and completes the CLI. It is **not backward compatible**
with 0.2.0 — see *Removed* and *Changed*.

### Added

- **`SpecWrapper`** (`rlrom.wrappers.spec_wrapper`): one wrapper for STL
  monitoring and reward machines, built by `wrap_env_specs`.
- **A single `monitor_formulas` section.** Each formula is evaluated once per
  step and yields a label for reward machines; `obs_weight` also appends it to
  the observation, `reward_weight` adds its robustness to the reward,
  `terminal: true` ends the episode when it becomes true, and `actions`
  constrains the action.
- **Reward machines** (`rlrom.wrappers.reward_machine`): a pure FSM driven by
  STL labels, wired through `cfg_specs.reward_machines`, with weights, optional
  `in_observation`, state rewards, final states and per-state action
  constraints.
- **Shielding / action constraints**: `forced`, `blocked`, `fallback` and
  `priority` from reward-machine states and from monitor formulas, with
  deterministic conflict resolution, plus `disable_actions` to compare shielded
  and unshielded runs.
- **Continuous-action shield hook** (`cfg_specs.action_shield`) for `Box` action
  spaces: a Python callback gated by an activation formula, with per-step
  `episode['shield_active']` recording and `info['shield']` reporting.
- **`cfg_specs.episode_info_keys`**: opt-in aggregation of environment `info`
  keys into `mean_<key>` episode metrics.
- **CLI**: `rlr test|train|show|plot|select-model`, with `--cfg-train`,
  `--cfg-test`, `--cfg-specs` overrides, `--set-params k=v`, `--verbose`,
  and `show --expand`/`--subcfg`.
- **`rlr plot`** and the `rlrom_plot` entry point: training curves from
  checkpoint result files, several trainings, metrics and envelopes, saved to
  png/pdf/svg.
- **`rlr select-model`** and the `rlrom_select_model` entry point: pick a
  checkpoint by metric (or by step) and make it active for `rlr test`.
- **`cfg_train.repeat_training`**: run the same training N times from scratch.
- **Test-time plotting**: `cfg_test.plot` figures built with `stlrom.Signal`,
  including live-updating windows (`live: true`).
- **Algorithm coverage**: `sb3-contrib` algorithms, SBX (JAX) algorithms,
  multi-objective algorithms through `mo-gymnasium`/`morl-baselines`, and a
  tabular Q-learning implementation for discrete environments.
- **Examples**: MuJoCo Hopper (fetched policy, specifications, alternative
  tasks), MetaDrive (curved highway with a shield), MiniGrid
  `blocked_unlock_pickup`, Acrobot, MountainCar, and a rewritten highway-env
  case study; notebooks for CartPole, highway-env, Acrobot, MiniGrid and
  simglucose.
- **Test suite**: 188 tests over config handling, the wrapper, reward machines,
  shielding, episode figures, model selection, environment construction and
  training repeats.

### Changed

- `requires-python` from `>=3.10` to `>=3.12`.
- `stlrom` dependency from `>=0.2.3,<0.3.0` to `>=0.4.0`.
- Environment construction separates `env_id` (the id `gym.make` builds) from
  `env_name` (the name the policy was published under), adds `env_kwargs`, and
  finds custom `make_env_*` factories through `import_module`.
- `flatten_obs` is configurable on `cfg_specs`; dict observations are kept when
  it is off.
- Training output is organised as `models/<model_name>_<date>__training<N>/`,
  with the active model selected through a symlink and its config.
- `cfg_train.eval`, when present, is used for the periodic in-training
  evaluation instead of `cfg_test`.
- Config loading (`load_cfg`, `find_subcfg`, `set_rec_cfg_field`) moved to the
  light `rlrom.cfg_utils`, so `rlr show` and `rlr plot` run without the training
  stack installed.
- Episode plots are built from the recorded monitor data instead of re-running
  the environment.

### Removed

- `rlrom.wrappers.stl_wrapper.StlWrapper` — replaced by `SpecWrapper`.
- `rlrom.envs` and its `supported_envs`, `supported_models`, `cfg_envs` module
  level API — environment metadata now comes from the config and
  `cfg_utils`/`utils`.
- The `bokeh` dependency; plotting uses matplotlib and `stlrom.Signal`.

### Fixed

- Singleton NumPy arrays are parsed as signals instead of failing on
  dimensionality.
- `reset` is handled correctly inside `step`, and the next observation reaches
  the wrapper.
- A missing `model_name` in the config raises instead of failing later.
- Declaring the same formula in two deprecated sections with a non-zero weight
  raises `ValueError` instead of double counting.
- Failures when saving a model or dumping the config are caught and reported.

## [0.2.0] - 2025-10-25

STL wrapper release on PyPI: monitoring of STL formulas around a Gymnasium
environment, robustness-based reward shaping and observation augmentation,
testing through `rlr test` and training through `rlr train`. Earlier versions
on PyPI: 0.1.0, 0.1.1, 0.1.2.

[Unreleased]: https://gricad-gitlab.univ-grenoble-alpes.fr/donzeal/rlrom/-/compare/v0.3.1...main
[0.3.1]: https://gricad-gitlab.univ-grenoble-alpes.fr/donzeal/rlrom/-/compare/v0.3.0...v0.3.1
[0.3.0]: https://gricad-gitlab.univ-grenoble-alpes.fr/donzeal/rlrom/-/compare/v0.2.0...v0.3.0
[0.2.0]: https://gricad-gitlab.univ-grenoble-alpes.fr/donzeal/rlrom/-/tags/v0.2.0
