# Troubleshooting

## The agent behaves randomly after loading a checkpoint

`model_use_specs` disagrees with how the policy was trained. A policy trained on
wrapped observations expects the formula robustnesses (and possibly reward-machine
states) appended to the observation; loaded against the raw environment it sees a
different vector. Set it to `true` for policies trained with `cfg_specs`, `false`
for raw ones.

The same symptom follows from a checkpoint trained on a different observation
layout — see the next item.

## Observation fields are missing

`cfg_specs.flatten_obs` defaults to `true`: `dict` observations are flattened into
one vector, which drops the named fields such as `rm_states`. Set
`flatten_obs: false` if you need them, and keep in mind that the two layouts are
not interchangeable for a trained policy.

## `init_seeds` has no effect

The tester reads `init_seed` (singular). `init_seeds` in an example config is
ignored, so every run starts at seed 0. Use `init_seed`.

## Results are written somewhere unexpected

Loading a config changes the process's working directory to the config file's
folder. Model folders, `.stl` paths and outputs are therefore relative to the
config, not to where you typed the command.

## `--set-params` values are strings

`--set-params num_ep=20` passes `"20"`. It works where the code casts to `int`,
but a comparison against a number can silently misbehave. Only
`render_mode=None` is converted back to `None`.

## A config mentions a model that does not exist

Model binaries are **not tracked in git**. Several examples point at
`models/<name>.zip` that you must train or fetch first; some are symlinks into
untracked `__training*` folders that may not exist on your machine. Check with
`ls -l examples/<env>/models/`, then either train the config or run
`rlr select-model`.

## A reward machine never moves

Its transitions test **labels**, and a label exists only for a formula declared
in `cfg_specs.monitor_formulas`. A machine that references `has_key` while
`monitor_formulas` does not declare it stays in its initial state forever, and
nothing warns: the label is simply never true. Check with
`cfg_specs.debug_rm: true`, which prints the labels received at every step.

The same applies to the older `cfg_specs.cfg_rm` key: it is not read any more.
Machines go under `cfg_specs.reward_machines`.

## Reward-metric aggregates are empty

`res_all_ep['reward_formulas']` is only filled when the config also declares
`eval_formulas`. If you shape the reward with formulas and want their aggregate
metrics, declare them under `eval_formulas` as well.

## A multi-objective component never moves

The vector has one component per `reward_id`. A component that stays constant is
usually not a grouping mistake but a **clamped** formula: `lower_bound: 0`
clamps the robustness at zero, so the component reads `0` for as long as the
formula's robustness is negative. Drop `lower_bound`/`upper_bound` if the
objective must carry a gradient.

## `semantics: bool` does not make rewards ±1

The monitor runs in its default robustness semantics: rewards are continuous
robustness values, not satisfaction flags. `bool` narrows the reported value but
does not turn the reward into ±1.

## Training is slower than expected

The default torch thread count (one per core) can make small-MLP updates much
slower on many-core machines. `cfg_train.torch_num_threads: 4` is usually a
better starting point than leaving it unset.

## MetaDrive: only one engine per process

Training with in-process evaluation must use `n_envs > 1` so the environments
live in subprocesses; otherwise the tester cannot create its own engine. With
`n_envs: 1` and `cfg_train.eval` set, the run fails at the first evaluation.

## Plots look flat or shifted

A formula evaluated at a fixed `t0` reports that instant's value for the whole
episode; a per-step formula records its value when the step happened. If a curve
does not look like the `rho(...)` curve of the same formula, compare the
anchoring options in [STL specifications](specifications.md) before suspecting
the monitor.

## Where to look next

- `rlr show cfg.yml --expand` — what the run actually received, after all
  includes and overrides.
- `cfg_specs.debug_signals`, `debug_formulas`, `debug_rm`, `debug_actions` — per
  step tracing of signals, formulas, machines and overridden actions.
- `episode['stl_data']` and `episode['res_f']` — the raw samples and per-step
  formula values of a test episode, from a Python session.
