# Reward shaping and observations

`cfg_specs.monitor_formulas` is the section that turns monitors into learning
signals. Every entry is evaluated once per step and always produces a label;
extra fields make it do more.

```yaml
cfg_specs:
  monitor_formulas:
    cart_on_left:
      online: true
      past_horizon: 0
      reward_weight: 10      # robustness enters the reward
    danger:
      obs_weight: 1.0        # robustness enters the observation
      actions: {blocked: [1], fallback: 0}   # and constrains the action
```

## Per-formula fields

| Field | Effect |
|---|---|
| `obs_weight: w` | append `w·ρ` to the observation |
| `reward_weight: w` | add `w·ρ` to the reward (alias `weight`) |
| `reward_id: i` | which objective component this formula feeds — see [Multiple objectives](#multiple-objectives) |
| `terminal: true` | end the episode while the formula holds |
| `actions` | constrain the action — see [Shielding](shielding.md) |
| evaluation options | `online`, `t0`, `past_horizon`, `semantics`, `formula`, `formula_params`, … (see [STL specifications](specifications.md)) |

The agent's reward is:

```text
new_reward = env_reward · env_reward_weight  +  Σ_f  w_f · ρ_f(t)  +  Σ_m  RM_m
```

with `env_reward_weight` defaulting to `1.0`, so a formula can *replace* the
environment's reward (`env_reward_weight: 0`) or merely steer it.

!!! tip "Weighting is load-bearing"

    An unsatisfied `ev` formula is a per-step penalty, while a safety formula's
    robustness is capped by how far inside the safe set the state is. A weighted
    mixture of liveness and safety can therefore make suicide — ending the
    episode early — optimal. The MuJoCo
    [jump task](../examples/mujoco.md) is the worked example: `20·ρ(alive) +
    10·ρ(jump)`, not the two terms with equal weight.

## Multiple objectives

`cfg_specs.multi_objective: true` makes the wrapper return a vector reward
(mo-gymnasium interface) instead of a scalar. The vector has **one component per
`reward_id`**, ordered by ascending id. Every contributor carries an id:

```yaml
cfg_specs:
  multi_objective: true
  env_reward_weight: 1.0
  env_reward_id: 0
  monitor_formulas:
    cart_on_left: {online: true, past_horizon: 0, reward_weight: 1, reward_id: 1}
    pole_up:      {online: true, past_horizon: 0, reward_weight: 2, reward_id: 1}
  reward_machines:
    - name: fetch_key
      weight: 1.0
      reward_id: 2
      reward_machine: {…}
```

```text
comp(id) = Σ_{contributors with this id}  weight · value
```

so the config above returns `[env_reward, ρ(cart_on_left) + 2·ρ(pole_up),
value(fetch_key)]`. Rules:

- A weight is always applied; it is only *optional* (default `1`). There is no
  normalisation inside a group — the component is the raw weighted sum.
- `env_reward_weight: 0` drops the env-reward component entirely (no all-zero
  column); that is how a config replaces the task reward with spec objectives.
- A contributor **without** `reward_id` gets its own id in multi-objective mode:
  `max(explicit id) + 1`, `+2`, … in declaration order (env reward, then
  `monitor_formulas` in file order, then `reward_machines`). Set ids explicitly
  whenever the vector's meaning must stay stable across config edits.
- `reward_space`/`reward_dim` are built from the same groups as the vector, so
their length always agrees with what `step()` returns.
- The component ids are reported as `reward_ids` in the episode record and in a
  [result file](configuration.md#cfg_test), e.g. `reward_ids: [0, 1]`.
- In scalar mode (`multi_objective` false) grouping is a no-op: the reward is the
  plain sum over all contributors, and a `reward_id` there is ignored with a
  warning.

The deprecated `reward_formulas` section cannot be combined with
`multi_objective`: it raises `ValueError`, because those entries have no
`reward_id`.

!!! warning "The tester's headline metric pools the objectives"

    `rlr test` still prints a single `mean_ep_rew` (the mean over components and
    episodes). Read the per-objective values from `res['ep_rew']` or the result
    file, where `len(reward_ids)` tells you the width of each episode's slice.

## Observations

With `obs_weight`, each configured formula appends one number to the
observation, in config order. The whole wrapper can also add reward-machine
states to the observation (`in_observation: true` on a machine).

!!! warning "Flattening hides names"

    `cfg_specs.flatten_obs` defaults to `true`, which flattens dict observations
    into a single vector — convenient for standard algorithms, but it removes the
    named fields (`rm_states`, …). Set `flatten_obs: false` when you need to read
    them, and remember that a policy trained with one layout cannot be used with
    the other.

## Old sections

`obs_formulas` and `reward_formulas` are deprecated but still accepted. Declaring
the same formula in two sections with a non-zero weight raises `ValueError`
instead of counting it twice — move it to `monitor_formulas` and use
`obs_weight` / `reward_weight`. `label_formulas` is an accepted alias of
`monitor_formulas`; declaring both is an error.

## Terminal conditions

`terminal: true` ends the episode as soon as the formula becomes true. This is the
mechanism for turning a violation into an episode end, and it is usually paired
with a negative reward or with `env_reward_weight: 0` so that the episode's return
reflects the specification rather than the environment's own reward.
