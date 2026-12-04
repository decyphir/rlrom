"""Tests for the multi-objective reward structure (cfg_specs.multi_objective).

The reward vector has one component per ``reward_id``, ids ascending. The env
reward (``env_reward_id``/``env_reward_weight``), monitor formulas
(``reward_weight``/``reward_id``) and reward machines (``weight``/
``reward_id``) are all contributors; contributors sharing an id are summed with
their weights. A contributor without a reward_id gets its own id. Scalar mode is
unchanged (one reward = the sum over all contributors).

Fast: short CartPole episodes, random policy, no training.
"""
import gymnasium as gym
import numpy as np
import pytest

from rlrom.wrappers.spec_wrapper import SpecWrapper

# Note: avoid bare negative literals (stlrom grammar limitation).
SPECS = (
    "signal x, theta, env_reward\n"
    "cart_left := x[t] < 0.5 and x[t] > 0.1\n"
    "pole_up := abs(theta[t]) < 0.5\n"
)

FORMULAS = {
    "cart_left": {"online": True, "past_horizon": 0},
    "pole_up": {"online": True, "past_horizon": 0},
}


def make_env(spec_cfg):
    """CartPole in a SpecWrapper; ``spec_cfg`` extends the shared cfg_specs."""
    cfg_specs = {
        "specs": SPECS,
        "obs_names": {"x": "obs[0]", "theta": "obs[2]"},
        "monitor_formulas": {},
    }
    cfg_specs.update(spec_cfg)
    env = gym.make("CartPole-v1")
    return SpecWrapper(env, {"env_name": "CartPole-v1", "cfg_specs": cfg_specs})


def run(env, steps=8, seed=0):
    """Run a random-policy episode; returns (vectors, episode record)."""
    env.reset(seed=seed)
    vectors = []
    for _ in range(steps):
        _obs, reward, terminated, truncated, _info = env.step(
            env.action_space.sample())
        vectors.append(np.asarray(reward, dtype=float))
        if terminated or truncated:
            break
    episode = env.episode
    n = len(vectors)
    return np.asarray(vectors), {
        "env_rewards": np.asarray(episode["env_rewards"][:n], dtype=float),
        "rm_rewards": np.asarray(episode["rm_rewards"][:n], dtype=float),
        "res_f": {k: np.asarray(v[:n], dtype=float)
                  for k, v in episode["res_f"].items()},
        "reward_ids": episode["reward_ids"],
    }


def formula_values(ep, name):
    return ep["res_f"][f"monitor_formulas/{name}"]


# --- vector shape and reward_space ----------------------------------------
def test_vector_matches_reward_space():
    env = make_env({"multi_objective": True, "env_reward_id": 0,
                    "monitor_formulas": {
                        "cart_left": {**FORMULAS["cart_left"],
                                      "reward_weight": 1, "reward_id": 1}}})
    assert env.reward_dim == 2
    assert env.reward_space.shape == (2,)
    assert env.reward_ids == [0, 1]
    vectors, ep = run(env)
    assert vectors.shape == (len(vectors), 2)
    assert ep["reward_ids"] == [0, 1]
    env.close()


def test_env_reward_is_its_own_component():
    env = make_env({"multi_objective": True, "env_reward_id": 0,
                    "monitor_formulas": {
                        "cart_left": {**FORMULAS["cart_left"],
                                      "reward_weight": 1, "reward_id": 1}}})
    vectors, ep = run(env)
    assert np.allclose(vectors[:, 0], ep["env_rewards"])
    assert np.allclose(vectors[:, 1], formula_values(ep, "cart_left"))
    env.close()


# --- grouping -------------------------------------------------------------
def test_grouped_formulas_are_weighted_sum():
    env = make_env({"multi_objective": True, "env_reward_weight": 0,
                    "monitor_formulas": {
                        "cart_left": {**FORMULAS["cart_left"],
                                      "reward_weight": 2, "reward_id": 1},
                        "pole_up": {**FORMULAS["pole_up"],
                                    "reward_weight": 3, "reward_id": 1}}})
    assert env.reward_ids == [1]
    assert env.reward_dim == 1
    vectors, ep = run(env)
    expected = (2 * formula_values(ep, "cart_left")
                + 3 * formula_values(ep, "pole_up"))
    assert np.allclose(vectors[:, 0], expected)
    env.close()


def test_env_reward_joins_a_group():
    env = make_env({"multi_objective": True, "env_reward_weight": 1.0,
                    "env_reward_id": 1,
                    "monitor_formulas": {
                        "cart_left": {**FORMULAS["cart_left"],
                                      "reward_weight": 1, "reward_id": 1}}})
    assert env.reward_ids == [1]
    vectors, ep = run(env)
    assert np.allclose(vectors[:, 0],
                       ep["env_rewards"] + formula_values(ep, "cart_left"))
    env.close()


def test_env_reward_weight_zero_drops_the_component():
    env = make_env({"multi_objective": True, "env_reward_weight": 0,
                    "monitor_formulas": {
                        "cart_left": {**FORMULAS["cart_left"],
                                      "reward_weight": 1, "reward_id": 1}}})
    assert env.reward_ids == [1]
    assert env.reward_dim == 1
    vectors, _ep = run(env)
    assert vectors.shape[1] == 1
    env.close()


def test_components_are_ordered_by_ascending_id():
    env = make_env({"multi_objective": True, "env_reward_id": 9,
                    "monitor_formulas": {
                        "cart_left": {**FORMULAS["cart_left"],
                                      "reward_weight": 1, "reward_id": 5},
                        "pole_up": {**FORMULAS["pole_up"],
                                    "reward_weight": 1, "reward_id": 2}}})
    assert env.reward_ids == [2, 5, 9]
    vectors, ep = run(env)
    assert np.allclose(vectors[:, 0], formula_values(ep, "pole_up"))
    assert np.allclose(vectors[:, 1], formula_values(ep, "cart_left"))
    assert np.allclose(vectors[:, 2], ep["env_rewards"])
    env.close()


def test_missing_ids_get_their_own():
    """multi_objective with no reward_id: each contributor is its own id."""
    env = make_env({"multi_objective": True,
                    "monitor_formulas": {
                        "cart_left": {**FORMULAS["cart_left"],
                                      "reward_weight": 1},
                        "pole_up": {**FORMULAS["pole_up"],
                                    "reward_weight": 1}}})
    # declaration order: env reward first, then the formulas in file order
    assert env.reward_ids == [1, 2, 3]
    assert env.reward_dim == 3
    vectors, ep = run(env)
    assert np.allclose(vectors[:, 0], ep["env_rewards"])
    assert np.allclose(vectors[:, 1], formula_values(ep, "cart_left"))
    assert np.allclose(vectors[:, 2], formula_values(ep, "pole_up"))
    env.close()


# --- reward machines ------------------------------------------------------
RM = {
    "name": "left_then_right",
    "weight": 2.0,
    "reward_id": 2,
    "reward_machine": {
        "states": [
            {"id": "go_left", "initial": True, "reward": 0},
            {"id": "on_right", "final": True, "reward": 1},
        ],
        "transitions": [
            {"from": "go_left", "to": "on_right",
             "condition": "pole_up", "reward": 0.5, "priority": 1},
        ],
    },
}


def test_reward_machine_is_its_own_component():
    env = make_env({"multi_objective": True, "env_reward_weight": 0,
                    "monitor_formulas": dict(FORMULAS),
                    "reward_machines": [RM]})
    assert env.reward_ids == [2]
    vectors, ep = run(env)
    assert np.allclose(vectors[:, 0], 2.0 * ep["rm_rewards"])
    env.close()


def test_reward_machine_shares_a_group_with_a_formula():
    env = make_env({"multi_objective": True, "env_reward_weight": 0,
                    "monitor_formulas": {
                        "cart_left": {**FORMULAS["cart_left"],
                                      "reward_weight": 1, "reward_id": 2},
                        "pole_up": dict(FORMULAS["pole_up"])},
                    "reward_machines": [RM]})
    assert env.reward_ids == [2]
    vectors, ep = run(env)
    assert np.allclose(vectors[:, 0],
                       formula_values(ep, "cart_left") + 2.0 * ep["rm_rewards"])
    env.close()


# --- scalar mode and validation -------------------------------------------
def test_scalar_mode_is_unchanged_by_grouping():
    env = make_env({"env_reward_weight": 1.0,
                    "monitor_formulas": {
                        "cart_left": {**FORMULAS["cart_left"],
                                      "reward_weight": 2, "reward_id": 1},
                        "pole_up": {**FORMULAS["pole_up"],
                                    "reward_weight": 3, "reward_id": 1}}})
    vectors, ep = run(env)
    expected = (ep["env_rewards"] + 2 * formula_values(ep, "cart_left")
                + 3 * formula_values(ep, "pole_up"))
    assert np.allclose(vectors.reshape(-1), expected)
    env.close()


def test_scalar_mode_warns_about_unused_reward_id():
    with pytest.warns(UserWarning, match="multi_objective"):
        env = make_env({"monitor_formulas": {
            "cart_left": {**FORMULAS["cart_left"], "reward_weight": 1,
                          "reward_id": 1}}})
    env.close()


def test_reward_formulas_with_multi_objective_is_an_error():
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match="reward_formulas"):
            make_env({"multi_objective": True,
                      "reward_formulas": {"cart_left": {"online": True}}})


@pytest.mark.parametrize("bad_id", ["1", 1.0, True])
def test_reward_id_must_be_an_integer(bad_id):
    with pytest.raises(ValueError, match="must be an integer"):
        make_env({"multi_objective": True,
                  "monitor_formulas": {
                      "cart_left": {**FORMULAS["cart_left"],
                                    "reward_weight": 1, "reward_id": bad_id}}})


def test_multi_objective_needs_a_contributor():
    with pytest.raises(ValueError, match="contributes"):
        make_env({"multi_objective": True, "env_reward_weight": 0})
