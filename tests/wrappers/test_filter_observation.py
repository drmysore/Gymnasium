"""Test suite for FilterObservation wrapper."""

import pytest

from gymnasium.spaces import Box, Dict, Tuple
from gymnasium.wrappers import FilterObservation
from tests.testing_env import GenericTestEnv
from tests.wrappers.utils import (
    check_obs,
    record_random_obs_reset,
    record_random_obs_step,
)


def test_filter_observation_wrapper():
    """Tests ``FilterObservation`` that the right keys are filtered."""
    dict_env = GenericTestEnv(
        observation_space=Dict(arm_1=Box(0, 1), arm_2=Box(2, 3), arm_3=Box(-1, 1)),
        reset_func=record_random_obs_reset,
        step_func=record_random_obs_step,
    )

    wrapped_env = FilterObservation(dict_env, ("arm_1", "arm_3"))
    obs, info = wrapped_env.reset()
    assert list(obs.keys()) == ["arm_1", "arm_3"]
    assert list(info["obs"].keys()) == ["arm_1", "arm_2", "arm_3"]
    check_obs(dict_env, wrapped_env, obs, info["obs"])

    obs, _, _, _, info = wrapped_env.step(None)
    assert list(obs.keys()) == ["arm_1", "arm_3"]
    assert list(info["obs"].keys()) == ["arm_1", "arm_2", "arm_3"]
    check_obs(dict_env, wrapped_env, obs, info["obs"])

    # Test tuple environments
    tuple_env = GenericTestEnv(
        observation_space=Tuple((Box(0, 1), Box(2, 3), Box(-1, 1))),
        reset_func=record_random_obs_reset,
        step_func=record_random_obs_step,
    )
    wrapped_env = FilterObservation(tuple_env, (2,))

    obs, info = wrapped_env.reset()
    assert len(obs) == 1 and len(info["obs"]) == 3
    check_obs(tuple_env, wrapped_env, obs, info["obs"])

    obs, _, _, _, info = wrapped_env.step(None)
    assert len(obs) == 1 and len(info["obs"]) == 3
    check_obs(tuple_env, wrapped_env, obs, info["obs"])


@pytest.mark.parametrize(
    "filter_keys, error_type, error_match",
    (
        (
            "key",
            ValueError,
            "All the `filter_keys` must be included in the observation space.",
        ),
        (
            False,
            TypeError,
            "Expects `filter_keys` to be a Sequence, actual type: <class 'bool'>",
        ),
        (
            1,
            TypeError,
            "Expects `filter_keys` to be a Sequence, actual type: <class 'int'>",
        ),
        (
            (),
            ValueError,
            "The observation space is empty due to filtering all of the keys",
        ),
    ),
)
def test_incorrect_arguments(filter_keys, error_type, error_match):
    env = GenericTestEnv(
        observation_space=Dict(key_1=Box(0, 1), key_2=Box(2, 3)),
    )

    with pytest.raises(error_type, match=error_match):
        FilterObservation(env, filter_keys=filter_keys)


def test_filter_observation_tuple_negative_index():
    """Tests that valid negative Tuple indices are accepted and filter the right element."""
    tuple_env = GenericTestEnv(
        observation_space=Tuple((Box(0, 1), Box(2, 3), Box(-1, 1))),
        reset_func=record_random_obs_reset,
        step_func=record_random_obs_step,
    )
    wrapped_env = FilterObservation(tuple_env, (-1, 0))

    obs, info = wrapped_env.reset()
    assert len(obs) == 2 and len(info["obs"]) == 3
    assert obs[0] == info["obs"][-1]
    assert obs[1] == info["obs"][0]
    assert wrapped_env.observation_space == Tuple(
        (tuple_env.observation_space[-1], tuple_env.observation_space[0])
    )

    obs, _, _, _, info = wrapped_env.step(None)
    assert obs[0] == info["obs"][-1]
    assert obs[1] == info["obs"][0]


@pytest.mark.parametrize(
    "obs_space, filter_keys, error_match",
    (
        (
            Tuple(()),
            (0,),
            "missing indexes: \\[0\\]",
        ),
        (
            Tuple(()),
            (-1,),
            "missing indexes: \\[-1\\]",
        ),
        (
            Tuple((Box(0, 1), Box(2, 3), Box(-1, 1))),
            (-4,),
            "missing indexes: \\[-4\\]",
        ),
        (
            Tuple((Box(0, 1), Box(2, 3), Box(-1, 1))),
            (3,),
            "missing indexes: \\[3\\]",
        ),
        (
            Tuple((Box(0, 1), Box(2, 3), Box(-1, 1))),
            (1, 1),
            "Duplicate keys exist",
        ),
        (
            Tuple((Box(0, 1), Box(2, 3), Box(-1, 1))),
            (-1, 2),
            "Duplicate keys exist",
        ),
        (
            Tuple((Box(0, 1), Box(2, 3), Box(-1, 1))),
            (-3, 0),
            "Duplicate keys exist",
        ),
        (
            Tuple((Box(0, 1), Box(2, 3), Box(-1, 1))),
            (),
            "The observation space is empty due to filtering all keys.",
        ),
    ),
)
def test_filter_observation_tuple_invalid_keys(obs_space, filter_keys, error_match):
    """Tests that out-of-range (including empty Tuple and negative) and duplicate Tuple filter keys raise ValueError."""
    env = GenericTestEnv(observation_space=obs_space)

    with pytest.raises(ValueError, match=error_match):
        FilterObservation(env, filter_keys=filter_keys)
