"""Tests for environment implementations using check_env."""

import chex
from absl.testing import absltest, parameterized

from vamos.environments.classic_control.cartpole import CartPoleEnv
from vamos.utils.verify import check_env
from vamos.wrappers.time_limit import TimeLimit

# List of environments to test
TESTING_ENVIRONMENTS = [
    ("cartpole", CartPoleEnv.new),
    (
        "time_limit_cartpole",
        lambda: TimeLimit.wrap(*CartPoleEnv.new(), max_episode_steps=10),
    ),
]


class TestEnvImplementations(chex.TestCase):
    """Test that all environment implementations pass check_env verification."""

    @parameterized.named_parameters(*TESTING_ENVIRONMENTS)
    def test_check_env(self, env_cls):
        """Test that the environment passes all check_env verifications."""
        env, params = env_cls()
        check_env(env, num_steps=10, params=params)


if __name__ == "__main__":
    absltest.main()
