"""Tests for the TimeLimit wrapper."""

import jax
import chex
from absl.testing import absltest

from vamos.environments.classic_control.cartpole import CartPoleEnv
from vamos.wrappers.time_limit import TimeLimit


class TestTimeLimit(chex.TestCase):
    """Tests for TimeLimit wrapper functionality."""

    def test_truncation_at_max_steps(self):
        """Test that truncation is set when max_episode_steps is reached."""
        max_steps = 5
        env, params = CartPoleEnv.new()
        wrapped_env, wrapped_params = TimeLimit.wrap(
            env, params, max_episode_steps=max_steps
        )

        rng = jax.random.PRNGKey(0)
        timestep, state = wrapped_env.reset(wrapped_params, rng)

        # Step until just before the limit
        for _ in range(max_steps - 1):
            rng, step_rng = jax.random.split(rng)
            action = wrapped_env.action_space.sample(step_rng)
            rng, step_rng = jax.random.split(rng)
            timestep, state = wrapped_env.step(state, action, wrapped_params, step_rng)
            # Should not be truncated yet (unless environment terminates)
            if not timestep.termination:
                self.assertFalse(timestep.truncation)

        # Take the final step that should trigger truncation
        rng, step_rng = jax.random.split(rng)
        action = wrapped_env.action_space.sample(step_rng)
        rng, step_rng = jax.random.split(rng)
        timestep, state = wrapped_env.step(state, action, wrapped_params, step_rng)

        # Should be truncated at max_steps
        self.assertTrue(timestep.truncation)

    def test_state_time_tracking(self):
        """Test that the step counter increments correctly."""
        max_steps = 10
        env, params = CartPoleEnv.new()
        wrapped_env, wrapped_params = TimeLimit.wrap(
            env, params, max_episode_steps=max_steps
        )

        rng = jax.random.PRNGKey(42)
        timestep, state = wrapped_env.reset(wrapped_params, rng)

        # Time should start at 0 after reset
        self.assertEqual(state.time, 0)

        # Step and check time increments
        for expected_time in range(1, 4):
            rng, step_rng = jax.random.split(rng)
            action = wrapped_env.action_space.sample(step_rng)
            rng, step_rng = jax.random.split(rng)
            timestep, state = wrapped_env.step(state, action, wrapped_params, step_rng)
            self.assertEqual(state.time, expected_time)

    def test_invalid_max_episode_steps_zero(self):
        """Test that max_episode_steps=0 raises an error."""
        env, params = CartPoleEnv.new()
        with self.assertRaises(AssertionError):
            TimeLimit.wrap(env, params, max_episode_steps=0)

    def test_invalid_max_episode_steps_negative(self):
        """Test that negative max_episode_steps raises an error."""
        env, params = CartPoleEnv.new()
        with self.assertRaises(AssertionError):
            TimeLimit.wrap(env, params, max_episode_steps=-5)


if __name__ == "__main__":
    absltest.main()
