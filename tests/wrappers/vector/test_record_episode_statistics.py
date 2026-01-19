"""Tests for the RecordEpisodeStatistics wrapper."""

import chex
import jax
import jax.numpy as jnp
from absl.testing import absltest

from vamos.environments.classic_control.cartpole import CartPoleEnv
from vamos.vector.vmap_vector_env import VMapVectorEnv
from vamos.vector import AutoresetMode
from vamos.wrappers.vector.record_episode_statistics import RecordEpisodeStatistics


class TestRecordEpisodeStatistics(chex.TestCase):
    """Tests for RecordEpisodeStatistics wrapper functionality."""

    def test_initialization(self, num_envs=4, buffer_size=50):
        """Test wrapper initializes with correct attributes and reset initializes all statistics to zero."""
        env, params = CartPoleEnv.new()
        vec_env = VMapVectorEnv(env, num_envs=num_envs)
        wrapped = RecordEpisodeStatistics(vec_env, buffer_size=buffer_size)

        assert wrapped.buffer_size == buffer_size
        assert wrapped.num_envs == num_envs
        assert wrapped.action_space is vec_env.action_space
        assert wrapped.observation_space is vec_env.observation_space

        rng = jax.random.PRNGKey(0)
        timestep, state = wrapped.reset(params, rng)

        # Check state initialization
        chex.assert_shape(state.episode_returns, (buffer_size,))
        chex.assert_shape(state.episode_lengths, (buffer_size,))
        chex.assert_shape(state.current_returns, (num_envs,))
        chex.assert_shape(state.current_lengths, (num_envs,))
        assert state.buffer_index == 0
        assert state.episode_count == 0

        # Check info dict
        assert set(timestep.info.keys()) == {"current_returns", "current_lengths"}
        chex.assert_shape(timestep.info["current_returns"], (num_envs,))
        chex.assert_shape(timestep.info["current_lengths"], (num_envs,))

        action = vec_env.action_space.sample(rng)
        timesteps, state = wrapped.step(state, action, params, rng)

        # Check info dict
        assert set(timestep.info.keys()) == {"current_returns", "current_lengths"}
        chex.assert_shape(timestep.info["current_returns"], (num_envs,))
        chex.assert_shape(timestep.info["current_lengths"], (num_envs,))

    @chex.variants(with_jit=True, without_jit=True)
    def test_step_accumulates_rewards(self):
        """Test that step accumulates rewards for ongoing episodes."""
        env, params = CartPoleEnv.new()
        vec_env = VMapVectorEnv(env, num_envs=4)
        wrapped = RecordEpisodeStatistics(vec_env, buffer_size=10)

        rng = jax.random.PRNGKey(0)
        rng, reset_rng = jax.random.split(rng)

        reset_fn = self.variant(wrapped.reset)
        step_fn = self.variant(wrapped.step)

        timestep, state = reset_fn(params, reset_rng)

        # Take a few steps
        for i in range(3):
            rng, step_rng, action_rng = jax.random.split(rng, 3)
            actions = vec_env.action_space.sample(action_rng)
            timestep, state = step_fn(state, actions, params, step_rng)

            # If episode hasn't ended, current_returns should be accumulating
            for j in range(4):
                if not timestep.episode_over[j]:
                    assert state.current_returns[j] > 0
                    assert state.current_lengths[j] == i + 1

    @chex.variants(with_jit=True, without_jit=True)
    def test_episode_completion_records_stats(self):
        """Test that completed episodes get their stats recorded."""
        env, params = CartPoleEnv.new()
        num_envs = 8
        buffer_size = 20
        vec_env = VMapVectorEnv(
            env,
            num_envs=num_envs,
            autoreset_mode=AutoresetMode.SAME_STEP,
        )
        wrapped = RecordEpisodeStatistics(vec_env, buffer_size=buffer_size)

        rng = jax.random.PRNGKey(42)
        rng, reset_rng = jax.random.split(rng)

        reset_fn = self.variant(wrapped.reset)
        step_fn = self.variant(wrapped.step)

        timestep, state = reset_fn(params, reset_rng)

        # Run until we complete some episodes
        completed = 0
        for _ in range(200):
            rng, step_rng, action_rng = jax.random.split(rng, 3)
            actions = vec_env.action_space.sample(action_rng)
            timestep, state = step_fn(state, actions, params, step_rng)

            if state.episode_count > 0:
                completed = int(state.episode_count)
                break

        assert completed > 0, "Should have completed at least one episode"
        assert state.buffer_index == completed
        assert state.episode_count == completed

        # Check that recorded stats are non-zero
        for i in range(completed):
            assert state.episode_returns[i] > 0, (
                f"Episode {i} should have positive return"
            )
            assert state.episode_lengths[i] > 0, (
                f"Episode {i} should have positive length"
            )

    @chex.variants(with_jit=True, without_jit=True)
    def test_rolling_buffer_wraps(self):
        """Test that the rolling buffer wraps around correctly."""
        env, params = CartPoleEnv.new()
        num_envs = 16
        buffer_size = 5
        vec_env = VMapVectorEnv(
            env,
            num_envs=num_envs,
            autoreset_mode=AutoresetMode.SAME_STEP,
        )
        wrapped = RecordEpisodeStatistics(vec_env, buffer_size=buffer_size)

        rng = jax.random.PRNGKey(123)
        rng, reset_rng = jax.random.split(rng)

        reset_fn = self.variant(wrapped.reset)
        step_fn = self.variant(wrapped.step)

        timestep, state = reset_fn(params, reset_rng)

        # Run until we've completed more than buffer_size episodes
        for _ in range(500):
            rng, step_rng, action_rng = jax.random.split(rng, 3)
            actions = vec_env.action_space.sample(action_rng)
            timestep, state = step_fn(state, actions, params, step_rng)

            if state.episode_count > buffer_size + 2:
                break

        # Buffer index should have wrapped
        assert state.episode_count > buffer_size
        expected_idx = state.episode_count % buffer_size
        assert state.buffer_index % buffer_size == expected_idx

        # All buffer entries should have valid stats
        for i in range(buffer_size):
            assert state.episode_returns[i] > 0
            assert state.episode_lengths[i] > 0

    @chex.variants(with_jit=True, without_jit=True)
    def test_current_returns_reset_on_episode_end(self):
        """Test that current returns reset to 0 when episode ends."""
        env, params = CartPoleEnv.new()
        num_envs = 8
        vec_env = VMapVectorEnv(
            env,
            num_envs=num_envs,
            autoreset_mode=AutoresetMode.SAME_STEP,
        )
        wrapped = RecordEpisodeStatistics(vec_env, buffer_size=20)

        rng = jax.random.PRNGKey(0)
        rng, reset_rng = jax.random.split(rng)

        reset_fn = self.variant(wrapped.reset)
        step_fn = self.variant(wrapped.step)

        timestep, state = reset_fn(params, reset_rng)

        # Run until we hit an episode end
        for _ in range(200):
            rng, step_rng, action_rng = jax.random.split(rng, 3)
            actions = vec_env.action_space.sample(action_rng)
            timestep, state = step_fn(state, actions, params, step_rng)

            if jnp.any(timestep.episode_over):
                # Environments that just ended should have 0 current returns/lengths
                for i in range(num_envs):
                    if timestep.episode_over[i]:
                        assert state.current_returns[i] == 0
                        assert state.current_lengths[i] == 0
                break


if __name__ == "__main__":
    absltest.main()
