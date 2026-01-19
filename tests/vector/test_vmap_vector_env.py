import chex
import jax
import jax.numpy as jnp
from absl.testing import absltest, parameterized

from vamos.vector import AutoresetMode, AutoresetStrategy
from vamos.vector.vmap_vector_env import VMapVectorEnv
from vamos.environments.classic_control.cartpole import CartPoleEnv
from tests.utils import CountingEnv, RandomCountingEnv


class TestVMapVectorEnv(chex.TestCase):
    """Tests for VMapVectorEnv initialization and validation."""

    def test_optimistic_resets_errors(self):
        """Test that OPTIMISTIC strategy requires optimistic_num_resets and optimistic_num_resets cannot exceed num_envs."""

        env, params = CartPoleEnv.new()
        with self.assertRaises(ValueError):
            VMapVectorEnv(
                env,
                num_envs=4,
                autoreset_strategy=AutoresetStrategy.OPTIMISTIC,
            )

        env, params = CartPoleEnv.new()
        with self.assertRaises(ValueError):
            VMapVectorEnv(
                env,
                num_envs=4,
                autoreset_strategy=AutoresetStrategy.OPTIMISTIC,
                optimistic_num_resets=10,
            )

    def test_reset_step_shape(self, num_envs=4):
        env, params = CartPoleEnv.new()
        vec_env = VMapVectorEnv(env, num_envs=num_envs)

        rng = jax.random.PRNGKey(123)
        timesteps, states = vec_env.reset(params, rng)

        # Check reset observation shape
        chex.assert_shape(timesteps.obs, (num_envs, 4))

        # Check reset state shapes (CartPoleState has x, x_dot, theta, theta_dot)
        chex.assert_shape(states.env_state.x, (num_envs,))
        chex.assert_shape(states.env_state.x_dot, (num_envs,))
        chex.assert_shape(states.env_state.theta, (num_envs,))
        chex.assert_shape(states.env_state.theta_dot, (num_envs,))

        # Take a step
        actions = vec_env.action_space.sample(rng)
        timesteps, new_states = vec_env.step(states, actions, params, rng)

        # Check step observation shape
        chex.assert_shape(timesteps.obs, (num_envs, 4))
        chex.assert_shape(timesteps.reward, (num_envs,))
        chex.assert_shape(timesteps.termination, (num_envs,))
        chex.assert_shape(timesteps.truncation, (num_envs,))

        # Check step state shapes
        chex.assert_shape(states.env_state.x, (num_envs,))
        chex.assert_shape(states.env_state.x_dot, (num_envs,))
        chex.assert_shape(states.env_state.theta, (num_envs,))
        chex.assert_shape(states.env_state.theta_dot, (num_envs,))

    def test_reset_is_deterministic_with_same_key(self, num_envs=4):
        """Test that reset with same key produces same results."""
        env, params = CartPoleEnv.new()
        vec_env = VMapVectorEnv(env, num_envs=num_envs)
        rng = jax.random.PRNGKey(123)

        timesteps1, states1 = vec_env.reset(params, rng)
        timesteps2, states2 = vec_env.reset(params, rng)

        chex.assert_trees_all_equal(timesteps1, timesteps2)
        chex.assert_trees_all_equal(states1, states2)


class TestAutoResetModes(chex.TestCase):
    """Tests for autoreset mode behavior."""

    def test_same_step_mode(self, num_envs=2):
        """Test SAME_STEP mode returns reset observation for terminated episodes."""

        # CountingEnv terminates after max_steps, has deterministic reset state (obs=0)
        env, params = CountingEnv.new(max_steps=5)
        vec_env = VMapVectorEnv(
            env,
            num_envs=num_envs,
            autoreset_mode=AutoresetMode.SAME_STEP,
            autoreset_strategy=AutoresetStrategy.COMPLETE,
        )

        rng = jax.random.PRNGKey(0)
        timesteps, states = vec_env.reset(params, rng)

        chex.assert_trees_all_equal(states.env_state.step_count, jnp.zeros(num_envs))
        chex.assert_trees_all_equal(timesteps.obs, jnp.zeros(num_envs))
        chex.assert_trees_all_equal(timesteps.reward, jnp.zeros(num_envs))
        chex.assert_trees_all_equal(
            timesteps.termination, jnp.zeros(num_envs, dtype=bool)
        )
        chex.assert_trees_all_equal(
            timesteps.truncation, jnp.zeros(num_envs, dtype=bool)
        )

        # Step up until the timestep before termination (max_steps=5, so need 4 steps)
        actions = vec_env.action_space.sample(rng)
        for step_idx in range(4):
            timesteps, states = vec_env.step(states, actions, params, rng)

            chex.assert_trees_all_equal(
                states.env_state.step_count, jnp.full(num_envs, step_idx + 1)
            )
            chex.assert_trees_all_equal(timesteps.obs, jnp.full(num_envs, step_idx + 1))
            chex.assert_trees_all_equal(timesteps.reward, jnp.ones(num_envs))
            chex.assert_trees_all_equal(
                timesteps.termination, jnp.zeros(num_envs, dtype=bool)
            )
            chex.assert_trees_all_equal(
                timesteps.truncation, jnp.zeros(num_envs, dtype=bool)
            )
            chex.assert_trees_all_equal(
                timesteps.info["final_obs"], jnp.full(num_envs, step_idx + 1)
            )

        # Step causing the episode over
        timesteps, states = vec_env.step(states, actions, params, rng)

        # Check the timestep data
        #   obs and state should be the reset data
        chex.assert_trees_all_equal(timesteps.obs, jnp.zeros(num_envs))
        chex.assert_trees_all_equal(states.env_state.step_count, jnp.zeros(num_envs))

        #   termination / truncation as the old timestep with the info having the old obs
        chex.assert_trees_all_equal(timesteps.reward, jnp.ones(num_envs))
        chex.assert_trees_all_equal(
            timesteps.termination, jnp.ones(num_envs, dtype=bool)
        )
        chex.assert_trees_all_equal(
            timesteps.truncation, jnp.zeros(num_envs, dtype=bool)
        )
        chex.assert_trees_all_equal(timesteps.info["final_obs"], jnp.full(num_envs, 5))

    def test_next_step_mode(self, num_envs=16):
        """Test NEXT_STEP mode returns terminal observation."""

        # CountingEnv terminates after max_steps, has deterministic reset state (obs=0)
        env, params = CountingEnv.new(max_steps=5)
        vec_env = VMapVectorEnv(
            env,
            num_envs=num_envs,
            autoreset_mode=AutoresetMode.NEXT_STEP,
            autoreset_strategy=AutoresetStrategy.COMPLETE,
        )

        rng = jax.random.PRNGKey(0)
        timesteps, states = vec_env.reset(params, rng)

        chex.assert_trees_all_equal(states.env_state.step_count, jnp.zeros(num_envs))
        chex.assert_trees_all_equal(timesteps.obs, jnp.zeros(num_envs))
        chex.assert_trees_all_equal(timesteps.reward, jnp.zeros(num_envs))
        chex.assert_trees_all_equal(
            timesteps.termination, jnp.zeros(num_envs, dtype=bool)
        )
        chex.assert_trees_all_equal(
            timesteps.truncation, jnp.zeros(num_envs, dtype=bool)
        )

        # Step up until the timestep before termination (max_steps=5, so need 4 steps)
        actions = vec_env.action_space.sample(rng)
        for step_idx in range(4):
            timesteps, states = vec_env.step(states, actions, params, rng)

            chex.assert_trees_all_equal(
                states.env_state.step_count, jnp.full(num_envs, step_idx + 1)
            )
            chex.assert_trees_all_equal(timesteps.obs, jnp.full(num_envs, step_idx + 1))
            chex.assert_trees_all_equal(timesteps.reward, jnp.ones(num_envs))
            chex.assert_trees_all_equal(
                timesteps.termination, jnp.zeros(num_envs, dtype=bool)
            )
            chex.assert_trees_all_equal(
                timesteps.truncation, jnp.zeros(num_envs, dtype=bool)
            )

        # All environments should have terminated after 5 steps
        timesteps, states = vec_env.step(states, actions, params, rng)

        chex.assert_trees_all_equal(states.env_state.step_count, jnp.full(num_envs, 5))
        chex.assert_trees_all_equal(timesteps.obs, jnp.full(num_envs, 5))
        chex.assert_trees_all_equal(timesteps.reward, jnp.ones(num_envs))
        chex.assert_trees_all_equal(
            timesteps.termination, jnp.ones(num_envs, dtype=bool)
        )
        chex.assert_trees_all_equal(
            timesteps.truncation, jnp.zeros(num_envs, dtype=bool)
        )

        # Take one more step - this returns reset obs (action is ignored)
        timesteps, states = vec_env.step(states, actions, params, rng)

        chex.assert_trees_all_equal(timesteps.obs, jnp.zeros(num_envs))
        chex.assert_trees_all_equal(states.env_state.step_count, jnp.zeros(num_envs))
        chex.assert_trees_all_equal(timesteps.reward, jnp.zeros(num_envs))
        chex.assert_trees_all_equal(
            timesteps.termination, jnp.zeros(num_envs, dtype=jnp.bool_)
        )
        chex.assert_trees_all_equal(
            timesteps.truncation, jnp.zeros(num_envs, dtype=jnp.bool_)
        )


class TestAutoResetStrategies(chex.TestCase):
    """Tests for autoreset strategy behavior."""

    @parameterized.named_parameters(
        ("next_step", AutoresetMode.NEXT_STEP),
        ("same_step", AutoresetMode.SAME_STEP),
    )
    def test_complete_strategy(self, mode, num_envs=8):
        """Test COMPLETE autoreset strategy produces unique reset states.

        With COMPLETE strategy, when environments reset, each should receive
        a unique reset state since N unique reset states are generated.
        """
        # Use RandomCountingEnv so all envs terminate at the same step
        # and we can verify reset state uniqueness via random_id
        env, params = RandomCountingEnv.new(max_steps=3)
        vec_env = VMapVectorEnv(
            env,
            num_envs=num_envs,
            autoreset_mode=mode,
            autoreset_strategy=AutoresetStrategy.COMPLETE,
        )

        rng = jax.random.PRNGKey(42)
        timesteps, states = vec_env.reset(params, rng)

        # Initial reset should produce unique random_ids for all envs
        initial_random_ids = states.env_state.random_id
        chex.assert_shape(initial_random_ids, (num_envs, 4))

        # Verify all initial random_ids are unique
        for i in range(num_envs):
            for j in range(i + 1, num_envs):
                self.assertFalse(
                    jnp.allclose(initial_random_ids[i], initial_random_ids[j]),
                    f"Initial random_ids at {i} and {j} should be different",
                )

        # Step until all envs terminate (3 steps for max_steps=3)
        actions = vec_env.action_space.sample(rng)
        for _ in range(3):
            rng, step_rng = jax.random.split(rng)
            timesteps, states = vec_env.step(states, actions, params, step_rng)

        # For SAME_STEP mode, states are already reset with new random_ids
        # For NEXT_STEP mode, we need one more step to get reset states
        if mode == AutoresetMode.NEXT_STEP:
            rng, step_rng = jax.random.split(rng)
            timesteps, states = vec_env.step(states, actions, params, step_rng)

        # Now states should have new unique random_ids from the reset
        reset_random_ids = states.env_state.random_id

        # Verify all reset random_ids are unique (COMPLETE strategy)
        for i in range(num_envs):
            for j in range(i + 1, num_envs):
                self.assertFalse(
                    jnp.allclose(reset_random_ids[i], reset_random_ids[j]),
                    f"Reset random_ids at {i} and {j} should be different with COMPLETE strategy",
                )

        # Verify reset random_ids are different from initial (new episode)
        for i in range(num_envs):
            self.assertFalse(
                jnp.allclose(reset_random_ids[i], initial_random_ids[i]),
                f"Reset random_id at {i} should differ from initial",
            )

    @parameterized.named_parameters(
        ("next_step", AutoresetMode.NEXT_STEP),
        ("same_step", AutoresetMode.SAME_STEP),
    )
    def test_optimistic_strategy(self, mode, num_envs=8, optimistic_num_resets=2):
        """Test OPTIMISTIC autoreset strategy shares states when M < N.

        With OPTIMISTIC strategy, only M reset states are generated. When more
        than M environments terminate simultaneously, states are reused via
        modulo indexing, so some environments will share the same reset state.
        """
        # Use RandomCountingEnv so all envs terminate at the same step
        env, params = RandomCountingEnv.new(max_steps=3)
        vec_env = VMapVectorEnv(
            env,
            num_envs=num_envs,
            autoreset_mode=mode,
            autoreset_strategy=AutoresetStrategy.OPTIMISTIC,
            optimistic_num_resets=optimistic_num_resets,
        )

        rng = jax.random.PRNGKey(42)
        timesteps, states = vec_env.reset(params, rng)

        # Step until all envs terminate (3 steps for max_steps=3)
        actions = vec_env.action_space.sample(rng)
        for _ in range(3):
            rng, step_rng = jax.random.split(rng)
            timesteps, states = vec_env.step(states, actions, params, step_rng)

        # For SAME_STEP mode, states are already reset
        # For NEXT_STEP mode, we need one more step to get reset states
        if mode == AutoresetMode.NEXT_STEP:
            rng, step_rng = jax.random.split(rng)
            timesteps, states = vec_env.step(states, actions, params, step_rng)

        # Now all envs have reset. With OPTIMISTIC strategy and M=2,
        # the reset states should be repeated via modulo indexing.
        # indices = [0, 1, 2, 3, 4, 5, 6, 7] % 2 = [0, 1, 0, 1, 0, 1, 0, 1]
        reset_random_ids = states.env_state.random_id

        # Count unique random_ids - should be at most M (optimistic_num_resets)
        unique_ids = set()
        for i in range(num_envs):
            # Convert to tuple for hashability
            unique_ids.add(tuple(reset_random_ids[i].tolist()))

        self.assertLessEqual(
            len(unique_ids),
            optimistic_num_resets,
            f"Expected at most {optimistic_num_resets} unique reset states, got {len(unique_ids)}",
        )

        # Verify the modulo pattern: env i should match env (i % M)
        for i in range(num_envs):
            expected_idx = i % optimistic_num_resets
            self.assertTrue(
                jnp.allclose(reset_random_ids[i], reset_random_ids[expected_idx]),
                f"Env {i} should have same reset state as env {expected_idx} (modulo {optimistic_num_resets})",
            )

    @parameterized.named_parameters(
        ("next_step", AutoresetMode.NEXT_STEP),
        ("same_step", AutoresetMode.SAME_STEP),
    )
    def test_precomputed_strategy(self, mode, num_envs=8, num_precomputed=4):
        """Test PRECOMPUTED autoreset strategy uses only precomputed states.

        With PRECOMPUTED strategy, reset states are sampled from a pre-generated
        pool. All reset states after termination should be found in this pool.
        """
        # Use RandomCountingEnv so all envs terminate at the same step
        env, params = RandomCountingEnv.new(max_steps=3)

        # Pre-generate the pool of reset states
        rng = jax.random.PRNGKey(42)
        rng, precompute_rng = jax.random.split(rng)
        precomputed_states = VMapVectorEnv.precompute_reset_states(
            env, params, precompute_rng, num_precomputed
        )
        precomputed_timesteps, precomputed_env_states = precomputed_states

        # Verify precomputed states have expected shape
        chex.assert_shape(precomputed_env_states.random_id, (num_precomputed, 4))

        vec_env = VMapVectorEnv(
            env,
            num_envs=num_envs,
            autoreset_mode=mode,
            autoreset_strategy=AutoresetStrategy.PRECOMPUTED,
            precomputed_states=precomputed_states,
        )

        # Reset and step until termination
        rng, reset_rng = jax.random.split(rng)
        timesteps, states = vec_env.reset(params, reset_rng)

        # Initial reset should use precomputed states
        initial_random_ids = states.env_state.random_id
        precomputed_random_ids = precomputed_env_states.random_id

        # Verify initial random_ids are in the precomputed pool
        for i in range(num_envs):
            found = False
            for j in range(num_precomputed):
                if jnp.allclose(initial_random_ids[i], precomputed_random_ids[j]):
                    found = True
                    break
            self.assertTrue(
                found,
                f"Initial random_id at env {i} should be in precomputed pool",
            )

        # Step until all envs terminate (3 steps for max_steps=3)
        actions = vec_env.action_space.sample(rng)
        for _ in range(3):
            rng, step_rng = jax.random.split(rng)
            timesteps, states = vec_env.step(states, actions, params, step_rng)

        # For SAME_STEP mode, states are already reset
        # For NEXT_STEP mode, we need one more step to get reset states
        if mode == AutoresetMode.NEXT_STEP:
            rng, step_rng = jax.random.split(rng)
            timesteps, states = vec_env.step(states, actions, params, step_rng)

        # Verify reset random_ids are in the precomputed pool
        reset_random_ids = states.env_state.random_id
        for i in range(num_envs):
            found = False
            for j in range(num_precomputed):
                if jnp.allclose(reset_random_ids[i], precomputed_random_ids[j]):
                    found = True
                    break
            self.assertTrue(
                found,
                f"Reset random_id at env {i} should be in precomputed pool",
            )

        # Verify that reset states follow the modulo indexing pattern
        # indices = [0, 1, 2, 3, 4, 5, 6, 7] % 4 = [0, 1, 2, 3, 0, 1, 2, 3]
        for i in range(num_envs):
            expected_idx = i % num_precomputed
            self.assertTrue(
                jnp.allclose(reset_random_ids[i], precomputed_random_ids[expected_idx]),
                f"Reset random_id at env {i} should match precomputed index {expected_idx}",
            )


class TestVMapVectorEnvIntegration(chex.TestCase):
    """Integration tests for VMapVectorEnv."""

    @parameterized.named_parameters(
        (
            "next_step_complete",
            AutoresetMode.NEXT_STEP,
            AutoresetStrategy.COMPLETE,
        ),
        (
            "same_step_complete",
            AutoresetMode.SAME_STEP,
            AutoresetStrategy.COMPLETE,
        ),
        (
            "next_step_optimistic",
            AutoresetMode.NEXT_STEP,
            AutoresetStrategy.OPTIMISTIC,
        ),
        (
            "same_step_optimistic",
            AutoresetMode.SAME_STEP,
            AutoresetStrategy.OPTIMISTIC,
        ),
        (
            "next_step_precomputed",
            AutoresetMode.NEXT_STEP,
            AutoresetStrategy.PRECOMPUTED,
        ),
        (
            "same_step_precomputed",
            AutoresetMode.SAME_STEP,
            AutoresetStrategy.PRECOMPUTED,
        ),
    )
    def test_rollout(self, mode, strategy):
        """Test that a full rollout completes without errors."""
        chex.clear_trace_counter()

        num_envs = 8
        repeats = 100

        env, params = CartPoleEnv.new()

        # Set up strategy-specific parameters
        optimistic_num_resets = None
        precomputed_states = None

        if strategy == AutoresetStrategy.OPTIMISTIC:
            optimistic_num_resets = 4
        elif strategy == AutoresetStrategy.PRECOMPUTED:
            precompute_rng = jax.random.PRNGKey(999)
            precomputed_states = VMapVectorEnv.precompute_reset_states(
                env, params, precompute_rng, num_states=16
            )

        vec_env = VMapVectorEnv(
            env,
            num_envs=num_envs,
            autoreset_mode=mode,
            autoreset_strategy=strategy,
            optimistic_num_resets=optimistic_num_resets,
            precomputed_states=precomputed_states,
        )
        reset_fn = jax.jit(chex.assert_max_traces(vec_env.reset, n=1))
        step_fn = jax.jit(chex.assert_max_traces(vec_env.step, n=1))

        rng = jax.random.PRNGKey(0)
        for _ in range(repeats):
            rng, reset_rng = jax.random.split(rng)
            reset_fn(params, reset_rng)

        timesteps, states = reset_fn(params, rng)
        for _ in range(repeats):
            rng, step_rng, action_rng = jax.random.split(rng, 3)
            actions = vec_env.action_space.sample(action_rng)
            timesteps, states = step_fn(states, actions, params, step_rng)


if __name__ == "__main__":
    absltest.main()
