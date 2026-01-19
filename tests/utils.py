"""Test utilities for vamos test suite.

This module provides simple, configurable test environments that can be used
to test vectorized environments, wrappers, and other components.
"""

from typing import Any

import chex
import jax
import jax.numpy as jnp
from flax import struct

import vamos
from vamos.env import Timestep, EnvParams, EnvState
from vamos.spaces import Scalar, Array, Dict


@struct.dataclass
class CountingEnvParams(EnvParams):
    """Parameters for CountingEnv.

    Attributes:
        max_steps: Maximum number of steps before termination. If None, never terminates.
        reward_per_step: Reward given at each step.
    """

    max_steps: int = 10
    reward_per_step: float = 1.0


@struct.dataclass
class CountingEnvState(EnvState):
    """State for CountingEnv.

    Attributes:
        step_count: Current step number in the episode.
    """

    step_count: jax.Array


class CountingEnv(vamos.Env[CountingEnvParams, CountingEnvState]):
    """A simple environment that counts steps until termination.

    This environment is useful for testing:
    - Autoreset behavior (predictable termination after max_steps)
    - Episode statistics (known episode length and total reward)
    - Time limit wrappers
    - Vectorized environment behavior

    The observation is simply the current step count (as a 1D array).
    The action space is discrete with 2 actions (ignored in dynamics).
    Termination occurs when step_count >= max_steps.

    Example:
        >>> env, params = CountingEnv.new(max_steps=5)
        >>> rng = jax.random.PRNGKey(0)
        >>> timestep, state = env.reset(params, rng)
        >>> timestep.obs  # Array([0.])
        >>> timestep, state = env.step(state, 0, params, rng)
        >>> timestep.obs  # Array([1.])
        >>> state.step_count  # Array(1)
    """

    def __init__(self, max_steps: int = 10):
        """Initialize CountingEnv."""
        self.observation_space = Scalar(max_val=max_steps)
        self.action_space = Scalar(max_val=max_steps)

    @staticmethod
    def get_default_params(**kwargs: Any) -> CountingEnvParams:
        """Get default parameters for CountingEnv.

        Args:
            **kwargs: Override default parameter values.
                - max_steps: Maximum steps before termination (default: 10)
                - reward_per_step: Reward per step (default: 1.0)

        Returns:
            CountingEnvParams with specified or default values.
        """
        return CountingEnvParams(**kwargs)

    def reset(
        self, params: CountingEnvParams, rng: chex.PRNGKey
    ) -> tuple[Timestep, CountingEnvState]:
        """Reset the environment to initial state.

        Args:
            params: Environment parameters.
            rng: Random key (unused, but required for interface).

        Returns:
            Initial timestep with obs=0 and state with step_count=0.
        """
        return Timestep(obs=jnp.array(0)), CountingEnvState(step_count=jnp.array(0))

    def step(
        self,
        state: CountingEnvState,
        action: chex.ArrayTree,
        params: CountingEnvParams,
        rng: chex.PRNGKey,
    ) -> tuple[Timestep, CountingEnvState]:
        """Take one step in the environment.

        Args:
            state: Current environment state.
            action: Action (ignored in dynamics).
            params: Environment parameters.
            rng: Random key (unused).

        Returns:
            Timestep with incremented step count and termination if max_steps reached.
        """
        new_step_count = state.step_count + 1
        new_state = CountingEnvState(step_count=new_step_count)

        terminated = new_step_count >= params.max_steps

        timestep = Timestep(
            obs=new_step_count,
            reward=jnp.array(params.reward_per_step, dtype=jnp.float32),
            termination=terminated,
            truncation=jnp.array(False),
            info={},
        )
        return timestep, new_state


@struct.dataclass
class RandomCountingEnvState(EnvState):
    """State for RandomCountingEnv.

    Attributes:
        step_count: Current step number in the episode.
        random_id: Random array generated at reset, constant through episode.
    """

    step_count: jax.Array
    random_id: jax.Array


class RandomCountingEnv(vamos.Env[CountingEnvParams, RandomCountingEnvState]):
    """A counting environment with a random identifier generated at reset.

    This environment is useful for testing autoreset strategies:
    - COMPLETE: Each reset should produce unique random_id values
    - OPTIMISTIC: Some resets may share random_id values when M < N
    - PRECOMPUTED: All resets should come from the precomputed pool

    The observation is a dict with:
    - "step_count": Current step number (deterministic)
    - "random_id": Random array generated at reset (constant through episode)

    Termination occurs when step_count >= max_steps.

    Example:
        >>> env, params = RandomCountingEnv.new(max_steps=5)
        >>> rng = jax.random.PRNGKey(0)
        >>> timestep, state = env.reset(params, rng)
        >>> timestep.obs["step_count"]  # Array(0)
        >>> timestep.obs["random_id"]  # Random array, e.g. Array([0.123, 0.456, ...])
    """

    def __init__(self, max_steps: int = 10, random_id_size: int = 4):
        """Initialize RandomCountingEnv.

        Args:
            max_steps: Maximum steps before termination.
            random_id_size: Size of the random_id array.
        """
        self.random_id_size = random_id_size
        self.observation_space = Dict(
            {
                "step_count": Scalar(max_val=max_steps),
                "random_id": Array(
                    low=jnp.zeros(random_id_size), high=jnp.ones(random_id_size)
                ),
            }
        )
        self.action_space = Scalar(max_val=max_steps)

    @staticmethod
    def get_default_params(**kwargs: Any) -> CountingEnvParams:
        """Get default parameters for RandomCountingEnv."""
        return CountingEnvParams(**kwargs)

    def reset(
        self, params: CountingEnvParams, rng: chex.PRNGKey
    ) -> tuple[Timestep, RandomCountingEnvState]:
        """Reset the environment to initial state.

        Args:
            params: Environment parameters.
            rng: Random key for generating the random_id.

        Returns:
            Initial timestep with obs={"step_count": 0, "random_id": <random>}
            and state with step_count=0 and random_id.
        """
        random_id = jax.random.uniform(rng, (self.random_id_size,))
        state = RandomCountingEnvState(
            step_count=jnp.array(0),
            random_id=random_id,
        )
        timestep = Timestep(obs={"step_count": jnp.array(0), "random_id": random_id})
        return timestep, state

    def step(
        self,
        state: RandomCountingEnvState,
        action: chex.ArrayTree,
        params: CountingEnvParams,
        rng: chex.PRNGKey,
    ) -> tuple[Timestep, RandomCountingEnvState]:
        """Take one step in the environment.

        Args:
            state: Current environment state.
            action: Action (ignored in dynamics).
            params: Environment parameters.
            rng: Random key (unused in step).

        Returns:
            Timestep with incremented step count and termination if max_steps reached.
            The random_id remains constant throughout the episode.
        """
        new_step_count = state.step_count + 1
        new_state = RandomCountingEnvState(
            step_count=new_step_count,
            random_id=state.random_id,
        )

        terminated = new_step_count >= params.max_steps

        timestep = Timestep(
            obs={"step_count": new_step_count, "random_id": state.random_id},
            reward=jnp.array(params.reward_per_step, dtype=jnp.float32),
            termination=terminated,
            truncation=jnp.array(False),
            info={},
        )
        return timestep, new_state
