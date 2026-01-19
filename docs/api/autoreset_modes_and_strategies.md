# Vector Environments

Vector environments enable running multiple instances of the same environment simultaneously, which is essential for efficient reinforcement learning training. This document explains what vector environments achieve, how JAX enables efficient vectorization, and the autoreset modes and strategies are available in Vamos.

## What Vector Environments Achieve

In reinforcement learning, training typically requires collecting large amounts of experience data from environment interactions. Vector environments solve these problems by batching multiple environment instances together:

```python
# Single environment: one transition per step
timestep, state = env.step(state, action, params, rng)

# Vector environment: N transitions per step
timesteps, states = vec_env.step(states, actions, params, rngs)
```

With vector environments, a single call to `step()` advances N environments in parallel, producing N transitions. This enables:

- **Throughput**: Collect N times more data per wall-clock second
- **Hardware Efficiency**: Saturate GPU/TPU compute with batched operations
- **Stable Learning**: More diverse experience per update improves gradient estimates

## JAX vmap and jit for Efficient Vectorization

Vamos leverages JAX's transformation system to implement vector environments with minimal overhead. Two key transformations enable this:

### vmap: Automatic Vectorization

`jax.vmap` (vectorized map) transforms a function that operates on single inputs into one that operates on batches:

```python
import jax

# Single environment step
def step(state, action, params, rng):
    # ... environment logic ...
    return timestep, new_state

# Vectorized step over N environments
vectorized_step = jax.vmap(step, in_axes=(0, 0, None, 0))

# Now handles batched inputs automatically
timesteps, new_states = vectorized_step(states, actions, params, rngs)
```

Key aspects of vmap:

- **Zero Manual Batching**: No need to rewrite environment code with batch dimensions
- **in_axes Control**: Specify which arguments to vectorize (`0` for first axis) vs broadcast (`None`)
- **Composable**: Can vmap over vmapped functions for nested parallelism

### jit: Just-In-Time Compilation

`jax.jit` compiles functions to optimized XLA code for the target accelerator:

```python
# Compile the vectorized step for maximum performance
jitted_step = jax.jit(vectorized_step)

# First call traces and compiles; subsequent calls are fast
timesteps, new_states = jitted_step(states, actions, params, rngs)
```

Benefits of jit compilation:

- **Operator Fusion**: Multiple operations combined into efficient kernels
- **Memory Optimization**: Intermediate buffers eliminated where possible
- **Accelerator Targeting**: Optimized for GPU/TPU execution

## VMapVectorEnv

The `VMapVectorEnv` class wraps a single environment and uses vmap to execute multiple instances:

```python
from vamos.environments.classic_control.cartpole import CartPoleEnv
from vamos.vector import AutoresetMode, AutoresetStrategy
from vamos.vector.vmap_vector_env import VMapVectorEnv

vec_env = VMapVectorEnv(
    env=CartPoleEnv(),
    num_envs=1024,
    autoreset_mode=AutoresetMode.NEXT_STEP,
    autoreset_strategy=AutoresetStrategy.OPTIMISTIC,
)

# Spaces are automatically vmapped
print(vec_env.observation_space)  # Shape: (1024, 4)
print(vec_env.single_observation_space)  # Shape: (4,)
```

The vector environment automatically:
- Vmaps the observation and action spaces to include the batch dimension
- Handles random key splitting for each environment instance
- Manages autoreset behavior when episodes terminate (configured via `autoreset_mode` and `autoreset_strategy`)

## Autoreset Modes

A fundamental challenge with vector environments is handling episode boundaries. Sub-environments run independently and can end at different timesteps. For example, one environment might reach a terminal state after 50 steps while another continues for 200.

**Autoreset** is the mechanism by which the vector environment automatically resets sub-environments when their episode ends, without requiring manual intervention. The `AutoresetMode` controls *when* this reset occurs relative to the step that caused it.

### The JAX Constraint

Unlike CPU-based implementations that can conditionally execute code, JAX requires all operations to have fixed computation graphs. This means **branching based on runtime values is not allowed**. In practice:

- Both `step()` and `reset()` must be called for all sub-environments at every timestep
- The results are then combined using `jax.lax.select` based on `episode_over` masks
- This is where `AutoresetStrategy` can provide optimizations (discussed in the next section)

### NEXT_STEP Mode

In Next-Step mode, when a sub-environment terminates, it is reset on the **next** `step()` call:

```
Step N:   env terminates → returns terminal observation, termination=True
Step N+1: env resets     → returns initial observation from reset (action is ignored)
```

**Example with max_steps=3:**
```
reset:  obs=0, reward=0, term=False, trunc=False, state.episode_over=False
step 1: obs=1, reward=1, term=False, trunc=False, state.episode_over=False
step 2: obs=2, reward=1, term=False, trunc=False, state.episode_over=False
step 3: obs=3, reward=1, term=True,  trunc=False, state.episode_over=True   ← terminal
step 4: obs=0, reward=0, term=False, trunc=False, state.episode_over=False  ← reset obs
step 5: obs=1, reward=1, term=False, trunc=False, state.episode_over=False  ← new episode
```

**Implementation details:**
- On the reset step (step 4 above), the action is ignored—the step computation runs but results are discarded
- The reset step returns `reward=0`, `termination=False`, `truncation=False`
- `VectorEnvState.episode_over` tracks which envs terminated and need reset on the next step

**Implications for training:**
- The step after termination returns a reset observation that is **not** a valid transition from the previous state
- Therefore, training algorithms must be careful at episode boundaries:
  - For replay buffers: don't add the (terminal_state, action, reset_state) transition
  - For rollout buffers: mask out value errors at boundaries
- For on-policy algorithms that wish to implement truncation, this is the optimal autoreset mode (as using SAME_STEP requires the final_observations to be computed)

### SAME_STEP Mode

In Same-Step mode, when a sub-environment terminates, it is reset within the **same** `step()` call:

```
Step N: env terminates → resets immediately → returns initial observation and store the terminal observation in info["final_obs"]
```

**Example with max_steps=3:**
```
reset:  obs=0, reward=0, term=False, trunc=False, info["final_obs"]=0
step 1: obs=1, reward=1, term=False, trunc=False, info["final_obs"]=1
step 2: obs=2, reward=1, term=False, trunc=False, info["final_obs"]=2
step 3: obs=0, reward=1, term=True,  trunc=False, info["final_obs"]=3  ← reset obs, terminal in info
step 4: obs=1, reward=1, term=False, trunc=False, info["final_obs"]=1  ← new episode continues
```

**Implementation details:**
- On termination (step 3 above), `obs` and `state` are replaced with reset values
- `reward`, `termination`, and `truncation` are preserved from the terminal step
- The terminal observation is stored in `info["final_obs"]`
- `VectorEnvState.episode_over` tracks which envs terminated this step

**Implications for training:**
- The returned observation is always valid for the next action (either continuation or fresh start)
- Terminal observations are available in `timestep.info["final_obs"]` for algorithms that need them
- Simpler training loops since every observation is actionable

**JAX-specific consideration:** Since `info` must have a consistent structure across all sub-environments at every timestep, non-terminal episodes populate `info["final_obs"]` with their **current observation**. This maintains array shape consistency while the `timestep.termination` or `timestep.truncation` flags indicate which entries contain actual final observations:

```python
# After step, for SAME_STEP mode:
# timestep.obs               → next observation (reset obs if terminated)
# timestep.info["final_obs"] → final obs if the episode ended, else current obs
# timestep.termination       → True if episode terminated (use to identify valid final_obs)
```

### Choosing a Mode

| Mode | Pros | Cons |
|------|------|------|
| NEXT_STEP | Final observation directly available; matches single-env semantics | Requires boundary handling in training code |
| SAME_STEP | Simpler training loops; every obs is actionable | Must extract terminal obs from info; slight memory overhead |

## Autoreset Strategies

While autoreset modes define *when* resets occur, autoreset strategies define *how* reset states are computed. As discussed above, JAX's no-branching constraint means reset computations cannot be conditionally skipped. However, we can optimize *what* gets computed. For large numbers of sub-environments (N) or environments with expensive reset functions, these strategies can significantly reduce computational overhead.

### COMPLETE Strategy

The COMPLETE strategy calls the reset function for every sub-environment at every step:

**How it works:**
- Generate N reset states (one per sub-environment)
- Use `jax.lax.select` to choose between step result and reset result based on if episodes are over
- Unused reset states are discarded

**Trade-offs:**
- Simplest to implement and reason about
- Every sub-environment gets a unique initial state
- Wasteful when few environments terminate per step (common with large N or long episodes)
- Reset computation cost scales with N regardless of actual number of episodes over

### OPTIMISTIC Strategy

The OPTIMISTIC strategy generates fewer reset states than sub-environments, assuming only a fraction will terminate each step:

**How it works:**
- Generate M reset states where M << N
- Tile/repeat these M states to cover all N sub-environments
- Sub-environments that terminate are selected from this repeated pool
- Multiple sub-environments may receive the same initial state

**Trade-offs:**
- Significant speedup when M << N and reset is expensive
- Risk: if more than M environments terminate in one step, some will share states
- For sub-environments that share their initial states should diverge quickly to policy stochasticity and environment randomness

**Choosing M:** Set M based on expected terminations per step. For an environment with average episode length L and N sub-environments, approximately N/L environments terminate per step on average. Setting M slightly above this provides a safety margin.

### PRECOMPUTED Strategy

The PRECOMPUTED strategy pre-generates a pool of reset states before training, eliminating reset computation during rollouts entirely:

**How it works:**
- Generate M reset states once before training (M should be > N for diversity)
- During training, terminated sub-environments sample from this fixed pool
- No reset function calls during step execution

**Trade-offs:**
- Zero reset overhead during training—maximum throughput
- Memory cost of storing M reset states
- Agent only trains on M unique initial states (reduced diversity)
- Works well for environments with deterministic or low-variance initial states
- Not suitable for environments where initial state diversity is critical for generalization

### Strategy Comparison

| Strategy | Reset Cost per Step | Initial State Diversity | Best For |
|----------|---------------------|------------------------|----------|
| COMPLETE | O(N) | Maximum (N unique) | Small N, cheap reset, diversity-critical |
| OPTIMISTIC | O(M) where M << N | High (M unique, some sharing) | Large N, expensive reset, long episodes |
| PRECOMPUTED | O(0) | Limited (M total) | Maximum throughput, deterministic resets |

### Choosing a Strategy

```
Is reset computation expensive?
├─ No → Use COMPLETE (simplicity)
└─ Yes
   └─ Is initial state diversity critical for your task?
      ├─ Yes → Use OPTIMISTIC with M ≈ expected_terminations * safety_factor
      └─ No → Use PRECOMPUTED for maximum throughput
```

For most training scenarios with large N (thousands of environments), **OPTIMISTIC** provides a good balance between computational efficiency and state diversity.

## Summary

Vector environments are essential for efficient RL training, enabling parallel data collection across multiple environment instances. Vamos leverages JAX's `vmap` and `jit` transformations to achieve near-linear scaling with minimal implementation overhead.

The key configuration choices are:

1. **Autoreset Mode**: Choose SAME_STEP for simpler training code, or NEXT_STEP if you need direct access to terminal observations.

2. **Autoreset Strategy**: Start with COMPLETE for simplicity. If profiling shows reset overhead is significant, switch to OPTIMISTIC with M set based on your expected termination rate. Use PRECOMPUTED only when maximum throughput is critical and initial state diversity is not.

These options give you fine-grained control over the trade-offs between simplicity, performance, and state diversity—flexibility that is unique to Vamos among JAX RL environment libraries.
