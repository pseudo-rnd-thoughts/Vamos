import chex
import jax
import jax.numpy as jnp
from absl.testing import absltest, parameterized

from vamos.spaces.scalar import Scalar
from vamos.spaces.array import Array
from vamos.spaces.dict import Dict

# Comprehensive testing spaces covering all space types and their options
# Note: float64 tests omitted as JAX requires JAX_ENABLE_X64=1 for 64-bit floats
TESTING_SPACES = [
    # Scalar spaces - discrete integer types
    ("scalar_int32_0_to_5", Scalar(5)),
    ("scalar_int32_1_to_5", Scalar(min_val=1, max_val=5)),
    ("scalar_int32_neg5_to_5", Scalar(min_val=-5, max_val=5)),
    ("scalar_int64", Scalar(10, dtype=jnp.int64)),
    ("scalar_uint8", Scalar(255, dtype=jnp.uint8)),
    ("scalar_uint16", Scalar(1000, min_val=100, dtype=jnp.uint16)),
    ("scalar_uint32", Scalar(100, dtype=jnp.uint32)),
    # Scalar spaces - floating point types
    ("scalar_float32", Scalar(1.0, dtype=jnp.float32)),
    ("scalar_float32_neg", Scalar(min_val=-1.0, max_val=1.0, dtype=jnp.float32)),
    ("scalar_float32_large", Scalar(min_val=0.0, max_val=100.0, dtype=jnp.float32)),
    ("scalar_float16", Scalar(min_val=-10.0, max_val=10.0, dtype=jnp.float16)),
    ("scalar_bfloat16", Scalar(min_val=0.0, max_val=1.0, dtype=jnp.bfloat16)),
    # Array spaces - 1D
    ("array_1d_float32", Array(low=jnp.zeros(4), high=jnp.ones(4))),
    (
        "array_1d_float32_small",
        Array(low=jnp.zeros(3, dtype=jnp.float32), high=jnp.ones(3, dtype=jnp.float32)),
    ),
    ("array_1d_neg", Array(low=-jnp.ones(5), high=jnp.ones(5))),
    (
        "array_1d_asymmetric",
        Array(low=jnp.array([-1.0, 0.0, 1.0]), high=jnp.array([0.0, 1.0, 2.0])),
    ),
    # Array spaces - 2D
    ("array_2d_float32", Array(low=jnp.zeros((3, 4)), high=jnp.ones((3, 4)))),
    (
        "array_2d_float32_square",
        Array(
            low=jnp.zeros((2, 2), dtype=jnp.float32),
            high=jnp.ones((2, 2), dtype=jnp.float32),
        ),
    ),
    # Array spaces - 3D (image-like)
    ("array_3d_image", Array(low=jnp.zeros((8, 8, 3)), high=jnp.ones((8, 8, 3)))),
    # Array spaces - integer types
    (
        "array_int32",
        Array(low=jnp.zeros(4, dtype=jnp.int32), high=jnp.full(4, 10, dtype=jnp.int32)),
    ),
    (
        "array_uint8",
        Array(
            low=jnp.zeros(3, dtype=jnp.uint8), high=jnp.full(3, 255, dtype=jnp.uint8)
        ),
    ),
    # Dict spaces - single subspace
    ("dict_single_scalar", Dict({"x": Scalar(5)})),
    ("dict_single_array", Dict({"obs": Array(low=jnp.zeros(4), high=jnp.ones(4))})),
    # Dict spaces - multiple subspaces
    ("dict_multi_scalar", Dict({"a": Scalar(3), "b": Scalar(min_val=0, max_val=10)})),
    (
        "dict_multi_array",
        Dict(
            {
                "position": Array(low=-jnp.ones(3), high=jnp.ones(3)),
                "velocity": Array(low=-jnp.ones(3), high=jnp.ones(3)),
            }
        ),
    ),
    (
        "dict_mixed",
        Dict(
            {
                "discrete": Scalar(5),
                "continuous": Array(low=jnp.zeros(2), high=jnp.ones(2)),
            }
        ),
    ),
    (
        "dict_nested",
        Dict(
            {
                "index": Scalar(5),
                "mask": Array(low=jnp.zeros(2), high=jnp.ones(2)),
                "components": Dict(
                    {
                        "position": Array(low=-jnp.ones(3), high=jnp.ones(3)),
                        "velocity": Array(low=-jnp.ones(3), high=jnp.ones(3)),
                    }
                ),
            }
        ),
    ),
]


class TestSpaces(chex.TestCase):
    @chex.variants(with_jit=True, without_jit=True)
    @parameterized.named_parameters(*TESTING_SPACES)
    def test_sample_contains(self, space):
        """Test that samples are contained within the space.

        Then test that for all other spaces, we test that an error is not raised
        with a sample and a bool is returned. As other spaces can be contained
        within this space, we cannot test that the contains is always true or false.
        """
        chex.clear_trace_counter()
        sample_fn = self.variant(chex.assert_max_traces(space.sample, n=1))
        contain_fn = self.variant(chex.assert_max_traces(space.contains, n=1))

        rng = jax.random.PRNGKey(0)
        # Check that the sample_fn doesn't need to recompile for a new rng value
        for _ in range(10):
            rng, sample_rng = jax.random.split(rng, 2)
            sample = sample_fn(sample_rng)
            assert contain_fn(sample)

        # For every other space, test that contains returns a bool without error.
        # Note: We don't use contain_fn here because different input shapes/structures
        # require JAX to retrace, which is expected behavior.
        for _, other_space in TESTING_SPACES:
            rng, sample_rng = jax.random.split(rng, 2)
            sample = other_space.sample(sample_rng)
            contains = space.contains(sample)
            assert isinstance(contains, (bool, jax.Array)), (
                f"{contains}, {type(contains)}, {space}, {other_space}, {sample}"
            )

    @parameterized.named_parameters(*TESTING_SPACES)
    def test_repr(self, space):
        """Test that repr returns a string for all spaces."""
        # repr doesn't need JIT variants - it's not a JAX operation
        assert isinstance(str(space), str)
        assert isinstance(repr(space), str)
        # Check that class name is in repr
        assert space.__class__.__name__ in repr(space)

    @parameterized.named_parameters(
        {"testcase_name": f"{name}-n={n}", "space": space, "n": n}
        for name, space in TESTING_SPACES
        for n in [1, 4]
    )
    def test_vmap_dtype_shape_equivalence(self, space, n):
        """Test that space.vmap(N).sample() has the same dtype and shape as jax.vmap over N samples."""
        vmap_space = space.vmap(n)

        rng = jax.random.PRNGKey(42)
        vmap_sample = vmap_space.sample(rng)

        # Create reference by vmapping the original sample function
        def sample_n(rng):
            rngs = jax.random.split(rng, n)
            return jax.vmap(space.sample)(rngs)

        reference_sample = sample_n(rng)

        # Check that shapes and dtypes match
        def check_tree_structure(vmapped, reference, path=""):
            if isinstance(vmapped, dict):
                assert isinstance(reference, dict), f"Type mismatch at {path}"
                assert set(vmapped.keys()) == set(reference.keys()), (
                    f"Key mismatch at {path}"
                )
                for key in vmapped.keys():
                    check_tree_structure(vmapped[key], reference[key], f"{path}.{key}")
            else:
                assert vmapped.shape == reference.shape, (
                    f"Shape mismatch at {path}: {vmapped.shape} vs {reference.shape}"
                )
                assert vmapped.dtype == reference.dtype, (
                    f"Dtype mismatch at {path}: {vmapped.dtype} vs {reference.dtype}"
                )

        check_tree_structure(vmap_sample, reference_sample)


if __name__ == "__main__":
    absltest.main()
