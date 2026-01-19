"""Tests for Array space constructor edge cases and error handling."""

import chex
import jax.numpy as jnp
import pytest
from absl.testing import absltest

from vamos.spaces.array import Array


class TestArrayConstructor(chex.TestCase):
    """Test Array space constructor edge cases."""

    def test_basic_construction_1d(self):
        """Test basic Array construction with 1D bounds."""
        space = Array(low=jnp.zeros(4), high=jnp.ones(4))
        assert space.shape == (4,)
        assert space.dtype == jnp.float32
        chex.assert_trees_all_equal(space.low, jnp.zeros(4))
        chex.assert_trees_all_equal(space.high, jnp.ones(4))

    def test_dtype_inference_from_bounds(self):
        """Test that dtype is inferred from bounds."""
        space = Array(
            low=jnp.zeros(2, dtype=jnp.float32), high=jnp.ones(2, dtype=jnp.float32)
        )
        assert space.dtype == jnp.float32

    def test_asymmetric_bounds(self):
        """Test Array with different low/high at each position."""
        low = jnp.array([-1.0, 0.0, 1.0])
        high = jnp.array([0.0, 1.0, 2.0])
        space = Array(low=low, high=high)
        chex.assert_trees_all_equal(space.low, low)
        chex.assert_trees_all_equal(space.high, high)

    def test_equal_low_high(self):
        """Test Array where low equals high (single valid value)."""
        space = Array(low=jnp.ones(3), high=jnp.ones(3))
        chex.assert_trees_all_equal(space.low, space.high)

    def test_scalar_like_1d(self):
        """Test Array with shape (1,) - scalar-like but still array."""
        space = Array(low=0, high=1)
        assert space.shape == (1,)


class TestArrayErrors(chex.TestCase):
    def test_mismatched_shapes_raises(self):
        """Test that mismatched low/high shapes raise an error."""
        with pytest.raises(AssertionError):
            Array(low=jnp.zeros(3), high=jnp.ones(4))

    def test_mismatched_dtypes_raises(self):
        """Test that mismatched low/high dtypes raise an error."""
        # Note: float32 vs int32 should still raise
        with pytest.raises(AssertionError):
            Array(
                low=jnp.zeros(3, dtype=jnp.float32), high=jnp.ones(3, dtype=jnp.int32)
            )

    def test_inf_low_raises(self):
        """Test that infinite low bound raises an error."""
        with pytest.raises(AssertionError):
            Array(low=jnp.array([-jnp.inf, 0.0]), high=jnp.ones(2))

    def test_inf_high_raises(self):
        """Test that infinite high bound raises an error."""
        with pytest.raises(AssertionError):
            Array(low=jnp.zeros(2), high=jnp.array([jnp.inf, 1.0]))

    def test_nan_low_raises(self):
        """Test that NaN in low bound raises an error."""
        with pytest.raises(AssertionError):
            Array(low=jnp.array([jnp.nan, 0.0]), high=jnp.ones(2))

    def test_nan_high_raises(self):
        """Test that NaN in high bound raises an error."""
        with pytest.raises(AssertionError):
            Array(low=jnp.zeros(2), high=jnp.array([jnp.nan, 1.0]))

    def test_2d_shape_mismatch_raises(self):
        """Test that 2D shape mismatch raises an error."""
        with pytest.raises(AssertionError):
            Array(low=jnp.zeros((2, 3)), high=jnp.ones((3, 2)))


if __name__ == "__main__":
    absltest.main()
