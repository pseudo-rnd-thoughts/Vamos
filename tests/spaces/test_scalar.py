"""Tests for Scalar space constructor edge cases and error handling."""

import chex
import jax.numpy as jnp
import pytest
from absl.testing import absltest

from vamos.spaces.scalar import Scalar


class TestScalarConstructor(chex.TestCase):
    """Test Scalar space constructor edge cases."""

    def test_basic_construction(self):
        """Test basic Scalar construction with just max_val."""
        space = Scalar(5)
        assert space.max_val == 5
        assert space.min_val == 0
        assert space.dtype == jnp.int32
        assert space.shape == ()

    def test_construction_with_min_max(self):
        """Test Scalar construction with explicit min and max values."""
        space = Scalar(min_val=1, max_val=10)
        assert space.min_val == 1
        assert space.max_val == 10
        assert space.dtype == jnp.int32

    def test_construction_with_dtype(self):
        """Test Scalar construction with different dtypes."""
        for dtype in [jnp.int32, jnp.int64, jnp.float32, jnp.float64, jnp.uint8]:
            space = Scalar(5, dtype=dtype)
            assert space.dtype == dtype

    def test_single_value_range(self):
        """Test Scalar where min_val equals max_val (single valid value)."""
        space = Scalar(min_val=5, max_val=5)
        assert space.min_val == 5
        assert space.max_val == 5


class TestScalarErrors(chex.TestCase):
    """Test error handling for scalar construction."""

    def test_non_scalar_max_val_raises(self):
        """Test that non-scalar max_val raises an error."""
        with pytest.raises(AssertionError):
            Scalar(max_val=jnp.array([1, 2, 3]))

    def test_non_scalar_min_val_raises(self):
        """Test that non-scalar min_val raises an error."""
        with pytest.raises(AssertionError):
            Scalar(max_val=5, min_val=jnp.array([1, 2, 3]))

    def test_array_max_val_raises(self):
        """Test that array max_val raises an error."""
        with pytest.raises(AssertionError):
            Scalar(jnp.ones((2, 2)))

    def test_zero_dimensional_array_raises(self):
        """Test that 0-d JAX arrays raise error (should be Python scalars)."""
        # jnp.array(5) creates a 0-d array which chex.assert_scalar rejects
        with pytest.raises(AssertionError):
            Scalar(jnp.array(5))


if __name__ == "__main__":
    absltest.main()
