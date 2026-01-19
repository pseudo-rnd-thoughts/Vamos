"""Tests for Dict space constructor edge cases and error handling."""

import chex
import jax.numpy as jnp
import pytest
from absl.testing import absltest

from vamos.spaces.scalar import Scalar
from vamos.spaces.array import Array
from vamos.spaces.dict import Dict


class TestDictConstructor(chex.TestCase):
    """Test Dict space constructor edge cases."""

    def test_basic_construction_with_dict(self):
        """Test basic Dict construction with a dict of spaces."""
        space = Dict({"x": Scalar(5)})
        assert "x" in space.spaces
        assert isinstance(space.spaces["x"], Scalar)

        assert space.shape is None
        assert space.dtype is None

    def test_complex_nested_structure(self):
        """Test Dict with complex nested structure."""
        space = Dict(
            {
                "agent": Dict(
                    {
                        "position": Array(low=-jnp.ones(2), high=jnp.ones(2)),
                        "velocity": Array(low=-jnp.ones(2), high=jnp.ones(2)),
                        "action": Scalar(4),
                    }
                ),
                "environment": Dict(
                    {
                        "obstacles": Array(
                            low=jnp.zeros((10, 2)), high=jnp.ones((10, 2))
                        ),
                    }
                ),
                "reward": Scalar(min_val=-1.0, max_val=1.0, dtype=jnp.float32),
            }
        )
        assert "agent" in space.spaces
        assert "environment" in space.spaces
        assert "reward" in space.spaces

    def test_empty_dict(self):
        """Test Dict with empty spaces (edge case)."""
        with pytest.raises(AssertionError):
            Dict({})


if __name__ == "__main__":
    absltest.main()
