"""Unit tests for vinaAL.data.featurizer."""
from __future__ import annotations

import numpy as np
import pytest

from vinaAL.data.featurizer import dense_morganfp


class TestDenseMorganFP:
    def test_output_shape(self, valid_smiles):
        fp = dense_morganfp(valid_smiles)
        assert fp.shape == (len(valid_smiles), 2048)

    def test_custom_nbits(self, valid_smiles):
        fp = dense_morganfp(valid_smiles, n_bits=512)
        assert fp.shape[1] == 512

    def test_dtype_is_uint8(self, valid_smiles):
        fp = dense_morganfp(valid_smiles)
        assert fp.dtype == np.uint8

    def test_values_binary(self, valid_smiles):
        fp = dense_morganfp(valid_smiles)
        assert set(np.unique(fp)).issubset({0, 1})

    def test_invalid_smiles_yield_zeros(self):
        fps = dense_morganfp(["not_a_smiles"])
        assert fps.sum() == 0

    def test_mixed_valid_invalid(self, mixed_smiles):
        """Valid SMILES produce non-zero rows; invalid ones are all zeros."""
        fp = dense_morganfp(mixed_smiles)
        assert fp.shape[0] == len(mixed_smiles)
        # At least the valid rows should be non-zero
        valid_count = sum(row.sum() > 0 for row in fp)
        assert valid_count >= len(mixed_smiles) - 3   # 3 invalid entries in fixture

    def test_reproducible(self, valid_smiles):
        fp1 = dense_morganfp(valid_smiles)
        fp2 = dense_morganfp(valid_smiles)
        np.testing.assert_array_equal(fp1, fp2)
