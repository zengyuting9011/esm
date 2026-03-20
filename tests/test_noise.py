# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Tests for esm.esmfold.v1.noise – atom-type and coordinate noise utilities.
"""

import pytest
import torch

from esm.esmfold.v1.noise import (
    atom_type_denoising_loss,
    coordinate_denoising_loss,
    corrupt_atom_types,
    corrupt_coordinates,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

VOCAB_SIZE = 20
MASK_IDX = 0
B, L = 2, 10
NUM_ATOMS = 4
PADDING_START = L - L // 2  # index at which padding begins in partial-mask tests


def _make_aa(seed: int = 0) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.randint(1, VOCAB_SIZE, (B, L), generator=g)


def _make_coords(seed: int = 0) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.randn(B, L, NUM_ATOMS, 3, generator=g)


# ---------------------------------------------------------------------------
# corrupt_atom_types
# ---------------------------------------------------------------------------


class TestCorruptAtomTypes:
    def test_output_shape(self):
        aa = _make_aa()
        noisy, mask = corrupt_atom_types(aa, MASK_IDX, VOCAB_SIZE)
        assert noisy.shape == aa.shape
        assert mask.shape == aa.shape

    def test_dtype_preserved(self):
        aa = _make_aa()
        noisy, _ = corrupt_atom_types(aa, MASK_IDX, VOCAB_SIZE)
        assert noisy.dtype == aa.dtype

    def test_mask_token_applied(self):
        # With mask_prob=1, random_prob=0 every position must become MASK_IDX.
        aa = _make_aa()
        noisy, corruption_mask = corrupt_atom_types(
            aa, MASK_IDX, VOCAB_SIZE, mask_prob=1.0, random_prob=0.0
        )
        assert noisy.eq(MASK_IDX).all()
        assert corruption_mask.all()

    def test_no_corruption(self):
        # With both probs=0, the output should equal the input.
        aa = _make_aa()
        noisy, corruption_mask = corrupt_atom_types(
            aa, MASK_IDX, VOCAB_SIZE, mask_prob=0.0, random_prob=0.0
        )
        assert torch.equal(noisy, aa)
        assert not corruption_mask.any()

    def test_invalid_probs_raise(self):
        aa = _make_aa()
        with pytest.raises(ValueError):
            corrupt_atom_types(aa, MASK_IDX, VOCAB_SIZE, mask_prob=0.8, random_prob=0.5)

    def test_padding_not_corrupted(self):
        aa = _make_aa()
        # Mark all positions as padding – nothing should be corrupted.
        seq_mask = torch.zeros(B, L)
        noisy, corruption_mask = corrupt_atom_types(
            aa, MASK_IDX, VOCAB_SIZE, mask_prob=1.0, random_prob=0.0, seq_mask=seq_mask
        )
        assert torch.equal(noisy, aa)
        assert not corruption_mask.any()

    def test_partial_padding(self):
        aa = _make_aa()
        # First half of the sequence is valid; second half is padding.
        seq_mask = torch.cat(
            [torch.ones(B, PADDING_START), torch.zeros(B, L - PADDING_START)], dim=1
        )
        noisy, corruption_mask = corrupt_atom_types(
            aa,
            MASK_IDX,
            VOCAB_SIZE,
            mask_prob=1.0,
            random_prob=0.0,
            seq_mask=seq_mask,
        )
        # Padding positions must be unchanged.
        assert torch.equal(noisy[:, PADDING_START:], aa[:, PADDING_START:])
        # Corruption mask must be False in padding regions.
        assert not corruption_mask[:, PADDING_START:].any()

    def test_reproducibility(self):
        aa = _make_aa()
        g1 = torch.Generator().manual_seed(42)
        g2 = torch.Generator().manual_seed(42)
        noisy1, mask1 = corrupt_atom_types(aa, MASK_IDX, VOCAB_SIZE, generator=g1)
        noisy2, mask2 = corrupt_atom_types(aa, MASK_IDX, VOCAB_SIZE, generator=g2)
        assert torch.equal(noisy1, noisy2)
        assert torch.equal(mask1, mask2)

    def test_corruption_rate_approx(self):
        # With a large batch the empirical corruption rate should be close to
        # mask_prob + random_prob.
        aa = torch.randint(1, VOCAB_SIZE, (100, 1000))
        target_rate = 0.25  # mask_prob=0.15 + random_prob=0.10
        _, corruption_mask = corrupt_atom_types(
            aa, MASK_IDX, VOCAB_SIZE, mask_prob=0.15, random_prob=0.10
        )
        actual_rate = corruption_mask.float().mean().item()
        assert abs(actual_rate - target_rate) < 0.02, actual_rate

    def test_random_replacement_tokens_in_range(self):
        # Positions corrupted by random replacement should have valid token ids.
        aa = torch.full((4, 50), 1, dtype=torch.long)
        # Force all corruptions to be random replacements (random_prob=1).
        noisy, corruption_mask = corrupt_atom_types(
            aa, MASK_IDX, VOCAB_SIZE, mask_prob=0.0, random_prob=1.0
        )
        random_tokens = noisy[corruption_mask]
        assert (random_tokens >= 0).all()
        assert (random_tokens < VOCAB_SIZE).all()


# ---------------------------------------------------------------------------
# corrupt_coordinates
# ---------------------------------------------------------------------------


class TestCorruptCoordinates:
    def test_output_shape(self):
        coords = _make_coords()
        noisy, noise = corrupt_coordinates(coords, noise_std=1.0)
        assert noisy.shape == coords.shape
        assert noise.shape == coords.shape

    def test_dtype_preserved(self):
        coords = _make_coords()
        noisy, noise = corrupt_coordinates(coords, noise_std=1.0)
        assert noisy.dtype == coords.dtype

    def test_noise_added(self):
        coords = _make_coords()
        noisy, noise = corrupt_coordinates(coords, noise_std=1.0)
        assert torch.allclose(noisy, coords + noise)

    def test_zero_noise_std_raises(self):
        coords = _make_coords()
        with pytest.raises(ValueError):
            corrupt_coordinates(coords, noise_std=0.0)

    def test_negative_noise_std_raises(self):
        coords = _make_coords()
        with pytest.raises(ValueError):
            corrupt_coordinates(coords, noise_std=-1.0)

    def test_noise_std_scale(self):
        # The empirical standard deviation of the noise should be approximately
        # noise_std for large enough tensors.
        coords = torch.zeros(100, 100, 1, 3)
        std = 2.5
        _, noise = corrupt_coordinates(coords, noise_std=std)
        empirical_std = noise.std().item()
        assert abs(empirical_std - std) < 0.1, empirical_std

    def test_coord_mask_zeros_noise(self):
        coords = _make_coords()
        coord_mask = torch.zeros(B, L)  # All padding – noise should be zero.
        noisy, noise = corrupt_coordinates(coords, noise_std=2.0, coord_mask=coord_mask)
        assert noise.abs().sum().item() == 0
        assert torch.equal(noisy, coords)

    def test_coord_mask_partial(self):
        coords = _make_coords()
        coord_mask = torch.cat(
            [torch.ones(B, PADDING_START), torch.zeros(B, L - PADDING_START)], dim=1
        )
        noisy, noise = corrupt_coordinates(coords, noise_std=1.0, coord_mask=coord_mask)
        # Masked-out half: no noise.
        assert noise[:, PADDING_START:].abs().sum().item() == 0
        # Masked-in half: coords should have changed (noise is non-zero with
        # overwhelming probability for noise_std=1 and reasonably many elements).
        assert not torch.equal(noisy[:, :PADDING_START], coords[:, :PADDING_START])

    def test_reproducibility(self):
        coords = _make_coords()
        g1 = torch.Generator().manual_seed(0)
        g2 = torch.Generator().manual_seed(0)
        noisy1, noise1 = corrupt_coordinates(coords, noise_std=1.0, generator=g1)
        noisy2, noise2 = corrupt_coordinates(coords, noise_std=1.0, generator=g2)
        assert torch.allclose(noisy1, noisy2)
        assert torch.allclose(noise1, noise2)


# ---------------------------------------------------------------------------
# atom_type_denoising_loss
# ---------------------------------------------------------------------------


class TestAtomTypeDenoisingLoss:
    def _logits_and_labels(self):
        aa = _make_aa()
        logits = torch.randn(B, L, VOCAB_SIZE)
        g = torch.Generator().manual_seed(1)
        corruption_mask = (torch.rand(B, L, generator=g) < 0.5).bool()
        return logits, aa, corruption_mask

    def test_output_is_scalar(self):
        logits, aa, mask = self._logits_and_labels()
        loss = atom_type_denoising_loss(logits, aa, mask)
        assert loss.shape == ()

    def test_loss_is_non_negative(self):
        logits, aa, mask = self._logits_and_labels()
        loss = atom_type_denoising_loss(logits, aa, mask)
        assert loss.item() >= 0

    def test_perfect_prediction_gives_low_loss(self):
        aa = _make_aa()
        # Build logits that assign very high probability to the true token.
        logits = torch.full((B, L, VOCAB_SIZE), -1e9)
        logits.scatter_(2, aa.unsqueeze(-1), 1e9)
        mask = torch.ones(B, L, dtype=torch.bool)
        loss = atom_type_denoising_loss(logits, aa, mask)
        assert loss.item() < 0.01

    def test_all_uncorrupted_with_ignore(self):
        logits, aa, _ = self._logits_and_labels()
        no_corruption = torch.zeros(B, L, dtype=torch.bool)
        loss = atom_type_denoising_loss(logits, aa, no_corruption, ignore_uncorrupted=True)
        assert loss.item() == 0.0

    def test_label_smoothing_increases_loss(self):
        aa = _make_aa()
        logits = torch.full((B, L, VOCAB_SIZE), -1e9)
        logits.scatter_(2, aa.unsqueeze(-1), 1e9)
        mask = torch.ones(B, L, dtype=torch.bool)
        loss_no_smooth = atom_type_denoising_loss(logits, aa, mask, label_smoothing=0.0)
        loss_smooth = atom_type_denoising_loss(logits, aa, mask, label_smoothing=0.1)
        assert loss_smooth.item() > loss_no_smooth.item()


# ---------------------------------------------------------------------------
# coordinate_denoising_loss
# ---------------------------------------------------------------------------


class TestCoordinateDenoisingLoss:
    def test_output_is_scalar(self):
        pred = _make_coords()
        true = _make_coords(seed=1)
        loss = coordinate_denoising_loss(pred, true)
        assert loss.shape == ()

    def test_zero_loss_when_perfect(self):
        coords = _make_coords()
        loss = coordinate_denoising_loss(coords, coords)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)

    def test_l1_and_l2_differ(self):
        pred = _make_coords()
        true = _make_coords(seed=1)
        l1 = coordinate_denoising_loss(pred, true, loss_type="l1")
        l2 = coordinate_denoising_loss(pred, true, loss_type="l2")
        assert l1.item() != pytest.approx(l2.item())

    def test_invalid_loss_type_raises(self):
        pred = _make_coords()
        true = _make_coords()
        with pytest.raises(ValueError):
            coordinate_denoising_loss(pred, true, loss_type="huber")

    def test_coord_mask_reduces_loss_coverage(self):
        # With a partial mask the returned loss should differ from the full loss.
        pred = _make_coords()
        true = _make_coords(seed=1)
        coord_mask_full = torch.ones(B, L)
        coord_mask_half = torch.cat(
            [torch.ones(B, PADDING_START), torch.zeros(B, L - PADDING_START)], dim=1
        )
        loss_full = coordinate_denoising_loss(pred, true, coord_mask=coord_mask_full)
        loss_half = coordinate_denoising_loss(pred, true, coord_mask=coord_mask_half)
        assert loss_full.item() != pytest.approx(loss_half.item())

    def test_all_mask_zero_raises_no_error(self):
        # An all-zero mask clamps denominator to 1.0, so no division-by-zero.
        pred = _make_coords()
        true = _make_coords(seed=1)
        coord_mask = torch.zeros(B, L)
        loss = coordinate_denoising_loss(pred, true, coord_mask=coord_mask)
        # All positions are masked out, so the weighted sum is zero.
        assert loss.item() == pytest.approx(0.0, abs=1e-6)
