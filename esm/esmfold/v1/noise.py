# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Utilities for adding noise to and denoising atom types (discrete) and atom
coordinates (continuous), enabling denoising pre-training objectives for
protein structure models.

Atom-type noise
---------------
Residue / atom types are discrete tokens, so we adopt the BERT-style
masked-language-modelling (MLM) corruption scheme used in ESM pre-training:

* With probability ``mask_prob``:   replace the token with ``mask_token_idx``
* With probability ``random_prob``: replace the token with a uniformly
  sampled token from ``[0, num_token_types)``
* Otherwise:                        keep the original token unchanged

The three probabilities must sum to at most 1.0; any remaining probability
mass means the position is always kept unchanged (i.e. the effective keep
probability is ``1 - mask_prob - random_prob``).

Coordinate noise
----------------
Atom coordinates are continuous 3-D vectors, so we add independent,
isotropic Gaussian noise:

    coords_noisy = coords + eps,   eps ~ N(0, noise_std^2 * I)

The denoising objective is then to predict the original coordinates (or
equivalently to predict the noise ``eps``) from the corrupted input.
"""

import typing as T

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Atom-type (discrete) noise
# ---------------------------------------------------------------------------


def corrupt_atom_types(
    aa: torch.Tensor,
    mask_token_idx: int,
    num_token_types: int,
    mask_prob: float = 0.15,
    random_prob: float = 0.1,
    seq_mask: T.Optional[torch.Tensor] = None,
    generator: T.Optional[torch.Generator] = None,
) -> T.Tuple[torch.Tensor, torch.Tensor]:
    """Apply MLM-style corruption to a batch of residue / atom type indices.

    Args:
        aa: Long tensor of shape ``[B, L]`` containing token indices.
        mask_token_idx: Vocabulary index of the ``[MASK]`` token used to
            replace selected positions.
        num_token_types: Total number of token types in the vocabulary.
            Random replacement tokens are sampled uniformly from
            ``[0, num_token_types)``.
        mask_prob: Probability of replacing a position with the mask token.
        random_prob: Probability of replacing a position with a random token.
        seq_mask: Optional boolean / float tensor of shape ``[B, L]``.
            Positions where ``seq_mask == 0`` (padding) are never corrupted
            and are excluded from the returned corruption mask.
        generator: Optional :class:`torch.Generator` for reproducibility.

    Returns:
        A tuple ``(noisy_aa, corruption_mask)`` where

        * ``noisy_aa`` – Long tensor of the same shape as ``aa`` with
          corrupted token indices.
        * ``corruption_mask`` – Boolean tensor of the same shape as ``aa``;
          ``True`` where a corruption (masking or random replacement) was
          applied.

    Raises:
        ValueError: If ``mask_prob + random_prob > 1.0``.
    """
    if mask_prob + random_prob > 1.0:
        raise ValueError(
            f"mask_prob ({mask_prob}) + random_prob ({random_prob}) must be <= 1.0"
        )

    device = aa.device

    # Draw uniform noise for every position.
    rand = torch.rand(aa.shape, device=device, generator=generator)

    # Positions selected for any kind of corruption.
    corrupt_positions = rand < (mask_prob + random_prob)

    # Of the corrupt positions, those below mask_prob get the mask token;
    # the rest get a random token.  The ratio preserves the relative fraction
    # even though we condition on corruption having occurred.
    use_mask_token = rand < mask_prob  # shape [B, L]

    # Sample random replacement tokens uniformly over the vocabulary.
    random_tokens = torch.randint(
        0,
        num_token_types,
        aa.shape,
        device=device,
        generator=generator,
    )
    mask_tokens = torch.full(aa.shape, mask_token_idx, dtype=aa.dtype, device=device)

    # Build the noisy sequence: start from the original, then apply mask /
    # random tokens where indicated.
    noisy_aa = aa.clone()
    noisy_aa = torch.where(corrupt_positions & ~use_mask_token, random_tokens, noisy_aa)
    noisy_aa = torch.where(corrupt_positions & use_mask_token, mask_tokens, noisy_aa)

    # Exclude padding from the corruption mask.
    corruption_mask = corrupt_positions
    if seq_mask is not None:
        valid = seq_mask.bool()
        noisy_aa = torch.where(valid, noisy_aa, aa)
        corruption_mask = corruption_mask & valid

    return noisy_aa, corruption_mask


# ---------------------------------------------------------------------------
# Atom-coordinate (continuous) noise
# ---------------------------------------------------------------------------


def corrupt_coordinates(
    coords: torch.Tensor,
    noise_std: float,
    coord_mask: T.Optional[torch.Tensor] = None,
    generator: T.Optional[torch.Generator] = None,
) -> T.Tuple[torch.Tensor, torch.Tensor]:
    """Add isotropic Gaussian noise to atom coordinates.

    Args:
        coords: Float tensor of shape ``[B, L, num_atoms, 3]`` (or any shape
            ending in 3) containing the true atom positions.
        noise_std: Standard deviation (in Angstroms) of the Gaussian noise
            to add.  Larger values produce harder denoising tasks.
        coord_mask: Optional boolean / float tensor broadcastable to
            ``coords.shape``.  Positions where ``coord_mask == 0`` receive
            *no* noise and the returned ``noise`` is zero there.
        generator: Optional :class:`torch.Generator` for reproducibility.

    Returns:
        A tuple ``(noisy_coords, noise)`` where

        * ``noisy_coords`` – Float tensor of the same shape as ``coords``
          with Gaussian noise added to unmasked positions.
        * ``noise`` – The actual Gaussian noise that was added; zero where
          ``coord_mask == 0``.  Useful for score-matching / noise-prediction
          denoising objectives.

    Raises:
        ValueError: If ``noise_std <= 0``.
    """
    if noise_std <= 0:
        raise ValueError(f"noise_std must be positive, got {noise_std}")

    noise = torch.randn(coords.shape, device=coords.device, dtype=coords.dtype, generator=generator)
    noise = noise * noise_std

    if coord_mask is not None:
        mask = coord_mask.bool()
        # Broadcast mask to coordinate dimension if needed.
        while mask.ndim < coords.ndim:
            mask = mask.unsqueeze(-1)
        mask = mask.expand_as(coords)
        noise = torch.where(mask, noise, torch.zeros_like(noise))

    noisy_coords = coords + noise
    return noisy_coords, noise


# ---------------------------------------------------------------------------
# Denoising loss functions
# ---------------------------------------------------------------------------


def atom_type_denoising_loss(
    logits: torch.Tensor,
    true_aa: torch.Tensor,
    corruption_mask: torch.Tensor,
    ignore_uncorrupted: bool = True,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy loss for predicting original atom types from corrupted input.

    Args:
        logits: Float tensor of shape ``[B, L, num_token_types]`` – the
            model's predicted log-probabilities (or raw logits) over the
            token vocabulary at each position.
        true_aa: Long tensor of shape ``[B, L]`` – the *original* (clean)
            token indices before corruption.
        corruption_mask: Boolean tensor of shape ``[B, L]``; ``True`` where
            corruption was applied.  When ``ignore_uncorrupted=True`` (the
            default) the loss is computed *only* over these positions,
            matching standard MLM training practice.
        ignore_uncorrupted: If ``True``, uncorrupted positions contribute
            zero to the loss (they are ignored via a weight mask of zero).
        label_smoothing: Label-smoothing coefficient in ``[0, 1)``.

    Returns:
        Scalar mean cross-entropy loss.
    """
    B, L, V = logits.shape

    flat_logits = logits.reshape(B * L, V)
    flat_targets = true_aa.reshape(B * L)

    if ignore_uncorrupted:
        flat_mask = corruption_mask.reshape(B * L).float()
        per_token_loss = F.cross_entropy(
            flat_logits,
            flat_targets,
            reduction="none",
            label_smoothing=label_smoothing,
        )
        loss = (per_token_loss * flat_mask).sum() / flat_mask.sum().clamp(min=1.0)
    else:
        loss = F.cross_entropy(
            flat_logits,
            flat_targets,
            reduction="mean",
            label_smoothing=label_smoothing,
        )

    return loss


def coordinate_denoising_loss(
    pred_coords: torch.Tensor,
    true_coords: torch.Tensor,
    coord_mask: T.Optional[torch.Tensor] = None,
    loss_type: str = "l2",
) -> torch.Tensor:
    """Compute a denoising loss between predicted and true atom coordinates.

    Supports two common choices:

    * ``"l2"`` (default): Mean squared error over all spatial dimensions,
      equivalent to a negative log-likelihood under a unit-variance Gaussian.
    * ``"l1"``: Mean absolute error, which is more robust to outliers.

    Args:
        pred_coords: Float tensor of shape ``[B, L, num_atoms, 3]`` (or any
            shape ending in 3) containing the model's predicted coordinates.
        true_coords: Float tensor of the same shape as ``pred_coords``
            containing the reference (clean) coordinates.
        coord_mask: Optional boolean / float tensor broadcastable to
            ``pred_coords.shape``.  Only masked-in positions contribute to
            the loss; all positions are used when this is ``None``.
        loss_type: One of ``"l2"`` or ``"l1"``.

    Returns:
        Scalar mean denoising loss.

    Raises:
        ValueError: If ``loss_type`` is not one of ``"l2"`` or ``"l1"``.
    """
    if loss_type == "l2":
        per_element_loss = F.mse_loss(pred_coords, true_coords, reduction="none")
    elif loss_type == "l1":
        per_element_loss = F.l1_loss(pred_coords, true_coords, reduction="none")
    else:
        raise ValueError(f"loss_type must be 'l2' or 'l1', got '{loss_type}'")

    if coord_mask is not None:
        mask = coord_mask.bool()
        while mask.ndim < pred_coords.ndim:
            mask = mask.unsqueeze(-1)
        mask = mask.expand_as(pred_coords)
        mask_f = mask.float()
        loss = (per_element_loss * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    else:
        loss = per_element_loss.mean()

    return loss
