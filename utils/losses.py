import torch
import torch.nn.functional as F

from .constants import REC709_LUMA_R, REC709_LUMA_G, REC709_LUMA_B
from .transforms import _downsample_upsample_3d


def image_smoothness_loss(images: torch.Tensor) -> torch.Tensor:
    B, C, H, W = images.shape
    downsampled_images = F.interpolate(images, scale_factor=0.5, mode="bilinear")
    upsampled_images = F.interpolate(downsampled_images, size=(H, W), mode="bilinear")
    return F.mse_loss(images, upsampled_images)


def image_regularization_loss(
    transformed_images: torch.Tensor, original_images: torch.Tensor
) -> torch.Tensor:
    return F.mse_loss(transformed_images, original_images)


def black_level_preservation_loss(
    transformed_images: torch.Tensor,
    original_images: torch.Tensor,
    threshold: float = 1e-2,
) -> torch.Tensor:
    # Compute luminance (approximate perceptual brightness)
    # Using Rec. 709 luma coefficients
    orig_luma = (
        REC709_LUMA_R * original_images[:, 0, :, :]
        + REC709_LUMA_G * original_images[:, 1, :, :]
        + REC709_LUMA_B * original_images[:, 2, :, :]
    )

    trans_luma = (
        REC709_LUMA_R * transformed_images[:, 0, :, :]
        + REC709_LUMA_G * transformed_images[:, 1, :, :]
        + REC709_LUMA_B * transformed_images[:, 2, :, :]
    )

    # Create mask for dark pixels in original image
    dark_mask = (orig_luma < threshold).float()

    # Compute how much dark pixels have been lifted
    # Only penalize when transformed > original (lifting blacks)
    lift = torch.relu(trans_luma - orig_luma)

    # Apply mask and compute loss only on dark regions
    masked_lift = lift * dark_mask

    # Return mean lift in dark regions
    # Add small epsilon to avoid division by zero if no dark pixels
    num_dark_pixels = dark_mask.sum() + 1e-6
    loss = masked_lift.sum() / num_dark_pixels
    return loss


def lut_smoothness_loss(lut: torch.Tensor) -> torch.Tensor:
    smoothed_lut = _downsample_upsample_3d(lut)
    return F.mse_loss(lut, smoothed_lut)


def tonal_range_diversity_loss(lut: torch.Tensor) -> torch.Tensor:
    """
    Penalize the LUT when it applies the same color shift across all tonal ranges.

    Computes the average color delta (from identity) in shadow, midtone, and
    highlight regions of the LUT's input space, then returns a loss that is
    lower when these deltas are more different from each other.

    This encourages the optimizer to create LUTs that treat shadows, midtones,
    and highlights differently — producing split toning, cross-processing, and
    other tonal-range-dependent color grades instead of simple global shifts.

    Args:
        lut: LUT tensor of shape (size, size, size, 3)

    Returns:
        Scalar loss that decreases as tonal range diversity increases.
    """
    size = lut.shape[0]
    device = lut.device

    # Build identity LUT to compute deltas
    coords = torch.linspace(0, 1, size, device=device)
    r, g, b = torch.meshgrid(coords, coords, coords, indexing="ij")
    identity = torch.stack([r, g, b], dim=-1)  # (S, S, S, 3)

    # Delta from identity at each grid point
    delta = lut - identity  # (S, S, S, 3)

    # Compute input luminance at each grid point (Rec. 709)
    luma = (
        REC709_LUMA_R * identity[..., 0]
        + REC709_LUMA_G * identity[..., 1]
        + REC709_LUMA_B * identity[..., 2]
    )

    # Define tonal regions
    shadow_mask = (luma < 0.3).float().unsqueeze(-1)   # (S, S, S, 1)
    mid_mask = ((luma >= 0.3) & (luma <= 0.7)).float().unsqueeze(-1)
    highlight_mask = (luma > 0.7).float().unsqueeze(-1)

    # Average delta per region
    shadow_delta = (delta * shadow_mask).sum(dim=(0, 1, 2)) / (
        shadow_mask.sum() + 1e-6
    )
    mid_delta = (delta * mid_mask).sum(dim=(0, 1, 2)) / (mid_mask.sum() + 1e-6)
    highlight_delta = (delta * highlight_mask).sum(dim=(0, 1, 2)) / (
        highlight_mask.sum() + 1e-6
    )

    # Measure pairwise MSE between the three region deltas, then average
    diff_sh = F.mse_loss(shadow_delta, highlight_delta)
    diff_sm = F.mse_loss(shadow_delta, mid_delta)
    diff_mh = F.mse_loss(mid_delta, highlight_delta)
    avg_diff = (diff_sh + diff_sm + diff_mh) / 3.0

    # Loss = exp(-k * diversity) — bounded in [0, 1], smooth gradients,
    # starts at 1.0 (identity LUT) and decreases as diversity increases.
    # k=100 means diversity of ~0.01 MSE already reduces loss to ~0.37.
    loss = torch.exp(-100.0 * avg_diff)

    return loss


def compute_losses(
    loss_fn,
    transformed_images: torch.Tensor,
    original_images: torch.Tensor,
    representation,
    image_text_weight: float,
    image_smoothness: float,
    image_regularization: float,
    black_preservation: float,
    repr_smoothness: float,
    tonal_diversity: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    # Both CLIP and VLM loss functions accept (transformed_images, original_images)
    # CLIP ignores original_images, VLM uses it for context-aware evaluation
    primary_loss = loss_fn(transformed_images, original_images)
    loss = image_text_weight * primary_loss
    loss_components = {"primary": primary_loss}

    if image_smoothness > 0:
        img_smooth_loss = image_smoothness_loss(transformed_images)
        loss = loss + image_smoothness * img_smooth_loss
        loss_components["img_smooth"] = img_smooth_loss

    if image_regularization > 0:
        img_reg_loss = image_regularization_loss(transformed_images, original_images)
        loss = loss + image_regularization * img_reg_loss
        loss_components["img_reg"] = img_reg_loss

    if black_preservation > 0:
        black_loss = black_level_preservation_loss(transformed_images, original_images)
        loss = loss + black_preservation * black_loss
        loss_components["black"] = black_loss

    if repr_smoothness > 0:
        repr_smooth_loss = representation.smoothness_loss()
        loss = loss + repr_smoothness * repr_smooth_loss
        loss_components["repr_smooth"] = repr_smooth_loss

    if tonal_diversity > 0:
        tonal_div_loss = tonal_range_diversity_loss(representation.lut_tensor)
        loss = loss + tonal_diversity * tonal_div_loss
        loss_components["tonal_div"] = tonal_div_loss

    return loss, loss_components
