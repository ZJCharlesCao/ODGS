from __future__ import annotations

import csv
import math
import os
from typing import Optional, Sequence

import numpy as np

from streaming import describe_interpolated_camera_path, interpolate_test_cameras


def select_streaming_cameras(
    test_cameras: Sequence,
    num_frames: int,
    camera_mode: str,
    interpolation_steps: int,
    test_camera_index: int = 0,
):
    if not test_cameras:
        raise ValueError("No test cameras found. Please enable eval/test cameras for streaming.")
    if num_frames <= 0:
        return [], False, "No frames requested."

    if camera_mode == "interpolate":
        description = describe_interpolated_camera_path(len(test_cameras), num_frames, interpolation_steps)
        return interpolate_test_cameras(test_cameras, num_frames, interpolation_steps), False, description

    if camera_mode == "test":
        if test_camera_index < 0 or test_camera_index >= len(test_cameras):
            raise ValueError(
                f"test_camera_index={test_camera_index} is out of range for {len(test_cameras)} test cameras."
            )
        cameras = [test_cameras[test_camera_index] for _ in range(num_frames)]
        description = (
            f"Test cameras: {len(test_cameras)}, mode=test, fixed_test_camera={test_camera_index}, "
            f"requested_frames={num_frames}"
        )
        return cameras, True, description

    raise ValueError(f"Unknown camera_mode={camera_mode!r}. Expected 'interpolate' or 'test'.")


class StreamingQualityEvaluator:
    def __init__(self):
        import lpips

        self.lpips_fn = lpips.LPIPS(net="vgg").cuda()

    def evaluate(self, rendering, gt_image) -> dict:
        import torch
        from utils.image_utils import psnr
        from utils.loss_utils import ssim

        with torch.no_grad():
            render_batch = rendering.unsqueeze(0)
            gt_batch = gt_image[0:3, :, :].unsqueeze(0).to(rendering.device)
            return {
                "psnr": float(psnr(render_batch, gt_batch).item()),
                "ssim": float(ssim(render_batch, gt_batch).item()),
                "lpips": float(self.lpips_fn(render_batch, gt_batch).detach().item()),
            }


def summarize_quality(rows: Sequence[dict]) -> dict:
    quality_rows = [row for row in rows if row.get("psnr") is not None]
    if not quality_rows:
        return {}
    return {
        "avg_psnr": float(np.mean([row["psnr"] for row in quality_rows])),
        "avg_ssim": float(np.mean([row["ssim"] for row in quality_rows])),
        "avg_lpips": float(np.mean([row["lpips"] for row in quality_rows])),
    }


def write_quality_csv(path: str, rows: Sequence[dict]) -> None:
    quality_rows = [row for row in rows if row.get("psnr") is not None]
    if not quality_rows:
        return
    fieldnames = ["frame_index", "psnr", "ssim", "lpips", "client_total", "rendered_gaussians"]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in quality_rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def plot_quality_curves(path: str, rows: Sequence[dict], title: Optional[str] = None) -> None:
    quality_rows = [row for row in rows if row.get("psnr") is not None]
    if not quality_rows:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = [row["frame_index"] for row in quality_rows]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    metrics = [("psnr", "PSNR", "dB"), ("ssim", "SSIM", ""), ("lpips", "LPIPS", "")]
    for ax, (key, label, unit) in zip(axes, metrics):
        ax.plot(frames, [row[key] for row in quality_rows], marker="o", linewidth=1.5, markersize=3)
        ylabel = f"{label} ({unit})" if unit else label
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Frame")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
