from __future__ import annotations

import argparse
import csv
import os
import time
from dataclasses import dataclass
from os import makedirs
from typing import Optional

import torch
import torchvision
import yaml

from streaming import (
    estimate_gaussian_bytes,
    get_anchor_opacity,
    read_bandwidth_trace,
    resolve_server_ply_path,
    select_layered_incremental_indices,
    write_summary_csv,
)
from streaming_metrics import (
    StreamingQualityEvaluator,
    plot_quality_curves,
    select_streaming_cameras,
    summarize_quality,
    write_quality_csv,
)
from scheduler import load_3dgs_lod_schedule_arrays


@dataclass
class StepTiming:
    schedule_ms: float = 0.0
    transfer_ms: float = 0.0
    render_ms: float = 0.0
    save_ms: float = 0.0
    total_ms: float = 0.0


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def now() -> float:
    return time.perf_counter()


def elapsed_ms(start: float) -> float:
    return (now() - start) * 1000.0


def render_with_client_mask(render_func, camera, gaussians, pipe, background, iteration, render_mode, client_mask, ape_code):
    original_set_anchor_mask = gaussians.set_anchor_mask

    def masked_set_anchor_mask(cam_center, iter_value, resolution_scale):
        original_set_anchor_mask(cam_center, iter_value, resolution_scale)
        gaussians._anchor_mask = gaussians._anchor_mask & client_mask

    gaussians.set_anchor_mask = masked_set_anchor_mask
    try:
        if ape_code == -1:
            return render_func(camera, gaussians, pipe, background, iteration, render_mode)
        return render_func(camera, gaussians, pipe, background, iteration, render_mode, ape_code)
    finally:
        gaussians.set_anchor_mask = original_set_anchor_mask


def run_streaming_mask_simulation(
    model_path: str,
    iteration: int,
    ply_path: Optional[str],
    bandwidth_path: str,
    virtual_grid_size: int,
    fork: int,
    virtual_node_limit: Optional[int],
    max_frames: Optional[int],
    ape_code: int,
    output_dir: str,
    camera_interpolation_steps: int,
    camera_mode: str,
    test_camera_index: int,
) -> None:
    from scene import Scene
    from utils.general_utils import get_render_func, parse_cfg, safe_state

    setup_start = now()
    ply_path = resolve_server_ply_path(model_path, iteration, ply_path)
    tree_start = now()
    tree = load_3dgs_lod_schedule_arrays(ply_path, virtual_grid_size=virtual_grid_size, fork=fork)
    build_tree_ms = elapsed_ms(tree_start)

    with open(os.path.join(model_path, "config.yaml"), encoding="utf-8") as handle:
        cfg = yaml.load(handle, Loader=yaml.FullLoader)
    dataset, opt, pipe = parse_cfg(cfg)
    dataset.model_path = model_path
    safe_state(False)

    modules = __import__("scene.gs_model_" + dataset.base_model, fromlist=[""])
    model_config = dataset.model_config
    gaussians = getattr(modules, model_config["name"])(**model_config["kwargs"])
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False, resolution_scales=dataset.resolution_scales)
    gaussians.eval()
    gaussians.set_coarse_interval(opt)

    renderer = __import__("gaussian_renderer")
    render_func_name = get_render_func(dataset.base_model)
    render_func = getattr(renderer, render_func_name)
    render_dir = os.path.join(output_dir, "renders")
    makedirs(render_dir, exist_ok=True)

    num_anchors = int(gaussians.get_anchor.shape[0])
    if num_anchors != int(tree.xyz.shape[0]):
        raise ValueError(
            f"Scheduler PLY vertex count ({int(tree.xyz.shape[0])}) does not match render model anchors ({num_anchors})."
        )
    gaussian_bytes = estimate_gaussian_bytes(ply_path, num_anchors)
    bandwidth_slots = read_bandwidth_trace(bandwidth_path, gaussian_bytes)
    if max_frames is not None:
        bandwidth_slots = bandwidth_slots[: max(max_frames, 0)]
    test_cameras = scene.getTestCameras()
    cameras, evaluate_quality, camera_description = select_streaming_cameras(
        test_cameras,
        len(bandwidth_slots),
        camera_mode,
        camera_interpolation_steps,
        test_camera_index,
    )
    print(camera_description)
    quality_evaluator = StreamingQualityEvaluator() if evaluate_quality else None
    anchors = gaussians.get_anchor
    opacity = get_anchor_opacity(gaussians, anchors.device)

    client_mask = torch.zeros(num_anchors, dtype=torch.bool, device=gaussians.get_anchor.device)
    sync_cuda()
    setup_ms = elapsed_ms(setup_start)

    print(f"PLY: {ply_path}")
    print(f"Gaussians: {num_anchors}")
    print(f"Estimated bytes/Gaussian: {gaussian_bytes:.2f}")
    print(f"Frames: {len(bandwidth_slots)}")
    print(f"Schedule tree build time: {build_tree_ms:.2f} ms")
    print(f"Setup time: {setup_ms:.2f} ms")
    print(
        "frame,t,bw_kb,budget,tree_vnodes,layer_candidate,projected,partial_level,new,client_total,rendered,"
        "psnr,ssim,lpips,schedule_ms,transfer_ms,render_ms,save_ms,total_ms"
    )

    steps: list[dict] = []
    timing_sum = StepTiming()
    for frame_idx, (slot, render_camera) in enumerate(zip(bandwidth_slots, cameras)):
        sync_cuda()
        frame_start = now()

        start = now()
        new_indices, candidate_count, visible_virtual_nodes, projected_count, partial_level = select_layered_incremental_indices(
            tree,
            render_camera,
            gaussians,
            render_func_name,
            client_mask,
            anchors,
            opacity,
            slot.budget_gaussians,
            virtual_node_limit,
        )
        sync_cuda()
        schedule_ms = elapsed_ms(start)

        start = now()
        if new_indices.numel() > 0:
            client_mask[new_indices] = True
        sync_cuda()
        transfer_ms = elapsed_ms(start)

        start = now()
        with torch.no_grad():
            render_pkg = render_with_client_mask(
                render_func,
                render_camera,
                gaussians,
                pipe,
                scene.background,
                scene.loaded_iter,
                dataset.render_mode,
                client_mask,
                ape_code,
            )
        sync_cuda()
        render_ms = elapsed_ms(start)

        start = now()
        render_path = os.path.join(render_dir, f"{frame_idx:05d}.png")
        rendering = torch.clamp(render_pkg["render"], 0.0, 1.0)
        torchvision.utils.save_image(rendering, render_path)
        sync_cuda()
        save_ms = elapsed_ms(start)

        rendered_gaussians = int(render_pkg["visibility_filter"].sum().item())
        quality = {"psnr": None, "ssim": None, "lpips": None}
        if quality_evaluator is not None:
            quality = quality_evaluator.evaluate(rendering, render_camera.original_image)
        total_ms = elapsed_ms(frame_start)

        timing_sum.schedule_ms += schedule_ms
        timing_sum.transfer_ms += transfer_ms
        timing_sum.render_ms += render_ms
        timing_sum.save_ms += save_ms
        timing_sum.total_ms += total_ms
        psnr_text = "" if quality["psnr"] is None else f"{quality['psnr']:.4f}"
        ssim_text = "" if quality["ssim"] is None else f"{quality['ssim']:.4f}"
        lpips_text = "" if quality["lpips"] is None else f"{quality['lpips']:.4f}"

        print(
            f"{frame_idx},{slot.index},{slot.bandwidth_kb:.2f},{slot.budget_gaussians},"
            f"{visible_virtual_nodes},{candidate_count},{projected_count},{partial_level},{int(new_indices.numel())},"
            f"{int(client_mask.sum().item())},{rendered_gaussians},"
            f"{psnr_text},{ssim_text},{lpips_text},"
            f"{schedule_ms:.3f},{transfer_ms:.3f},{render_ms:.3f},{save_ms:.3f},{total_ms:.3f}"
        )

        steps.append(
            {
                "frame_index": frame_idx,
                "time_index": slot.index,
                "bandwidth_kb": slot.bandwidth_kb,
                "budget_gaussians": slot.budget_gaussians,
                "tree_vnodes": visible_virtual_nodes,
                "layer_candidate": candidate_count,
                "projected": projected_count,
                "partial_level": partial_level,
                "new_gaussians": int(new_indices.numel()),
                "client_total": int(client_mask.sum().item()),
                "rendered_gaussians": rendered_gaussians,
                "psnr": quality["psnr"],
                "ssim": quality["ssim"],
                "lpips": quality["lpips"],
                "schedule_ms": schedule_ms,
                "transfer_ms": transfer_ms,
                "render_ms": render_ms,
                "save_ms": save_ms,
                "total_ms": total_ms,
                "render_path": render_path,
            }
        )

    frames = max(len(bandwidth_slots), 1)
    print("Averages:")
    quality_summary = summarize_quality(steps)
    summary_row = {
        "ply_path": ply_path,
        "num_gaussians": num_anchors,
        "gaussian_bytes": gaussian_bytes,
        "frames": len(bandwidth_slots),
        "build_tree_ms": build_tree_ms,
        "setup_ms": setup_ms,
        "avg_schedule_ms": timing_sum.schedule_ms / frames,
        "avg_transfer_ms": timing_sum.transfer_ms / frames,
        "avg_render_ms": timing_sum.render_ms / frames,
        "avg_save_ms": timing_sum.save_ms / frames,
        "avg_total_ms": timing_sum.total_ms / frames,
        **quality_summary,
    }
    steps_path = os.path.join(output_dir, "steps.csv")
    with open(steps_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(steps[0].keys()) if steps else [])
        writer.writeheader()
        writer.writerows(steps)
    write_summary_csv(os.path.join(output_dir, "summary.csv"), summary_row)
    if evaluate_quality:
        write_quality_csv(os.path.join(output_dir, "quality.csv"), steps)
        plot_quality_curves(os.path.join(output_dir, "quality_curves.png"), steps, title="Streaming mask quality by frame")
    print(
        f"schedule={timing_sum.schedule_ms / frames:.3f} ms, "
        f"transfer_mask={timing_sum.transfer_ms / frames:.3f} ms, "
        f"render={timing_sum.render_ms / frames:.3f} ms, "
        f"save={timing_sum.save_ms / frames:.3f} ms, "
        f"total={timing_sum.total_ms / frames:.3f} ms"
    )
    if quality_summary:
        print(
            "quality="
            f"PSNR {quality_summary['avg_psnr']:.4f}, "
            f"SSIM {quality_summary['avg_ssim']:.4f}, "
            f"LPIPS {quality_summary['avg_lpips']:.4f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Testing script parameters")
    parser.add_argument("-m", "--model_path", type=str, required=True, help="Trained model directory containing config.yaml.")
    parser.add_argument("--iteration", default=-1, type=int, help="Model iteration to load, same as render.py.")
    parser.add_argument("--ply", help="Optional server PLY override. Defaults to model_path/point_cloud/iteration_x/point_cloud.ply.")
    parser.add_argument("--bw", default="bw.txt", help="Bandwidth trace. Supports one-column KB or index+KB rows.")
    parser.add_argument("--ape", default=-1, type=int, help="Appearance code, same as render.py.")
    parser.add_argument("--output_dir", default="streaming_mask_output", help="Directory for rendered images.")
    parser.add_argument("--virtual_grid_size", type=int, default=4, help="Virtual scheduling grid size per axis.")
    parser.add_argument("--fork", type=int, default=2, help="LOD octree branching factor per axis.")
    parser.add_argument("--virtual_node_limit", type=int, default=None, help="Maximum visible virtual nodes per frame.")
    parser.add_argument("--camera_interpolation_steps", type=int, default=4, help="Interpolated camera samples per adjacent test-camera segment.")
    parser.add_argument("--mode", choices=["interpolate", "test"], default="interpolate", help="Use interpolated test-camera path or direct test-set camera order.")
    parser.add_argument("--test_camera_index", type=int, default=0, help="Fixed test camera index used when mode=test.")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit simulated frames for quick tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_streaming_mask_simulation(
        model_path=args.model_path,
        iteration=args.iteration,
        ply_path=args.ply,
        bandwidth_path=args.bw,
        virtual_grid_size=args.virtual_grid_size,
        fork=args.fork,
        virtual_node_limit=args.virtual_node_limit,
        max_frames=args.max_frames,
        ape_code=args.ape,
        output_dir=args.output_dir,
        camera_interpolation_steps=args.camera_interpolation_steps,
        camera_mode=args.mode,
        test_camera_index=args.test_camera_index,
    )


if __name__ == "__main__":
    main()
