from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import asdict, dataclass
from os import makedirs
from typing import Iterable, List, Optional, Sequence

import numpy as np

from scheduler import ArrayGaussianScheduleTree, CameraView, load_3dgs_lod_schedule_arrays


@dataclass
class BandwidthSlot:
    index: int
    bandwidth_kb: float
    budget_gaussians: int


@dataclass
class StreamingStep:
    time_index: int
    bandwidth_kb: float
    budget_gaussians: int
    requested_gaussians: int
    new_gaussians: int
    cached_gaussians: int
    total_received_gaussians: int
    rendered_gaussians: int
    client_ply_path: str
    render_path: str
    psnr: Optional[float]
    ssim: Optional[float]
    lpips: Optional[float]
    visible_virtual_nodes: int
    stopped_reason: str
    camera_center: List[float]


def read_bandwidth_trace(path: str, gaussian_bytes: float) -> List[BandwidthSlot]:
    """Read one-column or two-column bandwidth traces and convert KB to Gaussian budgets."""
    if gaussian_bytes <= 0:
        raise ValueError("gaussian_bytes must be positive.")

    slots: List[BandwidthSlot] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.replace(",", " ").split()
            try:
                if len(parts) == 1:
                    index = len(slots)
                    bandwidth_kb = float(parts[0])
                else:
                    index = int(float(parts[0]))
                    bandwidth_kb = float(parts[1])
            except ValueError as exc:
                raise ValueError(f"Invalid bandwidth trace row {line_no + 1}: {raw_line!r}") from exc

            transferable_bytes = max(bandwidth_kb, 0.0) * 1024.0
            slots.append(
                BandwidthSlot(
                    index=index,
                    bandwidth_kb=bandwidth_kb,
                    budget_gaussians=int(transferable_bytes * 10 // gaussian_bytes),
                )
            )

    if not slots:
        raise ValueError(f"No bandwidth samples found in {path}.")
    return slots


def estimate_gaussian_bytes(ply_path: str, num_gaussians: int) -> float:
    """Estimate bytes per Gaussian from the full PLY size and vertex count."""
    if num_gaussians <= 0:
        raise ValueError("Cannot estimate Gaussian size from an empty model.")
    return float(os.path.getsize(ply_path)) / float(num_gaussians)


def resolve_server_ply_path(model_path: str, iteration: int, ply_path: Optional[str]) -> str:
    if ply_path:
        return ply_path

    from utils.system_utils import searchForMaxIteration

    point_cloud_dir = os.path.join(model_path, "point_cloud")
    loaded_iteration = searchForMaxIteration(point_cloud_dir) if iteration == -1 else iteration
    return os.path.join(point_cloud_dir, f"iteration_{loaded_iteration}", "point_cloud.ply")


def camera_to_world_from_view(view) -> np.ndarray:
    world_to_camera = view.world_view_transform.detach().cpu().numpy().T
    return np.linalg.inv(world_to_camera).astype(np.float32)


def rotation_matrix_to_quaternion(rot: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        return np.array(
            [0.25 * s, (rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s],
            dtype=np.float32,
        )

    axis = int(np.argmax(np.diag(rot)))
    if axis == 0:
        s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        quat = np.array([(rot[2, 1] - rot[1, 2]) / s, 0.25 * s, (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s], dtype=np.float32)
    elif axis == 1:
        s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        quat = np.array([(rot[0, 2] - rot[2, 0]) / s, (rot[0, 1] + rot[1, 0]) / s, 0.25 * s, (rot[1, 2] + rot[2, 1]) / s], dtype=np.float32)
    else:
        s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        quat = np.array([(rot[1, 0] - rot[0, 1]) / s, (rot[0, 2] + rot[2, 0]) / s, (rot[1, 2] + rot[2, 1]) / s, 0.25 * s], dtype=np.float32)
    return quat / max(float(np.linalg.norm(quat)), 1e-8)


def quaternion_to_rotation_matrix(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float32)
    quat = quat / max(float(np.linalg.norm(quat)), 1e-8)
    w, x, y, z = quat
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = q0 / max(float(np.linalg.norm(q0)), 1e-8)
    q1 = q1 / max(float(np.linalg.norm(q1)), 1e-8)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        quat = q0 + t * (q1 - q0)
        return quat / max(float(np.linalg.norm(quat)), 1e-8)
    theta_0 = math.acos(np.clip(dot, -1.0, 1.0))
    theta = theta_0 * t
    sin_theta = math.sin(theta)
    sin_theta_0 = math.sin(theta_0)
    return math.cos(theta) * q0 + sin_theta * (q1 - q0 * dot) / sin_theta_0


def interpolate_camera_to_world(c2w0: np.ndarray, c2w1: np.ndarray, t: float) -> np.ndarray:
    out = np.eye(4, dtype=np.float32)
    out[:3, 3] = (1.0 - t) * c2w0[:3, 3] + t * c2w1[:3, 3]
    q0 = rotation_matrix_to_quaternion(c2w0[:3, :3])
    q1 = rotation_matrix_to_quaternion(c2w1[:3, :3])
    out[:3, :3] = quaternion_to_rotation_matrix(slerp(q0, q1, t))
    return out


def interpolate_test_cameras(test_cameras: Sequence, num_frames: int, interpolation_steps: int = 4):
    if not test_cameras:
        raise ValueError("No test cameras found. Please enable eval/test cameras for streaming.")
    if num_frames <= 0:
        return []
    if interpolation_steps <= 0:
        raise ValueError("interpolation_steps must be positive.")

    import torch
    from scene.cameras import MiniCam
    from utils.graphics_utils import getProjectionMatrix

    keyframes = [camera_to_world_from_view(cam) for cam in test_cameras]
    if len(keyframes) == 1:
        keyframes = keyframes * 2
    segment_count = len(keyframes) - 1
    dense_frames = []
    for left in range(segment_count):
        for step in range(interpolation_steps):
            local_t = float(step) / float(interpolation_steps)
            dense_frames.append((left, local_t))
    dense_frames.append((segment_count - 1, 1.0))

    views = []
    for frame_idx in range(num_frames):
        left, local_t = dense_frames[frame_idx % len(dense_frames)]
        c2w = interpolate_camera_to_world(keyframes[left], keyframes[left + 1], local_t)
        w2c = np.linalg.inv(c2w).astype(np.float32)
        ref = test_cameras[min(left, len(test_cameras) - 1)]
        world_view_transform = torch.tensor(w2c, dtype=torch.float32, device="cuda").T
        projection = getProjectionMatrix(ref.znear, ref.zfar, ref.FoVx, ref.FoVy).T.cuda()
        full_proj = world_view_transform.unsqueeze(0).bmm(projection.unsqueeze(0)).squeeze(0)
        view = MiniCam(ref.image_width, ref.image_height, ref.FoVy, ref.FoVx, ref.znear, ref.zfar, world_view_transform, full_proj)
        view.resolution_scale = getattr(ref, "resolution_scale", 1.0)
        views.append(view)
    return views


def describe_interpolated_camera_path(num_test_cameras: int, num_frames: int, interpolation_steps: int) -> str:
    segment_count = max(num_test_cameras - 1, 1)
    dense_frames = segment_count * max(interpolation_steps, 1) + 1
    passes = math.ceil(num_frames / dense_frames) if dense_frames > 0 else 0
    return (
        f"Test cameras: {num_test_cameras}, interpolation_steps={interpolation_steps}, "
        f"dense_path_frames={dense_frames}, requested_frames={num_frames}, trajectory_passes={passes}"
    )


def scheduler_camera_from_render_camera(view) -> CameraView:
    world_to_camera = view.world_view_transform.detach().cpu().numpy().T
    return CameraView(
        world_to_camera=world_to_camera,
        image_width=int(view.image_width),
        image_height=int(view.image_height),
        fov_y=float(view.FoVy),
        outside_foveate=0.1,
        behind_foveate=0.0,
    )


def write_client_ply(server_ply_data, indices: Sequence[int], path: str) -> None:
    from plyfile import PlyData, PlyElement

    makedirs(os.path.dirname(path), exist_ok=True)
    vertex = server_ply_data["vertex"]
    ordered_indices = np.asarray(sorted(indices), dtype=np.int64)
    subset = vertex.data[ordered_indices]
    element = PlyElement.describe(subset, "vertex")
    client_ply = PlyData(
        [element],
        text=server_ply_data.text,
        byte_order=server_ply_data.byte_order,
        comments=server_ply_data.comments,
        obj_info=server_ply_data.obj_info,
    )
    client_ply.write(path)


def get_anchor_levels(gaussians):
    if hasattr(gaussians, "get_level"):
        levels = gaussians.get_level
    elif hasattr(gaussians, "_level"):
        levels = gaussians._level
    else:
        raise AttributeError("The Gaussian model does not expose get_level/_level for LOD scheduling.")
    return levels.squeeze().long()


def compute_projection_scores(render_func_name: str, camera, gaussians, candidate_mask):
    import torch
    from gsplat.cuda._wrapper import fully_fused_projection, fully_fused_projection_2dgs

    scores = torch.zeros(candidate_mask.shape[0], dtype=torch.float32, device=candidate_mask.device)
    candidate_indices = torch_nonzero_flat(candidate_mask)
    if candidate_indices.numel() == 0:
        return candidate_mask.clone(), scores

    means = gaussians.get_anchor[candidate_indices]
    scales = gaussians.get_scaling[candidate_indices][:, :3]
    quats = gaussians.get_rotation[candidate_indices]
    tanfovx = math.tan(camera.FoVx * 0.5)
    tanfovy = math.tan(camera.FoVy * 0.5)
    focal_x = camera.image_width / (2 * tanfovx)
    focal_y = camera.image_height / (2 * tanfovy)
    ks = torch.tensor(
        [[focal_x, 0, camera.image_width / 2.0], [0, focal_y, camera.image_height / 2.0], [0, 0, 1]],
        dtype=means.dtype,
        device=means.device,
    )[None]
    viewmats = camera.world_view_transform.transpose(0, 1)[None]

    if render_func_name == "render_2dgs":
        densifications = torch.zeros((1, means.shape[0], 2), dtype=means.dtype, device=means.device)
        radii, *_ = fully_fused_projection_2dgs(
            means,
            quats,
            scales,
            viewmats,
            densifications,
            ks,
            int(camera.image_width),
            int(camera.image_height),
            eps2d=0.3,
            packed=False,
            near_plane=0.01,
            far_plane=1e10,
            radius_clip=0.0,
            sparse_grad=False,
        )
    else:
        radii, *_ = fully_fused_projection(
            means,
            None,
            quats,
            scales,
            viewmats,
            ks,
            int(camera.image_width),
            int(camera.image_height),
            eps2d=0.3,
            packed=False,
            near_plane=0.01,
            far_plane=1e10,
            radius_clip=0.0,
            sparse_grad=False,
            calc_compensations=False,
        )

    radii = radii.squeeze(0).float()
    visible_candidate = torch.zeros_like(candidate_mask)
    visible_local = radii > 0
    visible_candidate[candidate_indices] = visible_local
    scores[candidate_indices] = radii.clamp_min(0.0)
    return visible_candidate, scores


def get_anchor_opacity(gaussians, device):
    import torch

    if hasattr(gaussians, "get_opacity"):
        opacity = gaussians.get_opacity
    elif hasattr(gaussians, "_opacity"):
        opacity = torch.sigmoid(gaussians._opacity)
    else:
        return None
    return opacity.squeeze().to(device=device).float()


def score_visible_candidates(render_func_name: str, camera, gaussians, candidate_mask, anchors, opacity):
    import torch

    visible_mask, radii = compute_projection_scores(render_func_name, camera, gaussians, candidate_mask)
    visible_indices = torch_nonzero_flat(visible_mask)
    scores = torch.zeros(candidate_mask.shape[0], dtype=torch.float32, device=candidate_mask.device)
    if visible_indices.numel() == 0:
        return visible_mask, scores

    camera_center = camera.camera_center.to(device=anchors.device, dtype=anchors.dtype)
    distances = torch.linalg.norm(anchors[visible_indices] - camera_center, dim=1).float()
    if opacity is None:
        opacity_values = torch.ones_like(distances)
    else:
        opacity_values = opacity[visible_indices].clamp_min(0.0)
    scores[visible_indices] = radii[visible_indices] * opacity_values / torch.sqrt(distances.clamp_min(1.0e-6))
    return visible_mask, scores


def select_layered_incremental_indices(
    tree: ArrayGaussianScheduleTree,
    camera,
    gaussians,
    render_func_name: str,
    client_mask,
    anchors,
    opacity,
    budget: int,
    virtual_node_limit: Optional[int],
):
    import torch

    if budget <= 0:
        return torch_empty_long_like_mask(client_mask), 0, 0, 0, 0

    vnode_count = tree.num_virtual_roots if virtual_node_limit is None else min(max(virtual_node_limit, 0), tree.num_virtual_roots)
    selected_vnodes = list(range(vnode_count))
    current_nodes = [int(idx) for vnode_idx in selected_vnodes for idx in tree.virtual_root_indices[tree.virtual_root_offsets[vnode_idx] : tree.virtual_root_offsets[vnode_idx + 1]]]

    selected_chunks = []
    total_layer_candidates = 0
    projected_candidates = 0
    partial_level = -1
    remaining_budget = int(budget)

    while current_nodes and remaining_budget > 0:
        layer_indices = current_nodes
        layer_tensor = torch.as_tensor(layer_indices, dtype=torch.long, device=client_mask.device)
        unsent_tensor = layer_tensor[~client_mask[layer_tensor]]
        total_layer_candidates += int(unsent_tensor.numel())

        visible_indices = torch_empty_long_like_mask(client_mask)
        scores = torch.zeros(client_mask.shape[0], dtype=torch.float32, device=client_mask.device)
        if unsent_tensor.numel() > 0:
            candidate_mask = torch.zeros_like(client_mask)
            candidate_mask[unsent_tensor] = True
            visible_mask, scores = score_visible_candidates(render_func_name, camera, gaussians, candidate_mask, anchors, opacity)
            visible_indices = torch_nonzero_flat(visible_mask & ~client_mask)
            projected_candidates += int(visible_indices.numel())

        if visible_indices.numel() > remaining_budget:
            partial_level = int(tree.levels[current_nodes[0]]) if current_nodes else -1
            order = torch.argsort(scores[visible_indices], descending=True)
            take = visible_indices[order[:remaining_budget]]
            selected_chunks.append(take)
            remaining_budget = 0
            break

        if visible_indices.numel() > 0:
            selected_chunks.append(visible_indices)
            remaining_budget -= int(visible_indices.numel())

        next_nodes = []
        for node_idx in current_nodes:
            start = int(tree.child_offsets[node_idx])
            end = int(tree.child_offsets[node_idx + 1])
            if end > start:
                next_nodes.extend(tree.child_indices[start:end].tolist())
        current_nodes = next_nodes

    if not selected_chunks:
        return torch_empty_long_like_mask(client_mask), total_layer_candidates, len(selected_vnodes), projected_candidates, partial_level
    return torch.cat(selected_chunks), total_layer_candidates, len(selected_vnodes), projected_candidates, partial_level


def torch_nonzero_flat(mask):
    import torch

    return torch.nonzero(mask, as_tuple=False).squeeze(1)


def torch_empty_long_like_mask(mask):
    import torch

    return torch.empty(0, dtype=torch.long, device=mask.device)


def run_streaming_simulation(
    model_path: str,
    iteration: int,
    ply_path: Optional[str],
    bandwidth_path: str,
    virtual_grid_size: int = 4,
    fork: int = 2,
    virtual_node_limit: Optional[int] = None,
    max_frames: Optional[int] = None,
    output_dir: str = "streaming_output",
    ape_code: int = -1,
    camera_interpolation_steps: int = 4,
    camera_mode: str = "interpolate",
    test_camera_index: int = 0,
) -> List[StreamingStep]:
    import torch
    import torchvision
    import yaml
    from plyfile import PlyData
    from scene import Scene
    from utils.general_utils import get_render_func, parse_cfg, safe_state
    from streaming_metrics import (
        StreamingQualityEvaluator,
        plot_quality_curves,
        select_streaming_cameras,
        summarize_quality,
        write_quality_csv,
    )

    ply_path = resolve_server_ply_path(model_path, iteration, ply_path)

    from plyfile import PlyData
    server_ply_data = PlyData.read(ply_path)
    num_gaussians = server_ply_data["vertex"].count
    tree = load_3dgs_lod_schedule_arrays(ply_path, virtual_grid_size=virtual_grid_size, fork=fork)
    gaussian_bytes = estimate_gaussian_bytes(ply_path, num_gaussians)
    bandwidth_slots = read_bandwidth_trace(bandwidth_path, gaussian_bytes)
    if max_frames is not None:
        bandwidth_slots = bandwidth_slots[:max(max_frames, 0)]

    with open(os.path.join(model_path, "config.yaml"), encoding="utf-8") as handle:
        cfg = yaml.load(handle, Loader=yaml.FullLoader)
    dataset, opt, pipe = parse_cfg(cfg)
    dataset.model_path = model_path
    safe_state(False)

    modules = __import__("scene.gs_model_" + dataset.base_model, fromlist=[""])
    model_config = dataset.model_config
    server_gaussians = getattr(modules, model_config["name"])(**model_config["kwargs"])
    scene = Scene(dataset, server_gaussians, load_iteration=iteration, shuffle=False, resolution_scales=dataset.resolution_scales)
    server_gaussians.eval()
    server_gaussians.set_coarse_interval(opt)
    client_gaussians = getattr(modules, model_config["name"])(**model_config["kwargs"])
    client_gaussians.eval()
    client_gaussians.set_coarse_interval(opt)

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
    renderer = __import__("gaussian_renderer")
    render_func_name = get_render_func(dataset.base_model)
    render_func = getattr(renderer, render_func_name)
    render_dir = os.path.join(output_dir, "renders")
    client_ply_path = os.path.join(output_dir, "client.ply")
    makedirs(render_dir, exist_ok=True)
    makedirs(output_dir, exist_ok=True)
    anchors = server_gaussians.get_anchor
    opacity = get_anchor_opacity(server_gaussians, anchors.device)
    if int(anchors.shape[0]) != num_gaussians:
        raise ValueError(
            f"Server PLY vertex count ({num_gaussians}) does not match render model anchors ({int(anchors.shape[0])})."
        )
    client_mask = torch.zeros(int(anchors.shape[0]), dtype=torch.bool, device=anchors.device)

    steps: List[StreamingStep] = []
    for frame_idx, (slot, render_camera) in enumerate(zip(bandwidth_slots, cameras)):
        new_indices_tensor, candidate_count, visible_virtual_nodes, projected_count, partial_level = select_layered_incremental_indices(
            tree,
            render_camera,
            server_gaussians,
            render_func_name,
            client_mask,
            anchors,
            opacity,
            slot.budget_gaussians,
            virtual_node_limit,
        )
        if new_indices_tensor.numel() > 0:
            client_mask[new_indices_tensor] = True
        received_indices = torch_nonzero_flat(client_mask).detach().cpu().numpy().astype(int).tolist()
        new_indices = new_indices_tensor.detach().cpu().numpy().astype(int).tolist()
        print(
            f"[schedule] frame={frame_idx:05d} t={slot.index} "
            f"tree_vnodes={visible_virtual_nodes} layer_candidate={candidate_count} "
            f"projected={projected_count} partial_level={partial_level} new={len(new_indices)} "
            f"client_total={len(received_indices)} budget={slot.budget_gaussians}"
        )

        render_path = os.path.join(render_dir, f"{frame_idx:05d}.png")
        if received_indices:
            write_client_ply(server_ply_data, received_indices, client_ply_path)
            client_gaussians.load_ply(client_ply_path)
            with torch.no_grad():
                if ape_code == -1:
                    render_pkg = render_func(render_camera, client_gaussians, pipe, scene.background, scene.loaded_iter, dataset.render_mode)
                else:
                    render_pkg = render_func(render_camera, client_gaussians, pipe, scene.background, scene.loaded_iter, dataset.render_mode, ape_code)
            rendering = torch.clamp(render_pkg["render"], 0.0, 1.0)
            torchvision.utils.save_image(rendering, render_path)
            rendered_gaussians = int(render_pkg["visibility_filter"].sum().item())
            step_client_ply_path = client_ply_path
        else:
            rendered_gaussians = 0
            render_path = ""
            rendering = None
            step_client_ply_path = ""
        quality = {"psnr": None, "ssim": None, "lpips": None}
        if quality_evaluator is not None and rendering is not None:
            quality = quality_evaluator.evaluate(rendering, render_camera.original_image)
        print(f"[render]   frame={frame_idx:05d} rendered_points={rendered_gaussians} image={render_path}")
        if quality["psnr"] is not None:
            print(
                f"[quality] frame={frame_idx:05d} "
                f"PSNR={quality['psnr']:.4f} SSIM={quality['ssim']:.4f} LPIPS={quality['lpips']:.4f}"
            )

        steps.append(
            StreamingStep(
                time_index=slot.index,
                bandwidth_kb=slot.bandwidth_kb,
                budget_gaussians=slot.budget_gaussians,
                requested_gaussians=candidate_count,
                new_gaussians=len(new_indices),
                cached_gaussians=max(candidate_count - len(new_indices), 0),
                total_received_gaussians=len(received_indices),
                rendered_gaussians=rendered_gaussians,
                client_ply_path=step_client_ply_path,
                render_path=render_path,
                psnr=quality["psnr"],
                ssim=quality["ssim"],
                lpips=quality["lpips"],
                visible_virtual_nodes=visible_virtual_nodes,
                stopped_reason="tree_projection_budget",
                camera_center=render_camera.camera_center.detach().cpu().numpy().astype(float).tolist(),
            )
        )

    write_steps(os.path.join(output_dir, "steps.csv"), steps)
    rows = [asdict(step) for step in steps]
    if evaluate_quality:
        write_quality_csv(os.path.join(output_dir, "quality.csv"), rows)
        plot_quality_curves(os.path.join(output_dir, "quality_curves.png"), rows, title="Streaming quality by frame")
    print_summary(ply_path, num_gaussians, gaussian_bytes, steps, output_dir)
    return steps


def print_summary(ply_path: str, num_gaussians: int, gaussian_bytes: float, steps: Sequence[StreamingStep], output_dir: str) -> None:
    from streaming_metrics import summarize_quality

    if not steps:
        print("No streaming steps were simulated.")
        return

    total_budget = sum(step.budget_gaussians for step in steps)
    total_requested = sum(step.requested_gaussians for step in steps)
    total_new = steps[-1].total_received_gaussians
    quality_summary = summarize_quality([asdict(step) for step in steps])
    print(f"PLY: {ply_path}")
    print(f"Gaussians: {num_gaussians}")
    print(f"Estimated bytes/Gaussian: {gaussian_bytes:.2f}")
    print(f"Frames: {len(steps)}")
    print(f"Total budget/requested/new unique: {total_budget}/{total_requested}/{total_new}")
    if quality_summary:
        print(
            "Quality: "
            f"PSNR={quality_summary['avg_psnr']:.4f}, "
            f"SSIM={quality_summary['avg_ssim']:.4f}, "
            f"LPIPS={quality_summary['avg_lpips']:.4f}"
        )
    write_summary_csv(
        os.path.join(output_dir, "summary.csv"),
        {
            "ply_path": ply_path,
            "num_gaussians": num_gaussians,
            "gaussian_bytes": gaussian_bytes,
            "frames": len(steps),
            "total_budget_gaussians": total_budget,
            "total_requested_gaussians": total_requested,
            "total_new_unique_gaussians": total_new,
            **quality_summary,
        },
    )
    print("First steps:")
    for step in steps[: min(5, len(steps))]:
        print(
            "  "
            f"t={step.time_index} bw={step.bandwidth_kb:.2f}KB "
            f"budget={step.budget_gaussians} requested={step.requested_gaussians} "
            f"new={step.new_gaussians} cached={step.cached_gaussians} "
            f"vnodes={step.visible_virtual_nodes} reason={step.stopped_reason}"
        )


def write_steps(path: str, steps: Iterable[StreamingStep]) -> None:
    ext = os.path.splitext(path)[1].lower()
    rows = [asdict(step) for step in steps]
    if ext == ".json":
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)
        return

    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(path: str, row: dict) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Testing script parameters")
    parser.add_argument("-m", "--model_path", type=str, required=True, help="Trained model directory containing config.yaml.")
    parser.add_argument("--iteration", default=-1, type=int, help="Model iteration to load, same as render.py.")
    parser.add_argument("--ply", help="Optional server PLY override. Defaults to model_path/point_cloud/iteration_x/point_cloud.ply.")
    parser.add_argument("--bw", default="bw.txt", help="Bandwidth trace. Supports one-column KB or index+KB rows.")
    parser.add_argument("--ape", default=-1, type=int, help="Appearance code, same as render.py.")
    parser.add_argument("--output_dir", default="streaming_output", help="Directory for overwritten client.ply and rendered images.")
    parser.add_argument("--output", help="Optional CSV/JSON path for per-frame simulation records.")
    parser.add_argument("--virtual_grid_size", type=int, default=4, help="Virtual scheduling grid size per axis.")
    parser.add_argument("--fork", type=int, default=2, help="LOD octree branching factor per axis.")
    parser.add_argument("--virtual_node_limit", type=int, default=None, help="Maximum visible virtual nodes per frame.")
    parser.add_argument("--camera_interpolation_steps", type=int, default=4, help="Interpolated camera samples per adjacent test-camera segment.")
    parser.add_argument("--camera_mode", choices=["interpolate", "test"], default="interpolate", help="Use interpolated test-camera path or direct test-set camera order.")
    parser.add_argument("--test_camera_index", type=int, default=0, help="Fixed test camera index used when camera_mode=test.")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit simulated frames for quick tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    steps = run_streaming_simulation(
        model_path=args.model_path,
        iteration=args.iteration,
        ply_path=args.ply,
        bandwidth_path=args.bw,
        virtual_grid_size=args.virtual_grid_size,
        fork=args.fork,
        virtual_node_limit=args.virtual_node_limit,
        max_frames=args.max_frames,
        output_dir=args.output_dir,
        ape_code=args.ape,
        camera_interpolation_steps=args.camera_interpolation_steps,
        camera_mode=args.camera_mode,
        test_camera_index=args.test_camera_index,
    )
    if args.output:
        write_steps(args.output, steps)
        print(f"Wrote per-frame records to {args.output}")


if __name__ == "__main__":
    main()
