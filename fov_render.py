#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import sys
import yaml
import json
import time
import math
import torch
import numpy as np
import torchvision
from os import makedirs
from argparse import ArgumentParser

from scene import Scene
from utils.general_utils import safe_state, parse_cfg, get_render_func
import gaussian_renderer
from gaussian_renderer.render import prefilter_voxel
import gsplat


def render_with_focus(viewpoint_camera, pc, pipe, bg_color, iteration, render_mode,
                      focus_center, focus_radius, high_lod, low_lod, ape_code=-1):
    """
    Render the scene with focus-based LOD control.

    Focus region (within focus_radius of focus_center) uses high_lod,
    outside uses low_lod.
    """
    # Calculate distances from anchors to focus center
    distances = torch.sqrt(torch.sum((pc._anchor - focus_center)**2, dim=1))

    # Set LOD based on distance
    lod_levels = torch.where(distances <= focus_radius, high_lod, low_lod)

    # Set anchor mask based on LOD levels
    pc._anchor_mask = (pc._level.squeeze(dim=1) <= lod_levels)

    visible_mask = prefilter_voxel(viewpoint_camera, pc, pipe, bg_color).squeeze()

    xyz, color, opacity, scaling, rot, sh_degree, selection_mask = \
        pc.generate_neural_gaussians(viewpoint_camera, visible_mask, ape_code)

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    focal_length_x = viewpoint_camera.image_width / (2 * tanfovx)
    focal_length_y = viewpoint_camera.image_height / (2 * tanfovy)
    K = torch.tensor(
        [
            [focal_length_x, 0, viewpoint_camera.image_width / 2.0],
            [0, focal_length_y, viewpoint_camera.image_height / 2.0],
            [0, 0, 1],
        ],
        device="cuda",
    )

    viewmat = viewpoint_camera.world_view_transform.transpose(0, 1)  # [4, 4]
    render_colors, render_alphas, info = gsplat.rasterization(
        means=xyz,  # [N, 3]
        quats=rot,  # [N, 4]
        scales=scaling,  # [N, 3]
        opacities=opacity.squeeze(-1),  # [N,]
        colors=color,
        viewmats=viewmat[None],  # [1, 4, 4]
        Ks=K[None],  # [1, 3, 3]
        backgrounds=bg_color[None],
        width=int(viewpoint_camera.image_width),
        height=int(viewpoint_camera.image_height),
        packed=False,
        sh_degree=sh_degree,
        render_mode=render_mode,
    )

    # [1, H, W, 3] -> [3, H, W]
    if render_colors.shape[-1] == 4:
        colors, depths = render_colors[..., 0:3], render_colors[..., 3:4]
        depth = depths[0].permute(2, 0, 1)
    else:
        colors = render_colors
        depth = None

    rendered_image = colors[0].permute(2, 0, 1)
    radii = info["radii"].squeeze(0)  # [N,]
    try:
        info["means2d"].retain_grad()  # [1, N, 2]
    except:
        pass

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    return_dict = {
        "render": rendered_image,
        "scaling": scaling,
        "viewspace_points": info["means2d"],
        "visibility_filter": radii > 0,
        "visible_mask": visible_mask,
        "selection_mask": selection_mask,
        "opacity": opacity,
        "render_depth": depth
    }

    return return_dict


def render_on_demand(model_path, iteration, viewpoint_camera, focus_center, focus_radius,
                     high_lod, low_lod, output_path=None, ape_code=-1):
    """
    Render on demand with focus-based LOD control.

    Args:
        model_path: Path to the trained model
        iteration: Iteration to load
        viewpoint_camera: Camera object for rendering
        focus_center: Center of focus region [x, y, z]
        focus_radius: Radius of focus region
        high_lod: LOD level for focus region
        low_lod: LOD level for outside region
        output_path: Path to save the rendered image (optional)
        ape_code: APE code for rendering
    """
    with open(os.path.join(model_path, "config.yaml")) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    dataset = parse_cfg(cfg)

    with torch.no_grad():
        modules = __import__('scene.gs_model_' + dataset.base_model, fromlist=[''])
        model_config = dataset.model_config
        gaussians = getattr(modules, model_config['name'])(**model_config['kwargs'])
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False, resolution_scales=dataset.resolution_scales)
        gaussians.eval()

        pipe = dataset.pipe
        background = scene.background

        # Convert focus_center to tensor
        focus_center = torch.tensor(focus_center, device="cuda", dtype=torch.float32)

        torch.cuda.synchronize()
        t0 = time.time()

        render_pkg = render_with_focus(viewpoint_camera, gaussians, pipe, background,
                                     iteration, dataset.render_mode, focus_center,
                                     focus_radius, high_lod, low_lod, ape_code)

        torch.cuda.synchronize()
        t1 = time.time()

        rendering = torch.clamp(render_pkg["render"], 0.0, 1.0)

        if output_path:
            makedirs(os.path.dirname(output_path), exist_ok=True)
            torchvision.utils.save_image(rendering, output_path)

        visible_count = render_pkg["visibility_filter"].sum().item()
        fps = 1.0 / (t1 - t0)

        print(f'Rendered image saved to {output_path}')
        print(f'Visible Gaussians: {visible_count}')
        print(f'FPS: {fps:.5f}')

        return rendering, visible_count, fps


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Render on demand with focus-based LOD control")
    parser.add_argument('-m', '--model_path', type=str, required=True, help="Path to trained model")
    parser.add_argument("--iteration", default=-1, type=int, help="Iteration to load")
    parser.add_argument("--camera_id", type=int, required=True, help="Camera ID to render")
    parser.add_argument("--focus_center", nargs=3, type=float, required=True, help="Focus center [x y z]")
    parser.add_argument("--focus_radius", type=float, required=True, help="Focus radius")
    parser.add_argument("--high_lod", type=int, required=True, help="LOD level for focus region")
    parser.add_argument("--low_lod", type=int, required=True, help="LOD level for outside region")
    parser.add_argument("--ape", default=-1, type=int, help="APE code")
    args = parser.parse_args(sys.argv[1:])

    # Load scene to get camera
    with open(os.path.join(args.model_path, "config.yaml")) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    dataset = parse_cfg(cfg)

    modules = __import__('scene.gs_model_' + dataset.base_model, fromlist=[''])
    model_config = dataset.model_config
    gaussians = getattr(modules, model_config['name'])(**model_config['kwargs'])
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False, resolution_scales=dataset.resolution_scales)

    # Get the specified camera
    test_cameras = scene.getTestCameras()
    if args.camera_id >= len(test_cameras):
        print(f"Camera ID {args.camera_id} out of range. Available: 0-{len(test_cameras)-1}")
        sys.exit(1)

    viewpoint_camera = test_cameras[args.camera_id]

    # Render
    render_on_demand(args.model_path, args.iteration, viewpoint_camera,
                    args.focus_center, args.focus_radius, args.high_lod, args.low_lod,
                    args.output, args.ape)
<parameter name="filePath">/data2/zijian/Octree-AnyGS/fov_render.py