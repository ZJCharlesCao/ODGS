"""
render_lod_compare.py

Standalone script to compare rendering quality across cumulative
LOD configurations up to the model's maximum level:
  - lod0
  - lod0+lod1
  - lod0+lod1+lod2
  - lod0+lod1+lod2+lod3

For each configuration the script renders images, records per-view visible
counts, and prints per-split summaries including anchor counts, PSNR/SSIM/LPIPS
and FPS.
"""

import os
import sys
import yaml
import json
import time
import math

import subprocess
cmd = 'nvidia-smi -q -d Memory |grep -A4 GPU|grep Used'
result = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE).stdout.decode().split('\n')
os.environ['CUDA_VISIBLE_DEVICES'] = str(
    min(range(len(result) - 1), key=lambda i: int(result[i].split()[2]))
)
os.system('echo $CUDA_VISIBLE_DEVICES')

import torch
import numpy as np
import torchvision
from tqdm import tqdm
from os import makedirs
from argparse import ArgumentParser

from scene import Scene
from utils.general_utils import safe_state, parse_cfg, get_render_func
from utils.image_utils import psnr as psnr_fn
from utils.loss_utils import ssim as ssim_fn
import gaussian_renderer          # exposes render / render_2dgs
from gaussian_renderer.render import prefilter_voxel, prefilter_voxel_2dgs
import gsplat

_LPIPS_FN = None


def get_lpips_fn():
    global _LPIPS_FN
    if _LPIPS_FN is None:
        import lpips

        _LPIPS_FN = lpips.LPIPS(net="vgg").cuda()
    return _LPIPS_FN


# ---------------------------------------------------------------------------
# Low-level render helpers that accept an explicit max_lod
# ---------------------------------------------------------------------------

def _render_with_lod(viewpoint_camera, pc, pipe, bg_color, iteration,
                     render_mode, ape_code=-1, max_lod=-1):
    """
    Wrapper around gaussian_renderer.render that optionally freezes the active
    anchor set to a cumulative LOD cap while still using the distance-adaptive
    mask from set_anchor_mask().

    max_lod == -1  → normal adaptive behaviour
    max_lod >= 0   → apply adaptive mask, then intersect with _level <= max_lod
    """
    if max_lod >= 0:
        lod_cap_mask = (pc._level.squeeze(dim=1) <= max_lod)
        pc.set_anchor_mask(viewpoint_camera.camera_center, iteration,
                           viewpoint_camera.resolution_scale)
        pc._anchor_mask = pc._anchor_mask & lod_cap_mask
    else:
        pc.set_anchor_mask(viewpoint_camera.camera_center, iteration,
                           viewpoint_camera.resolution_scale)

    visible_mask = prefilter_voxel(viewpoint_camera, pc, pipe, bg_color).squeeze()

    xyz, color, opacity, scaling, rot, sh_degree, selection_mask = \
        pc.generate_neural_gaussians(viewpoint_camera, visible_mask, ape_code)

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    focal_x = viewpoint_camera.image_width  / (2 * tanfovx)
    focal_y = viewpoint_camera.image_height / (2 * tanfovy)
    K = torch.tensor(
        [[focal_x, 0, viewpoint_camera.image_width  / 2.0],
         [0, focal_y, viewpoint_camera.image_height / 2.0],
         [0, 0, 1]], device="cuda"
    )
    viewmat = viewpoint_camera.world_view_transform.transpose(0, 1)

    render_colors, render_alphas, info = gsplat.rasterization(
        means=xyz, quats=rot, scales=scaling,
        opacities=opacity.squeeze(-1), colors=color,
        viewmats=viewmat[None], Ks=K[None],
        backgrounds=bg_color[None],
        width=int(viewpoint_camera.image_width),
        height=int(viewpoint_camera.image_height),
        packed=False, sh_degree=sh_degree, render_mode=render_mode,
    )

    if render_colors.shape[-1] == 4:
        colors, depths = render_colors[..., 0:3], render_colors[..., 3:4]
        depth = depths[0].permute(2, 0, 1)
    else:
        colors, depth = render_colors, None

    rendered_image = colors[0].permute(2, 0, 1)
    radii = info["radii"].squeeze(0)
    try:
        info["means2d"].retain_grad()
    except Exception:
        pass

    return {
        "render": rendered_image,
        "scaling": scaling,
        "viewspace_points": info["means2d"],
        "visibility_filter": radii > 0,
        "visible_mask": visible_mask,
        "selection_mask": selection_mask,
        "opacity": opacity,
        "render_depth": depth,
    }


def _render_2dgs_with_lod(viewpoint_camera, pc, pipe, bg_color, iteration,
                           render_mode, max_lod=-1):
    """Same as above but for 2D-GS."""
    assert render_mode == "RGB+ED", "Only RGB+ED mode is supported for 2D Gaussians."

    if max_lod >= 0:
        lod_cap_mask = (pc._level.squeeze(dim=1) <= max_lod)
        pc.set_anchor_mask(viewpoint_camera.camera_center, iteration,
                           viewpoint_camera.resolution_scale)
        pc._anchor_mask = pc._anchor_mask & lod_cap_mask
    else:
        pc.set_anchor_mask(viewpoint_camera.camera_center, iteration,
                           viewpoint_camera.resolution_scale)

    visible_mask = prefilter_voxel_2dgs(viewpoint_camera, pc, pipe, bg_color).squeeze()

    xyz, color, opacity, scaling, rot, sh_degree, selection_mask = \
        pc.generate_neural_gaussians(viewpoint_camera, visible_mask)

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    focal_x = viewpoint_camera.image_width  / (2 * tanfovx)
    focal_y = viewpoint_camera.image_height / (2 * tanfovy)
    K = torch.tensor(
        [[focal_x, 0, viewpoint_camera.image_width  / 2.0],
         [0, focal_y, viewpoint_camera.image_height / 2.0],
         [0, 0, 1]], device="cuda"
    )
    viewmat = viewpoint_camera.world_view_transform.transpose(0, 1)

    (render_colors, render_alphas, render_normals,
     render_normals_from_depth, render_distort, render_median), info = \
        gsplat.rasterization_2dgs(
            means=xyz, quats=rot, scales=scaling,
            opacities=opacity.squeeze(-1), colors=color,
            viewmats=viewmat[None], Ks=K[None],
            backgrounds=bg_color[None],
            width=int(viewpoint_camera.image_width),
            height=int(viewpoint_camera.image_height),
            packed=False, sh_degree=sh_degree, render_mode=render_mode,
        )

    if render_colors.shape[-1] == 4:
        colors, depths = render_colors[..., 0:3], render_colors[..., 3:4]
        depth = depths[0].permute(2, 0, 1)
    else:
        colors, depth = render_colors, None

    rendered_image = colors[0].permute(2, 0, 1)
    radii = info["radii"].squeeze(0)
    try:
        info["means2d"].retain_grad()
    except Exception:
        pass

    return {
        "render": rendered_image,
        "scaling": scaling,
        "viewspace_points": info["means2d"],
        "visibility_filter": radii > 0,
        "visible_mask": visible_mask,
        "selection_mask": selection_mask,
        "opacity": opacity,
        "render_depth": depth,
        "render_normals": render_normals,
        "render_alphas": render_alphas,
        "render_normals_from_depth": render_normals_from_depth,
        "render_distort": render_distort,
    }


# ---------------------------------------------------------------------------
# render_set / render_sets for one LOD configuration
# ---------------------------------------------------------------------------

def _lod_display_tag(max_lod):
    levels = [f"lod{i}" for i in range(max_lod + 1)]
    return "+".join(levels)


def _lod_dir_tag(max_lod):
    levels = [f"lod{i}" for i in range(max_lod + 1)]
    return "_".join(levels)


def render_set_lod(base_model, model_path, name, iteration, views,
                   gaussians, pipe, background, render_mode,
                   ape_code=-1, max_lod=-1):
    """
    Render all views for a single LOD configuration and save results.

    Output directories:
        renders_lod0/
        renders_lod0_lod1/
        renders_lod0_lod1_lod2/
    """
    tag = _lod_dir_tag(max_lod)
    display_tag = _lod_display_tag(max_lod)
    render_path = os.path.join(model_path, name, f"ours_{iteration}", f"renders_{tag}")
    gts_path    = os.path.join(model_path, name, f"ours_{iteration}", "gt")
    makedirs(render_path, exist_ok=True)
    makedirs(gts_path,    exist_ok=True)

    # Choose the right low-level render function
    is_2dgs = (get_render_func(base_model) == "render_2dgs")

    t_list = []
    psnr_list = []
    ssim_list = []
    lpips_list = []
    per_view_dict = {}
    per_view_psnr = {}
    per_view_ssim = {}
    per_view_lpips = {}
    mode_anchor_count = int((gaussians._level.squeeze(dim=1) <= max_lod).sum().item())
    lpips_fn = get_lpips_fn()

    for idx, view in enumerate(tqdm(views, desc=f"[{display_tag}] rendering")):
        torch.cuda.synchronize(); t0 = time.time()

        with torch.no_grad():
            if is_2dgs:
                render_pkg = _render_2dgs_with_lod(
                    view, gaussians, pipe, background,
                    iteration, render_mode, max_lod=max_lod)
            else:
                render_pkg = _render_with_lod(
                    view, gaussians, pipe, background,
                    iteration, render_mode, ape_code=ape_code, max_lod=max_lod)

        torch.cuda.synchronize(); t1 = time.time()
        t_list.append(t1 - t0)

        rendering = torch.clamp(render_pkg["render"], 0.0, 1.0)
        visible_count = render_pkg["visibility_filter"].sum()
        per_view_dict[f"{idx:05d}.png"] = visible_count.item()

        gt = view.original_image[0:3, :, :]
        render_batch = rendering.unsqueeze(0)
        gt_batch = gt.unsqueeze(0)
        cur_psnr = psnr_fn(render_batch, gt_batch).item()
        cur_ssim = ssim_fn(render_batch, gt_batch).item()
        cur_lpips = lpips_fn(render_batch, gt_batch).detach().item()
        psnr_list.append(cur_psnr)
        ssim_list.append(cur_ssim)
        lpips_list.append(cur_lpips)
        per_view_psnr[f"{idx:05d}.png"] = cur_psnr
        per_view_ssim[f"{idx:05d}.png"] = cur_ssim
        per_view_lpips[f"{idx:05d}.png"] = cur_lpips
        torchvision.utils.save_image(rendering,
                                     os.path.join(render_path, f"{idx:05d}.png"))
        torchvision.utils.save_image(gt,
                                     os.path.join(gts_path,    f"{idx:05d}.png"))

    timing_samples = t_list[5:] if len(t_list) > 5 else t_list
    t = np.array(timing_samples)
    fps = 1.0 / t.mean() if len(t) > 0 else float("nan")
    mean_psnr = float(np.mean(psnr_list)) if psnr_list else float("nan")
    mean_ssim = float(np.mean(ssim_list)) if ssim_list else float("nan")
    mean_lpips = float(np.mean(lpips_list)) if lpips_list else float("nan")
    mean_gs_nums = float(np.mean(list(per_view_dict.values()))) if per_view_dict else float("nan")
    print(
        f"  [{display_tag}] anchors: {mode_anchor_count}  |  "
        f"PSNR: \033[1;36m{mean_psnr:.4f}\033[0m  |  "
        f"SSIM: \033[1;36m{mean_ssim:.4f}\033[0m  |  "
        f"LPIPS: \033[1;36m{mean_lpips:.4f}\033[0m  |  "
        f"FPS: \033[1;35m{fps:.4f}\033[0m"
    )

    json_out = os.path.join(model_path, name, f"ours_{iteration}",
                            f"per_view_count_{tag}.json")
    with open(json_out, "w") as fp:
        json.dump(per_view_dict, fp, indent=True)

    return {
        "split": name,
        "mode_tag": tag,
        "mode_display": display_tag,
        "max_lod": max_lod,
        "anchor_count": mode_anchor_count,
        "psnr": mean_psnr,
        "ssim": mean_ssim,
        "lpips": mean_lpips,
        "fps": fps,
        "gs_nums": mean_gs_nums,
        "per_view_psnr": per_view_psnr,
        "per_view_ssim": per_view_ssim,
        "per_view_lpips": per_view_lpips,
        "per_view_gs_nums": per_view_dict,
    }


def print_lod_mode_summary(split_name, summaries):
    if not summaries:
        return

    print(f"\n=== {split_name.upper()} LOD Summary ===")
    print(f"{'Mode':<18} {'Anchors':>12} {'PSNR':>10} {'SSIM':>10} {'LPIPS':>10} {'FPS':>10}")
    print("-" * 78)
    for item in summaries:
        print(
            f"{item['mode_display']:<18} "
            f"{item['anchor_count']:>12d} "
            f"{item['psnr']:>10.4f} "
            f"{item['ssim']:>10.4f} "
            f"{item['lpips']:>10.4f} "
            f"{item['fps']:>10.4f}"
        )
    print("=" * 78)


def save_metric_style_summary(model_path, split_name, iteration, summaries):
    if not summaries:
        return

    full_dict = {}
    per_view_dict = {}
    for item in summaries:
        method = item["mode_display"]
        full_dict[method] = {
            "PSNR": item["psnr"],
            "SSIM": item["ssim"],
            "LPIPS": item["lpips"],
            "FPS": item["fps"],
            "ANCHORS": item["anchor_count"],
            "GS_NUMS": item["gs_nums"],
        }
        per_view_dict[method] = {
            "PSNR": item["per_view_psnr"],
            "SSIM": item["per_view_ssim"],
            "LPIPS": item["per_view_lpips"],
            "GS_NUMS": item["per_view_gs_nums"],
        }

    out_dir = os.path.join(model_path, split_name, f"ours_{iteration}")
    with open(os.path.join(out_dir, "lod_compare_results.json"), "w") as fp:
        json.dump(full_dict, fp, indent=2)
    with open(os.path.join(out_dir, "lod_compare_per_view.json"), "w") as fp:
        json.dump(per_view_dict, fp, indent=2)


def render_lod_experiment(dataset, opt, pipe, iteration,
                          skip_train, skip_test,
                          ape_code=-1, max_lod=None):
    """
    Load the model once and iterate over every requested LOD configuration.

    Configurations rendered:
      - max_lod=0  (lod0)
      - max_lod=1  (lod0+lod1)
      - ...
      - max_lod=MAX (all available LOD levels in the model)
    """
    modules = __import__(f"scene.gs_model_{dataset.base_model}", fromlist=[""])
    model_config = dataset.model_config
    gaussians = getattr(modules, model_config["name"])(**model_config["kwargs"])
    scene = Scene(dataset, gaussians, load_iteration=iteration,
                  shuffle=False, resolution_scales=dataset.resolution_scales)
    gaussians.eval()
    gaussians.set_coarse_interval(opt)
    makedirs(dataset.model_path, exist_ok=True)

    # Print LOD level statistics
    if hasattr(gaussians, "_level"):
        total = gaussians._level.shape[0]
        max_level_in_model = int(gaussians._level.max().item())
        print(f"\n=== LOD Anchor Statistics ===")
        for lv in range(max_level_in_model + 1):
            cnt = (gaussians._level.squeeze() == lv).sum().item()
            print(f"  LOD {lv}: {cnt:>7d} anchors ({100*cnt/total:5.1f}%)")
        print(f"  Total:  {total:>7d} anchors")
        print(f"=============================\n")
    else:
        max_level_in_model = 0

    if max_lod is None or max_lod < 0:
        max_lod = max_level_in_model
    else:
        max_lod = min(max_lod, max_level_in_model)

    configs = list(range(max_lod + 1))
    if not configs:
        configs = [0]

    print(f"Will render {len(configs)} configuration(s): "
          + ", ".join(_lod_display_tag(c) for c in configs))

    train_views = scene.getTrainCameras() if not skip_train else []
    test_views  = scene.getTestCameras()  if not skip_test  else []
    split_summaries = {"train": [], "test": []}

    for cfg_lod in configs:
        mode_anchor_count = int((gaussians._level.squeeze(dim=1) <= cfg_lod).sum().item())
        print(f"\n--- Configuration: {_lod_display_tag(cfg_lod)} | anchors: {mode_anchor_count} ---")
        if not skip_train and train_views:
            split_summaries["train"].append(
                render_set_lod(dataset.base_model, dataset.model_path,
                               "train", scene.loaded_iter, train_views,
                               gaussians, pipe, scene.background,
                               dataset.render_mode, ape_code, cfg_lod)
            )
        if not skip_test and test_views:
            split_summaries["test"].append(
                render_set_lod(dataset.base_model, dataset.model_path,
                               "test", scene.loaded_iter, test_views,
                               gaussians, pipe, scene.background,
                               dataset.render_mode, ape_code, cfg_lod)
            )

    print_lod_mode_summary("train", split_summaries["train"])
    print_lod_mode_summary("test", split_summaries["test"])
    if not skip_train and train_views:
        save_metric_style_summary(dataset.model_path, "train", scene.loaded_iter, split_summaries["train"])
    if not skip_test and test_views:
        save_metric_style_summary(dataset.model_path, "test", scene.loaded_iter, split_summaries["test"])

    summary_out = os.path.join(dataset.model_path, f"lod_compare_summary_ours_{scene.loaded_iter}.json")
    with open(summary_out, "w") as fp:
        json.dump(split_summaries, fp, indent=2)
    print(f"[summary] Saved to {summary_out}")


# ---------------------------------------------------------------------------
# Lightweight inline metrics (optional – avoids running metrics.py separately)
# ---------------------------------------------------------------------------

def compute_metrics_inline(model_path, iteration, split="test"):
    """
    After all render_set_lod calls have finished, compute PSNR / SSIM / LPIPS
    for every renders_* subdirectory and print a comparison table.
    Requires: pillow, lpips, torchvision
    """
    try:
        import lpips as lpips_lib
        import torchvision.transforms.functional as TF
        from PIL import Image
        from utils.loss_utils import ssim
        from utils.image_utils import psnr as psnr_fn
    except ImportError as e:
        print(f"[metrics] Skipping inline metrics ({e}).")
        return

    base = os.path.join(model_path, split, f"ours_{iteration}")
    gt_dir = os.path.join(base, "gt")
    if not os.path.isdir(gt_dir):
        print(f"[metrics] GT directory not found: {gt_dir}")
        return

    renders_dirs = sorted(
        d for d in os.listdir(base)
        if os.path.isdir(os.path.join(base, d)) and d.startswith("renders_")
    )
    if not renders_dirs:
        print(f"[metrics] No renders_* directories found in {base}.")
        return

    lpips_fn = lpips_lib.LPIPS(net="vgg").cuda()
    gt_files = sorted(os.listdir(gt_dir))

    results = {}
    for rdir in renders_dirs:
        rpath = os.path.join(base, rdir)
        psnrs, ssims, lpipss = [], [], []
        for fname in gt_files:
            rimg_path  = os.path.join(rpath,  fname)
            gt_img_path = os.path.join(gt_dir, fname)
            if not os.path.exists(rimg_path):
                continue
            r  = TF.to_tensor(Image.open(rimg_path )).unsqueeze(0)[:, :3].cuda()
            gt = TF.to_tensor(Image.open(gt_img_path)).unsqueeze(0)[:, :3].cuda()
            psnrs.append(psnr_fn(r, gt).item())
            ssims.append(ssim(r, gt).item())
            lpipss.append(lpips_fn(r, gt).item())
        results[rdir] = {
            "PSNR":  float(np.mean(psnrs)),
            "SSIM":  float(np.mean(ssims)),
            "LPIPS": float(np.mean(lpipss)),
        }

    # Print comparison table
    col_w = max(len(k) for k in results) + 2
    header = f"{'Configuration':<{col_w}}  {'PSNR':>8}  {'SSIM':>8}  {'LPIPS':>8}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for tag, m in results.items():
        print(f"{tag:<{col_w}}  {m['PSNR']:>8.4f}  {m['SSIM']:>8.4f}  {m['LPIPS']:>8.4f}")
    print("=" * len(header) + "\n")

    out_path = os.path.join(model_path, f"lod_comparison_{split}.json")
    with open(out_path, "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"[metrics] Results saved to {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = ArgumentParser(description="LOD comparison rendering script")
    parser.add_argument("-m", "--model_path", type=str, required=True,
                        help="Path to the trained model directory.")
    parser.add_argument("--iteration", default=-1, type=int,
                        help="Checkpoint iteration (-1 = latest).")
    parser.add_argument("--ape", default=-1, type=int,
                        help="Appearance embedding code (pass-through to renderer).")
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip rendering training views.")
    parser.add_argument("--skip_test", action="store_true",
                        help="Skip rendering test views.")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--max_lod", default=-1, type=int,
        help="Highest cumulative fixed LOD to render (-1 = use model maximum)."
    )
    parser.add_argument(
        "--eval_metrics", action="store_true",
        help="After rendering, compute PSNR/SSIM/LPIPS inline and print a "
             "comparison table (requires lpips package)."
    )
    args = parser.parse_args(sys.argv[1:])

    with open(os.path.join(args.model_path, "config.yaml")) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    lp, op, pp = parse_cfg(cfg)
    lp.model_path = args.model_path

    print(f"LOD comparison experiment → {args.model_path}")
    safe_state(args.quiet)

    render_lod_experiment(
        lp, op, pp,
        iteration=args.iteration,
        skip_train=args.skip_train,
        skip_test=args.skip_test,
        ape_code=args.ape,
        max_lod=args.max_lod,
    )

    if args.eval_metrics:
        loaded_iter = args.iteration
        if loaded_iter == -1:
            from utils.system_utils import searchForMaxIteration
            loaded_iter = searchForMaxIteration(
                os.path.join(args.model_path, "point_cloud"))
        if not args.skip_test:
            compute_metrics_inline(args.model_path, loaded_iter, split="test")
        if not args.skip_train:
            compute_metrics_inline(args.model_path, loaded_iter, split="train")
