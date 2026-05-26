from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class GaussianNode:
    index: int
    xyz: np.ndarray
    level: int
    attributes: Dict[str, Any] = field(default_factory=dict)
    parent: Optional["GaussianNode"] = field(default=None, repr=False)
    children: List["GaussianNode"] = field(default_factory=list, repr=False)
    virtual_parent: Optional["VirtualNode"] = field(default=None, repr=False)

    def add_child(self, child: "GaussianNode") -> None:
        child.parent = self
        self.children.append(child)


@dataclass
class VirtualNode:
    index: int
    grid_index: Tuple[int, int, int]
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    center: np.ndarray
    children: List[GaussianNode] = field(default_factory=list, repr=False)

    def add_child(self, child: GaussianNode) -> None:
        child.virtual_parent = self
        self.children.append(child)


@dataclass
class GaussianScheduleTree:
    ply_path: str
    nodes: List[GaussianNode]
    lod_roots: List[GaussianNode]
    virtual_roots: List[VirtualNode]
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    obj_info: Dict[str, float]

    @property
    def num_lod0_roots(self) -> int:
        return len(self.lod_roots)

    @property
    def num_virtual_roots(self) -> int:
        return len(self.virtual_roots)

    def level_counts(self) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        for node in self.nodes:
            counts[node.level] = counts.get(node.level, 0) + 1
        return dict(sorted(counts.items()))

    def max_gaussian_children(self) -> int:
        if not self.nodes:
            return 0
        return max(len(node.children) for node in self.nodes)


@dataclass
class CameraView:
    world_to_camera: np.ndarray
    image_width: int
    image_height: int
    fov_y: float
    outside_foveate: float = 1.0
    behind_foveate: float = 1.0

    @classmethod
    def from_camera_to_world(
        cls,
        camera_to_world: np.ndarray,
        image_width: int,
        image_height: int,
        fov_y: float,
        outside_foveate: float = 1.0,
        behind_foveate: float = 1.0,
    ) -> "CameraView":
        return cls(
            world_to_camera=np.linalg.inv(np.asarray(camera_to_world, dtype=np.float32)),
            image_width=image_width,
            image_height=image_height,
            fov_y=fov_y,
            outside_foveate=outside_foveate,
            behind_foveate=behind_foveate,
        )

    @property
    def aspect(self) -> float:
        return float(self.image_width) / max(float(self.image_height), 1.0)

    @property
    def fov_x(self) -> float:
        return 2.0 * math.atan(math.tan(self.fov_y * 0.5) * self.aspect)

    @property
    def camera_center(self) -> np.ndarray:
        camera_to_world = np.linalg.inv(np.asarray(self.world_to_camera, dtype=np.float32))
        return camera_to_world[:3, 3]


@dataclass
class SplatSelection:
    splats: List[GaussianNode]
    virtual_nodes: List[VirtualNode]
    output_splats: List[GaussianNode]
    frontier_splats: List[GaussianNode]
    budget: int
    stopped_reason: str

    @property
    def splat_indices(self) -> List[int]:
        return [splat.index for splat in self.splats]


@dataclass
class ArrayGaussianScheduleTree:
    ply_path: str
    xyz: np.ndarray
    levels: np.ndarray
    parent_array: np.ndarray
    child_offsets: np.ndarray
    child_indices: np.ndarray
    lod0_indices: np.ndarray
    virtual_root_offsets: np.ndarray
    virtual_root_indices: np.ndarray
    virtual_root_bounds_min: np.ndarray
    virtual_root_bounds_max: np.ndarray
    virtual_root_centers: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    obj_info: Dict[str, float]
    level_indices: List[np.ndarray]

    @property
    def num_lod0_roots(self) -> int:
        return int(self.lod0_indices.shape[0])

    @property
    def num_virtual_roots(self) -> int:
        return int(self.virtual_root_centers.shape[0])

    def level_counts(self) -> Dict[int, int]:
        return {int(i): int(arr.shape[0]) for i, arr in enumerate(self.level_indices) if arr.shape[0] > 0}


def load_3dgs_lod_schedule(
    ply_path: str,
    virtual_grid_size: int = 4,
    fork: int = 2,
    max_sh_degree: int = 3,
    strict_parent: bool = False,
) -> GaussianScheduleTree:
    """
    Load an Octree-3DGS LOD PLY and build scheduling roots.

    The returned structure first merges fine LOD Gaussians into coarser LOD
    parents until LOD0. Then it creates a virtual 4x4x4 grid over the full
    Gaussian bounding box and attaches every LOD0 tree root to its virtual cell.
    """
    try:
        from plyfile import PlyData
    except ImportError as exc:
        raise ImportError("load_3dgs_lod_schedule requires the 'plyfile' package.") from exc

    plydata = PlyData.read(ply_path)
    vertex = plydata["vertex"]
    names = set(vertex.data.dtype.names or ())
    _require_fields(names, ["x", "y", "z", "level"])

    xyz = np.stack(
        (
            np.asarray(vertex["x"], dtype=np.float32),
            np.asarray(vertex["y"], dtype=np.float32),
            np.asarray(vertex["z"], dtype=np.float32),
        ),
        axis=1,
    )
    levels = np.asarray(vertex["level"], dtype=np.int32).reshape(-1)
    obj_info = _parse_obj_info(plydata.obj_info)
    attributes = _read_gaussian_attributes(vertex, names, max_sh_degree)
    xyz = _compute_effective_xyz(xyz, attributes)

    nodes = [
        GaussianNode(
            index=i,
            xyz=xyz[i],
            level=int(levels[i]),
            attributes={key: value[i] for key, value in attributes.items()},
        )
        for i in range(xyz.shape[0])
    ]

    bbox_min = xyz.min(axis=0)
    bbox_max = xyz.max(axis=0)
    _link_lod_octree(nodes, xyz, levels, fork=fork, strict_parent=strict_parent)

    lod_roots = [node for node in nodes if node.level == 0]
    virtual_roots = _build_virtual_roots(bbox_min, bbox_max, virtual_grid_size)
    for root in lod_roots:
        virtual_roots[_virtual_cell_index(root.xyz, bbox_min, bbox_max, virtual_grid_size)].add_child(root)

    return GaussianScheduleTree(
        ply_path=ply_path,
        nodes=nodes,
        lod_roots=lod_roots,
        virtual_roots=virtual_roots,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        obj_info=obj_info,
    )


def load_3dgs_lod_schedule_arrays(
    ply_path: str,
    virtual_grid_size: int = 4,
    fork: int = 2,
    max_sh_degree: int = 3,
    strict_parent: bool = False,
) -> ArrayGaussianScheduleTree:
    try:
        from plyfile import PlyData
    except ImportError as exc:
        raise ImportError("load_3dgs_lod_schedule_arrays requires the 'plyfile' package.") from exc

    plydata = PlyData.read(ply_path)
    vertex = plydata["vertex"]
    names = set(vertex.data.dtype.names or ())
    _require_fields(names, ["x", "y", "z", "level"])

    xyz = np.stack(
        (
            np.asarray(vertex["x"], dtype=np.float32),
            np.asarray(vertex["y"], dtype=np.float32),
            np.asarray(vertex["z"], dtype=np.float32),
        ),
        axis=1,
    )
    levels = np.asarray(vertex["level"], dtype=np.int32).reshape(-1)
    obj_info = _parse_obj_info(plydata.obj_info)
    bbox_min = xyz.min(axis=0)
    bbox_max = xyz.max(axis=0)
    attributes = _read_gaussian_attributes(vertex, names, max_sh_degree)
    xyz = _compute_effective_xyz(xyz, attributes)

    parent_array = np.full(xyz.shape[0], -1, dtype=np.int32)
    parent_child_counts = np.zeros(xyz.shape[0], dtype=np.int32)
    by_level: Dict[int, np.ndarray] = {}
    for level in np.unique(levels):
        by_level[int(level)] = np.flatnonzero(levels == level).astype(np.int32)

    level_indices = [by_level.get(level, np.zeros(0, dtype=np.int32)) for level in range(int(levels.max()) + 1)]
    max_children = fork ** 3
    init_pos, voxel_size, padding = _infer_octree_grid(xyz, {k: v.tolist() for k, v in by_level.items()}, fork)
    parent_maps: Dict[int, Dict[Tuple[int, int, int], int]] = {}
    for level, indices in by_level.items():
        cur_size = voxel_size / (float(fork) ** level)
        level_keys = _grid_keys(xyz[indices], init_pos, cur_size, padding)
        parent_maps[level] = {tuple(key.tolist()): int(idx) for key, idx in zip(level_keys, indices)}

    for child_level in sorted(level for level in by_level if level > 0):
        parent_level = child_level - 1
        child_indices = by_level[child_level]
        child_size = voxel_size / (float(fork) ** child_level)
        child_grids = _grid_keys(xyz[child_indices], init_pos, child_size, padding)
        parent_grids = np.floor_divide(child_grids, fork).astype(np.int64)
        parent_map = parent_maps.get(parent_level)
        misses: List[int] = []
        if parent_map is not None:
            parent_child_counts = np.zeros(xyz.shape[0], dtype=np.int32)
            for child_idx, parent_grid_arr in zip(child_indices, parent_grids):
                parent_idx = parent_map.get(tuple(parent_grid_arr.tolist()))
                if parent_idx is None:
                    misses.append(int(child_idx))
                    continue
                if parent_child_counts[parent_idx] >= max_children:
                    misses.append(int(child_idx))
                    continue
                parent_array[int(child_idx)] = int(parent_idx)
                parent_child_counts[parent_idx] += 1
        else:
            misses = child_indices.tolist()

        if misses:
            if strict_parent:
                raise ValueError(
                    f"Could not align {len(misses)} level {child_level} node(s) to level {parent_level} parents."
                )
            _link_specific_to_nearest_parent_array(
                parent_array,
                parent_child_counts,
                xyz,
                by_level[parent_level],
                np.asarray(misses, dtype=np.int32),
                max_children,
            )

    child_lists: List[List[int]] = [[] for _ in range(xyz.shape[0])]
    for child_idx, parent_idx in enumerate(parent_array):
        if parent_idx >= 0:
            child_lists[int(parent_idx)].append(int(child_idx))

    child_offsets = np.zeros(xyz.shape[0] + 1, dtype=np.int64)
    total_children = 0
    for i, lst in enumerate(child_lists):
        total_children += len(lst)
        child_offsets[i + 1] = total_children
    child_indices = np.empty(total_children, dtype=np.int32)
    cursor = 0
    for lst in child_lists:
        if lst:
            nxt = cursor + len(lst)
            child_indices[cursor:nxt] = np.asarray(lst, dtype=np.int32)
            cursor = nxt

    lod0_indices = np.flatnonzero(levels == 0).astype(np.int32)
    virtual_root_indices_list: List[int] = []
    virtual_root_offsets = np.zeros(virtual_grid_size ** 3 + 1, dtype=np.int64)
    virtual_root_bounds_min: List[np.ndarray] = []
    virtual_root_bounds_max: List[np.ndarray] = []
    virtual_root_centers: List[np.ndarray] = []
    virtual_children: List[List[int]] = [[] for _ in range(virtual_grid_size ** 3)]
    for root_idx in lod0_indices:
        cell = _virtual_cell_index(xyz[int(root_idx)], bbox_min, bbox_max, virtual_grid_size)
        virtual_children[cell].append(int(root_idx))

    cursor = 0
    extent = bbox_max - bbox_min
    extent = np.where(extent > 0, extent, 1.0)
    cell = extent / float(virtual_grid_size)
    for ix in range(virtual_grid_size):
        for iy in range(virtual_grid_size):
            for iz in range(virtual_grid_size):
                grid = np.array([ix, iy, iz], dtype=np.float32)
                bounds_min = bbox_min + cell * grid
                bounds_max = bounds_min + cell
                virtual_root_bounds_min.append(bounds_min)
                virtual_root_bounds_max.append(bounds_max)
                virtual_root_centers.append((bounds_min + bounds_max) * 0.5)
                virtual_root_indices_list.extend(virtual_children[cursor])
                cursor += 1
                virtual_root_offsets[cursor] = len(virtual_root_indices_list)

    return ArrayGaussianScheduleTree(
        ply_path=ply_path,
        xyz=xyz,
        levels=levels,
        parent_array=parent_array,
        child_offsets=child_offsets,
        child_indices=child_indices,
        lod0_indices=lod0_indices,
        virtual_root_offsets=virtual_root_offsets,
        virtual_root_indices=np.asarray(virtual_root_indices_list, dtype=np.int32),
        virtual_root_bounds_min=np.asarray(virtual_root_bounds_min, dtype=np.float32),
        virtual_root_bounds_max=np.asarray(virtual_root_bounds_max, dtype=np.float32),
        virtual_root_centers=np.asarray(virtual_root_centers, dtype=np.float32),
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        obj_info=obj_info,
        level_indices=level_indices,
    )


def select_splats_for_view(
    tree: GaussianScheduleTree,
    camera: CameraView,
    max_splats: int,
    screen_pixel_size: float = 1.0,
    virtual_node_limit: Optional[int] = None,
) -> SplatSelection:
    """
    Select a bandwidth-limited splat set for one camera view.

    The traversal starts from LOD0 roots attached to visible virtual nodes.
    A max-heap refines the frontier node with largest pixel_scale until the
    target screen_pixel_size or max_splats budget is reached.
    """
    if max_splats <= 0:
        return SplatSelection([], [], [], [], max_splats, "empty_budget")

    virtual_nodes = select_virtual_nodes(tree, camera, virtual_node_limit)
    roots: List[GaussianNode] = []
    for vnode in virtual_nodes:
        roots.extend(vnode.children)

    if not roots:
        return SplatSelection([], virtual_nodes, [], [], max_splats, "no_visible_virtual_nodes")

    roots = sorted(roots, key=lambda node: (-compute_pixel_scale(node, camera), node.index))
    if len(roots) > max_splats:
        return SplatSelection(
            splats=roots[:max_splats],
            virtual_nodes=virtual_nodes,
            output_splats=[],
            frontier_splats=roots[:max_splats],
            budget=max_splats,
            stopped_reason="budget_limit",
        )

    frontier_heap: List[Tuple[float, int, GaussianNode]] = []
    for root in roots:
        heapq.heappush(frontier_heap, (-compute_pixel_scale(root, camera), root.index, root))

    output: List[GaussianNode] = []
    stopped_reason = "queue_empty"
    while frontier_heap:
        top_scale = -frontier_heap[0][0]
        if top_scale < screen_pixel_size:
            stopped_reason = "pixel_scale_below_threshold"
            break

        _, _, node = heapq.heappop(frontier_heap)
        if not node.children:
            output.append(node)
            continue

        current_render_count = len(output) + len(frontier_heap) + 1
        refined_render_count = current_render_count - 1 + len(node.children)
        if refined_render_count > max_splats:
            heapq.heappush(frontier_heap, (-top_scale, node.index, node))
            stopped_reason = "budget_limit"
            break

        for child in node.children:
            heapq.heappush(frontier_heap, (-compute_pixel_scale(child, camera), child.index, child))

    frontier = [item[2] for item in sorted(frontier_heap, key=lambda item: (item[0], item[1]))]
    splats = output + frontier
    if len(splats) > max_splats:
        splats = splats[:max_splats]
        stopped_reason = "budget_limit"

    return SplatSelection(
        splats=splats,
        virtual_nodes=virtual_nodes,
        output_splats=output,
        frontier_splats=frontier,
        budget=max_splats,
        stopped_reason=stopped_reason,
    )


def select_virtual_nodes(
    tree: GaussianScheduleTree,
    camera: CameraView,
    virtual_node_limit: Optional[int] = None,
) -> List[VirtualNode]:
    scored: List[Tuple[float, int, VirtualNode]] = []
    for vnode in tree.virtual_roots:
        if not vnode.children:
            continue
        score = compute_virtual_node_score(vnode, camera)
        if score <= 0:
            continue
        scored.append((score, vnode.index, vnode))

    scored.sort(key=lambda item: (-item[0], item[1]))
    if virtual_node_limit is not None:
        scored = scored[:max(virtual_node_limit, 0)]
    return [item[2] for item in scored]


def compute_virtual_node_score(vnode: VirtualNode, camera: CameraView) -> float:
    radius = float(np.linalg.norm(vnode.bounds_max - vnode.bounds_min) * 0.5)
    view_pos = _transform_point(camera.world_to_camera, vnode.center)
    factor = _frustum_foveation_factor(view_pos, camera, radius)
    if factor <= 0:
        return 0.0
    dist = max(float(np.linalg.norm(view_pos)), 1e-6)
    focal = _focal_pixels(camera)
    return factor * (2.0 * radius) * focal / dist


def compute_pixel_scale(node: GaussianNode, camera: CameraView) -> float:
    size = _node_object_space_size(node)
    view_pos = _transform_point(camera.world_to_camera, node.xyz)
    factor = _frustum_foveation_factor(view_pos, camera, size * 0.5)
    if factor <= 0:
        return 0.0

    dist = max(float(np.linalg.norm(view_pos)), 1e-6)
    focal = _focal_pixels(camera)
    return factor * size * focal / dist


def _node_object_space_size(node: GaussianNode) -> float:
    scale = node.attributes.get("scale")
    if scale is not None and np.size(scale) > 0:
        scale_arr = np.asarray(scale, dtype=np.float32).reshape(-1)
        scale_arr = np.exp(scale_arr)
        return float(2.0 * np.max(scale_arr[: min(3, scale_arr.shape[0])]))

    if node.children:
        child_dist = [np.linalg.norm(child.xyz - node.xyz) for child in node.children]
        positive = [dist for dist in child_dist if dist > 0]
        if positive:
            return float(2.0 * max(positive))
    return 1e-3


def _transform_point(matrix: np.ndarray, point: np.ndarray) -> np.ndarray:
    p = np.ones(4, dtype=np.float32)
    p[:3] = point
    return (np.asarray(matrix, dtype=np.float32) @ p)[:3]


def _focal_pixels(camera: CameraView) -> float:
    return float(camera.image_height) / max(2.0 * math.tan(camera.fov_y * 0.5), 1e-6)


def _frustum_foveation_factor(view_pos: np.ndarray, camera: CameraView, radius: float) -> float:
    z = float(view_pos[2])
    abs_z = max(abs(z), 1e-6)
    tan_x = math.tan(camera.fov_x * 0.5)
    tan_y = math.tan(camera.fov_y * 0.5)
    inside_x = abs(float(view_pos[0])) <= abs_z * tan_x + radius
    inside_y = abs(float(view_pos[1])) <= abs_z * tan_y + radius
    inside_front = z > -radius

    factor = 1.0
    if not (inside_x and inside_y and inside_front):
        factor *= max(float(camera.outside_foveate), 0.0)
    if z < 0:
        factor *= max(float(camera.behind_foveate), 0.0)
    return factor


def _require_fields(names: Iterable[str], required: Iterable[str]) -> None:
    missing = [name for name in required if name not in names]
    if missing:
        raise ValueError(f"PLY vertex is missing required field(s): {', '.join(missing)}")


def _parse_obj_info(infos: Iterable[str]) -> Dict[str, float]:
    parsed: Dict[str, float] = {}
    for info in infos:
        parts = info.split()
        if len(parts) != 2:
            continue
        try:
            parsed[parts[0]] = float(parts[1])
        except ValueError:
            continue
    return parsed


def _read_gaussian_attributes(vertex: Any, names: set, max_sh_degree: int) -> Dict[str, np.ndarray]:
    attrs: Dict[str, np.ndarray] = {}
    optional_scalars = ["extra_level", "opacity"]
    for name in optional_scalars:
        if name in names:
            attrs[name] = np.asarray(vertex[name], dtype=np.float32).reshape(-1, 1)

    for prefix in ["f_offset_", "f_dc_", "f_rest_", "scale_", "rot_"]:
        fields = _sorted_prefixed_fields(names, prefix)
        if fields:
            attrs[prefix.rstrip("_")] = _stack_fields(vertex, fields)

    if "f_rest" in attrs:
        expected = 3 * (max_sh_degree + 1) ** 2 - 3
        if attrs["f_rest"].shape[1] != expected:
            raise ValueError(
                f"Expected {expected} f_rest fields for SH degree {max_sh_degree}, "
                f"got {attrs['f_rest'].shape[1]}."
            )
    return attrs


def _sorted_prefixed_fields(names: set, prefix: str) -> List[str]:
    fields = [name for name in names if name.startswith(prefix)]
    return sorted(fields, key=lambda name: int(name.split("_")[-1]))


def _stack_fields(vertex: Any, fields: List[str]) -> np.ndarray:
    return np.stack([np.asarray(vertex[field], dtype=np.float32) for field in fields], axis=1)


def _compute_effective_xyz(xyz: np.ndarray, attributes: Dict[str, np.ndarray]) -> np.ndarray:
    offsets = attributes.get("f_offset")
    scales = attributes.get("scale")
    if offsets is None or scales is None:
        return xyz

    offsets = np.asarray(offsets, dtype=np.float32)
    scales = np.asarray(scales, dtype=np.float32)
    if offsets.ndim != 2 or offsets.shape[0] != xyz.shape[0]:
        return xyz
    if scales.ndim != 2 or scales.shape[0] != xyz.shape[0]:
        return xyz
    if offsets.shape[1] % 3 != 0 or scales.shape[1] < 3:
        return xyz

    offset_xyz = offsets.reshape(offsets.shape[0], 3, -1)
    spatial_scale = np.exp(scales[:, :3]).astype(np.float32)[:, :, None]
    mean_offset = (offset_xyz * spatial_scale).mean(axis=2)
    return xyz + mean_offset


def _link_lod_octree(
    nodes: List[GaussianNode],
    xyz: np.ndarray,
    levels: np.ndarray,
    fork: int,
    strict_parent: bool,
) -> None:
    by_level: Dict[int, List[int]] = {}
    max_children = fork ** 3
    for idx, level in enumerate(levels):
        by_level.setdefault(int(level), []).append(idx)

    level0 = by_level.get(0, [])
    if not level0:
        raise ValueError("Cannot build LOD trees because the PLY contains no level 0 Gaussians.")

    init_pos, voxel_size, padding = _infer_octree_grid(xyz, by_level, fork)
    parent_maps: Dict[int, Dict[Tuple[int, int, int], int]] = {}
    for level, indices in by_level.items():
        cur_size = voxel_size / (float(fork) ** level)
        level_indices = np.asarray(indices, dtype=np.int64)
        level_keys = _grid_keys(xyz[level_indices], init_pos, cur_size, padding)
        parent_maps[level] = {
            tuple(key.tolist()): int(idx)
            for key, idx in zip(level_keys, level_indices)
        }

    for child_level in sorted(level for level in by_level if level > 0):
        parent_level = child_level - 1
        if parent_level not in parent_maps:
            if strict_parent:
                raise ValueError(f"Missing parent LOD level {parent_level} for child level {child_level}.")
            _link_to_nearest_parent(nodes, xyz, by_level, child_level, max_children)
            continue

        child_size = voxel_size / (float(fork) ** child_level)
        parent_map = parent_maps[parent_level]
        misses: List[int] = []
        child_indices = np.asarray(by_level[child_level], dtype=np.int64)
        child_grids = _grid_keys(xyz[child_indices], init_pos, child_size, padding)
        parent_grids = np.floor_divide(child_grids, fork).astype(np.int64)
        for child_idx, parent_grid_arr in zip(child_indices, parent_grids):
            parent_grid = tuple(parent_grid_arr.tolist())
            parent_idx = parent_map.get(parent_grid)
            if parent_idx is None:
                misses.append(int(child_idx))
                continue
            if len(nodes[parent_idx].children) >= max_children:
                misses.append(int(child_idx))
                continue
            nodes[parent_idx].add_child(nodes[int(child_idx)])

        if misses:
            if strict_parent:
                raise ValueError(
                    f"Could not align {len(misses)} level {child_level} node(s) to level {parent_level} parents."
                )
            _link_specific_to_nearest_parent(nodes, xyz, by_level[parent_level], misses, max_children)


def _infer_octree_grid(
    xyz: np.ndarray,
    by_level: Dict[int, List[int]],
    fork: int,
) -> Tuple[np.ndarray, float, float]:
    bbox_min = xyz.min(axis=0)
    bbox_max = xyz.max(axis=0)
    extent = float(np.max(bbox_max - bbox_min))
    level0_count = max(len(by_level.get(0, [])), 1)
    max_level = max(by_level)
    voxel_size = extent / max(round(level0_count ** (1.0 / 3.0)), 1)
    if voxel_size <= 0:
        voxel_size = 1.0
    init_pos = bbox_min.copy()
    padding = 0.0

    finest_indices = by_level.get(max_level, [])
    if len(finest_indices) > 1:
        nearest_step = _estimate_nearest_step(xyz[finest_indices])
        if nearest_step > 0:
            voxel_size = nearest_step * (float(fork) ** max_level)
    return init_pos, float(voxel_size), padding


def _estimate_nearest_step(points: np.ndarray) -> float:
    unique_steps: List[float] = []
    for axis in range(3):
        values = np.unique(np.round(points[:, axis], 7))
        if values.shape[0] < 2:
            continue
        diffs = np.diff(np.sort(values))
        diffs = diffs[diffs > 1e-7]
        if diffs.size:
            unique_steps.append(float(np.min(diffs)))
    return min(unique_steps) if unique_steps else 0.0


def _grid_key(point: np.ndarray, init_pos: np.ndarray, size: float, padding: float) -> Tuple[int, int, int]:
    grid = np.rint((point - init_pos) / size - padding).astype(np.int64)
    return tuple(grid.tolist())


def _grid_keys(points: np.ndarray, init_pos: np.ndarray, size: float, padding: float) -> np.ndarray:
    return np.rint((points - init_pos) / size - padding).astype(np.int64)


def _link_to_nearest_parent(
    nodes: List[GaussianNode],
    xyz: np.ndarray,
    by_level: Dict[int, List[int]],
    child_level: int,
    max_children: int,
) -> None:
    parent_level = max(level for level in by_level if level < child_level)
    _link_specific_to_nearest_parent(nodes, xyz, by_level[parent_level], by_level[child_level], max_children)


def _link_specific_to_nearest_parent(
    nodes: List[GaussianNode],
    xyz: np.ndarray,
    parent_indices: List[int],
    child_indices: List[int],
    max_children: int,
) -> None:
    if not parent_indices or not child_indices:
        return

    parent_indices_arr = np.asarray(parent_indices, dtype=np.int64)
    child_indices_arr = np.asarray(child_indices, dtype=np.int64)
    capacity = np.asarray(
        [max_children - len(nodes[int(parent_idx)].children) for parent_idx in parent_indices_arr],
        dtype=np.int32,
    )
    if np.all(capacity <= 0):
        return

    parent_tree = cKDTree(xyz[parent_indices_arr])
    query_k = min(max(8, max_children * 4), parent_indices_arr.shape[0])
    _, nearest = parent_tree.query(xyz[child_indices_arr], k=query_k)
    nearest = np.asarray(nearest)
    if nearest.ndim == 1:
        nearest = nearest[:, None]

    unlinked: List[int] = []
    for child_idx, candidates in zip(child_indices_arr, nearest):
        linked = False
        for local_parent_idx in candidates:
            local_parent_idx = int(local_parent_idx)
            if capacity[local_parent_idx] <= 0:
                continue
            parent_idx = int(parent_indices_arr[local_parent_idx])
            nodes[parent_idx].add_child(nodes[int(child_idx)])
            capacity[local_parent_idx] -= 1
            linked = True
            break
        if not linked:
            unlinked.append(int(child_idx))

    if unlinked and np.any(capacity > 0):
        available = np.flatnonzero(capacity > 0)
        for child_idx in unlinked:
            distances = np.sum((xyz[parent_indices_arr[available]] - xyz[child_idx]) ** 2, axis=1)
            for available_pos in np.argsort(distances):
                local_parent_idx = int(available[int(available_pos)])
                if capacity[local_parent_idx] <= 0:
                    continue
                parent_idx = int(parent_indices_arr[local_parent_idx])
                nodes[parent_idx].add_child(nodes[child_idx])
                capacity[local_parent_idx] -= 1
                if capacity[local_parent_idx] <= 0:
                    available = np.flatnonzero(capacity > 0)
                break


def _link_specific_to_nearest_parent_array(
    parent_array: np.ndarray,
    parent_child_counts: np.ndarray,
    xyz: np.ndarray,
    parent_indices: np.ndarray,
    child_indices: np.ndarray,
    max_children: int,
) -> None:
    if parent_indices.size == 0 or child_indices.size == 0:
        return

    parent_tree = cKDTree(xyz[parent_indices])
    query_k = min(max(8, max_children * 4), parent_indices.shape[0])
    _, nearest = parent_tree.query(xyz[child_indices], k=query_k)
    nearest = np.asarray(nearest)
    if nearest.ndim == 1:
        nearest = nearest[:, None]

    capacity = max_children - parent_child_counts[parent_indices]

    for child_idx, candidates in zip(child_indices, nearest):
        for local_parent_idx in candidates:
            local_parent_idx = int(local_parent_idx)
            if capacity[local_parent_idx] <= 0:
                continue
            parent_idx = int(parent_indices[local_parent_idx])
            parent_array[int(child_idx)] = parent_idx
            parent_child_counts[parent_idx] += 1
            capacity[local_parent_idx] -= 1
            break


def _build_virtual_roots(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    grid_size: int,
) -> List[VirtualNode]:
    if grid_size <= 0:
        raise ValueError("virtual_grid_size must be positive.")

    extent = bbox_max - bbox_min
    extent = np.where(extent > 0, extent, 1.0)
    cell = extent / float(grid_size)
    roots: List[VirtualNode] = []
    for ix in range(grid_size):
        for iy in range(grid_size):
            for iz in range(grid_size):
                grid = (ix, iy, iz)
                bounds_min = bbox_min + cell * np.asarray(grid, dtype=np.float32)
                bounds_max = bounds_min + cell
                roots.append(
                    VirtualNode(
                        index=len(roots),
                        grid_index=grid,
                        bounds_min=bounds_min,
                        bounds_max=bounds_max,
                        center=(bounds_min + bounds_max) * 0.5,
                    )
                )
    return roots


def _virtual_cell_index(point: np.ndarray, bbox_min: np.ndarray, bbox_max: np.ndarray, grid_size: int) -> int:
    extent = bbox_max - bbox_min
    extent = np.where(extent > 0, extent, 1.0)
    coord = np.floor((point - bbox_min) / extent * grid_size).astype(np.int64)
    coord = np.clip(coord, 0, grid_size - 1)
    return int(coord[0] * grid_size * grid_size + coord[1] * grid_size + coord[2])
