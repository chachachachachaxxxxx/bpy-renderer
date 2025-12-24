"""
Render each 3D model from 20 randomly sampled viewpoints for diffusion training.

Spec:
- 20 views
- elevation: [-15°, 30°]
- azimuth:   [-75°, 75°]
- projection: randomly ORTHO or PERSP
  - if PERSP: focal length (lens) uniformly sampled in [35mm, 100mm]
"""

import os
import json
import numpy as np
import bpy
from typing import Optional

from bpyrenderer.camera import add_camera
from bpyrenderer.engine import init_render_engine
from bpyrenderer.environment import set_env_map
from bpyrenderer.importer import load_file
from bpyrenderer.render_output import enable_color_output
from bpyrenderer import SceneManager
from bpyrenderer.camera.layout import get_camera_positions_on_sphere_zip


DEFAULT_ENV_MAP = "/home/wangxinxing/code/bpy-renderer/assets/env_textures/brown_photostudio_02_1k.exr"


def _ensure_object_in_view(scene_manager: SceneManager, camera_obj, margin: float = 1.05):
    """
    Ensure the whole object is inside the camera view.

    - PERSP: move camera along its view ray according to lens(FOV), using bbox bounding-sphere fit.
    - ORTHO: enlarge ortho_scale to cover bbox.
    """
    bbox_min, bbox_max = scene_manager.get_scene_bbox()
    center = (bbox_min + bbox_max) / 2
    extents = bbox_max - bbox_min

    # Add a small safety margin
    margin = float(margin)
    if margin < 1.0:
        margin = 1.0

    if camera_obj.data.type == "ORTHO":
        # ortho_scale is the width of the camera view in world units
        max_dim = float(max(extents.x, extents.y, extents.z))
        camera_obj.data.ortho_scale = max_dim * margin
        camera_obj.data.clip_end = max(camera_obj.data.clip_end, 1000.0)
        bpy.context.view_layer.update()
        return

    if camera_obj.data.type != "PERSP":
        return

    # Bounding sphere radius (covers all orientations)
    radius = float(extents.length) * 0.5
    if radius <= 0:
        return

    # Use the tighter FOV to fit both x/y
    angle = float(min(camera_obj.data.angle_x, camera_obj.data.angle_y))
    if angle <= 1e-6:
        return

    # Distance to fit a sphere of radius r within half-angle
    dist = (radius / np.tan(0.5 * angle)) * margin

    direction = camera_obj.location - center
    if direction.length < 1e-8:
        # fallback: camera local +Z axis in world; center->camera aligns with it for look-at-center setup
        direction = camera_obj.matrix_world.col[2].xyz
    direction.normalize()

    camera_obj.location = center + direction * dist
    camera_obj.data.clip_end = max(camera_obj.data.clip_end, dist + radius + 1.0)
    bpy.context.view_layer.update()


def render_20views(
    input_path: str,
    output_dir: str,
    num_views: int = 20,
    seed: Optional[int] = None,
    image_size: int = 1024,
):
    init_render_engine("CYCLES")
    scene_manager = SceneManager()
    scene_manager.clear(reset_keyframes=True)

    load_file(input_path)
    scene_manager.smooth()
    scene_manager.clear_normal_map()
    scene_manager.set_material_transparency(False)
    scene_manager.set_materials_opaque()
    scene_manager.normalize_scene(1.0, range_type="SPHERE")

    # Optional env map (only if exists)
    if DEFAULT_ENV_MAP and os.path.exists(DEFAULT_ENV_MAP):
        set_env_map(DEFAULT_ENV_MAP)

    rng = np.random.default_rng(seed)
    elevations_deg = rng.uniform(-60.0, 60.0, size=(num_views,)).tolist()
    azimuths_deg = rng.uniform(-75.0, 75.0, size=(num_views,)).tolist()

    cam_pos, cam_mats, elevations, azimuths = get_camera_positions_on_sphere_zip(
        center=(0, 0, 0),
        radius=1.5,
        elevations=elevations_deg,
        azimuths=azimuths_deg,
    )

    cameras = []
    for i, camera_mat in enumerate(cam_mats):
        camera = add_camera(camera_mat, "ORTHO", add_frame=i < len(cam_mats) - 1)
        cameras.append(camera)

    # 5. Set render outputs
    width, height = 1024, 1024
    enable_color_output(
        width,
        height,
        output_dir,
        file_format="WEBP",
        mode="IMAGE",
        film_transparent=True,
    )
    # enable_depth_output(output_dir)
    scene_manager.render()


    # Optional. save metadata
    meta_info = {"width": width, "height": height, "locations": []}
    for i in range(len(cam_pos)):
        index = "{0:04d}".format(i)
        meta_info["locations"].append(
            {
                "index": index,
                "projection_type": cameras[i].data.type,
                "ortho_scale": cameras[i].data.ortho_scale,
                "camera_angle_x": cameras[i].data.angle_x,
                "elevation": elevations[i],
                "azimuth": azimuths[i],
                "transform_matrix": cam_mats[i].tolist(),
            }
        )
    with open(os.path.join(output_dir, "meta.json"), "w") as f:
        json.dump(meta_info, f, indent=4)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_views", type=int, default=20)
    args = parser.parse_args()

    input_path = args.input_path
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = os.path.join(
            os.path.dirname(input_path),
            os.path.splitext(os.path.basename(input_path))[0],
        )

    render_20views(
        input_path=input_path,
        output_dir=output_dir,
        num_views=args.num_views,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()


