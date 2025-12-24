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
    scene_manager.normalize_scene(1.0)

    # Optional env map (only if exists)
    if DEFAULT_ENV_MAP and os.path.exists(DEFAULT_ENV_MAP):
        set_env_map(DEFAULT_ENV_MAP)

    rng = np.random.default_rng(seed)
    elevations_deg = rng.uniform(-15.0, 30.0, size=(num_views,)).tolist()
    azimuths_deg = rng.uniform(-75.0, 75.0, size=(num_views,)).tolist()

    cam_pos, cam_mats, elevations_rad, azimuths_rad = get_camera_positions_on_sphere_zip(
        center=(0, 0, 0),
        radius=1.5,
        elevations=elevations_deg,
        azimuths=azimuths_deg,
    )

    per_view_meta = []
    for i, cam_mat in enumerate(cam_mats):
        frame = bpy.context.scene.frame_end

        is_persp = bool(rng.random() < 0.5)
        if is_persp:
            cam_type = "PERSP"
            lens = float(rng.uniform(35.0, 100.0))
            ortho_scale = 1.1
        else:
            cam_type = "ORTHO"
            lens = 35.0
            ortho_scale = 1.1

        camera = add_camera(
            cam_mat,
            cam_type,
            camera_sensor_width=32,
            camera_lens=lens,
            ortho_scale=ortho_scale,
            add_frame=i < (num_views - 1),
        )

        # Adjust distance/ortho_scale (depends on focal length for PERSP) to keep whole object in view
        _ensure_object_in_view(scene_manager, camera, margin=1.05)

        # Key params on this frame
        camera.keyframe_insert(data_path="location", frame=frame)
        camera.keyframe_insert(data_path="rotation_euler", frame=frame)
        if camera.data.type == "ORTHO":
            camera.data.keyframe_insert(data_path="ortho_scale", frame=frame)
        elif camera.data.type == "PERSP":
            camera.data.keyframe_insert(data_path="lens", frame=frame)

        mat_world = np.array(camera.matrix_world, dtype=np.float32).tolist()
        per_view_meta.append(
            {
                "index": f"{i:04d}",
                "frame": int(frame),
                "projection_type": camera.data.type,
                "sensor_width_mm": float(camera.data.sensor_width),
                "lens_mm": float(getattr(camera.data, "lens", 0.0)) if camera.data.type == "PERSP" else None,
                "ortho_scale": float(getattr(camera.data, "ortho_scale", 0.0)) if camera.data.type == "ORTHO" else None,
                "elevation_deg": float(elevations_deg[i]),
                "azimuth_deg": float(azimuths_deg[i]),
                "elevation_rad": float(elevations_rad[i]),
                "azimuth_rad": float(azimuths_rad[i]),
                "camera_distance": float(camera.location.length),
                "transform_matrix": mat_world,
            }
        )

    os.makedirs(output_dir, exist_ok=True)
    enable_color_output(
        image_size,
        image_size,
        output_dir,
        file_format="WEBP",
        mode="IMAGE",
        film_transparent=True,
    )
    scene_manager.render()

    meta_info = {
        "width": int(image_size),
        "height": int(image_size),
        "num_views": int(num_views),
        "locations": per_view_meta,
    }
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


