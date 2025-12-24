import os
import json
import numpy as np
import bpy

from bpyrenderer.camera import add_camera
from bpyrenderer.engine import init_render_engine
from bpyrenderer.environment import set_background_color, set_env_map
from bpyrenderer.importer import load_file, load_armature
from bpyrenderer.render_output import (
    enable_color_output,
    enable_albedo_output,
    enable_depth_output,
    enable_normals_output,
)
from bpyrenderer import SceneManager
from bpyrenderer.camera.layout import get_camera_positions_on_sphere_zip, get_camera_positions_on_sphere
from bpyrenderer.utils import convert_normal_to_webp

def setup_studio_lights(energy_multiplier=1.0):
    """Add a simple 3-point lighting setup to the scene."""
    # Key Light (Strongest, Main light)
    bpy.ops.object.light_add(type='AREA', radius=1, location=(2, -2, 3))
    key_light = bpy.context.active_object
    key_light.data.energy = 500 * energy_multiplier
    key_light.data.color = (1.0, 0.95, 0.9)  # Slightly warm
    
    # Fill Light (Softer, fills shadows)
    bpy.ops.object.light_add(type='AREA', radius=2, location=(-2, -1, 2))
    fill_light = bpy.context.active_object
    fill_light.data.energy = 200 * energy_multiplier
    fill_light.data.color = (0.9, 0.95, 1.0)  # Slightly cool
    
    # Back/Rim Light (Highlights edges)
    bpy.ops.object.light_add(type='AREA', radius=1, location=(0, 2, 3))
    rim_light = bpy.context.active_object
    rim_light.data.energy = 400 * energy_multiplier
    rim_light.data.color = (1.0, 1.0, 1.0)

def render_6ortho(input_path, output_dir):
    # 1. Init engine and scene manager
    init_render_engine("CYCLES")
    scene_manager = SceneManager()
    scene_manager.clear(reset_keyframes=True)

    # 2. Import models
    load_file(input_path)

    # Others. smooth objects and normalize scene
    scene_manager.smooth()
    scene_manager.clear_normal_map()
    scene_manager.set_material_transparency(False)
    scene_manager.set_materials_opaque()  # !!! Important for render normal but may cause render error !!!
    scene_manager.normalize_scene(1.0)

    # 3. Set environment and lights
    # Use low ambient light + studio lights for better shading/specular highlights
    set_env_map("/home/wangxinxing/code/bpy-renderer/assets/env_textures/brown_photostudio_02_1k.exr")
    # set_background_color([0.2, 0.2, 0.2, 1.0])
    # setup_studio_lights()

    # 4. Prepare cameras
    cam_pos, cam_mats, elevations, azimuths = get_camera_positions_on_sphere_zip(
        center=(0, 0, 0),
        radius=1.5,
        elevations=[0, 0, 0, 0, 89.99, -89.99],
        azimuths=[x - 90 for x in [0, 90, 180, 270, 180, 180]]  # forward issue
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
    enable_normals_output(output_dir)
    scene_manager.render()

    # Optional. convert normal (.exr) into .webp
    for file in os.listdir(output_dir):
        if file.startswith("normal_") and file.endswith(".exr"):
            filepath = os.path.join(output_dir, file)
            render_filepath = filepath.replace("normal_", "render_").replace(
                ".exr", ".webp"
            )
            convert_normal_to_webp(
                filepath,
                filepath.replace(".exr", ".webp"),
                render_filepath,
            )
            os.remove(filepath)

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
    args = parser.parse_args()
    input_path = args.input_path
    output_dir = args.output_dir

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(input_path), input_path.split("/")[-1].split(".")[0])
    os.makedirs(output_dir, exist_ok=True)

    render_6ortho(input_path, output_dir)


if __name__ == "__main__":
    main()