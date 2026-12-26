"""Automated Blender 5.3+ / MPFB2 generator for ANDY's Indonesian Batik 3D avatar.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender --background \
        --python src/openjarvis/stive/blender_avatar.py -- \
        --out-glb ~/.openjarvis/avatars/andy.glb \
        --out-blend ~/.openjarvis/avatars/andy_mpfb2.blend \
        --preview-dir ~/.openjarvis/avatars \
        --batik-source ~/.openjarvis/avatars/andy_portrait.jpg

Builds an adult Indonesian male character using MPFB2 assets with:
- Warm sawo matang skin tone & darkened scalp hairline
- Dark brown glossy eyes
- Thick dark Indonesian eyebrows (mindfront_eyebrows_05) & natural eyelashes
- Short swept jet-black male hair (short04)
- Teeth & tongue for clean speech rendering
- Navy-gold Indonesian Batik collared shirt (seamless tile from portrait)
- Dark charcoal tailored trousers
- Mixamo rig (Head/Neck/Spine1/Spine renamed for ANDY's viewer while leaving
  mixamorig:LeftArm / mixamorig:RightArm prefixed to keep the natural A-pose)
- 15 Oculus visemes + 19 ARKit face units (deltas transferred to brows & lashes)
- Packed .blend file + glTF 2.0 .glb export + EEVEE preview renders
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.locationservice import LocationService
from bl_ext.user_default.mpfb.services.targetservice import TargetService

ARKIT_FACE_UNITS = [
    "jawOpen",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
    "cheekSquintLeft",
    "cheekSquintRight",
    "mouthFunnel",
    "mouthPucker",
    "mouthClose",
    "mouthFrownLeft",
    "mouthFrownRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
]

OCULUS_VISEMES = [
    "viseme_sil",
    "viseme_PP",
    "viseme_FF",
    "viseme_TH",
    "viseme_DD",
    "viseme_kk",
    "viseme_CH",
    "viseme_SS",
    "viseme_nn",
    "viseme_RR",
    "viseme_aa",
    "viseme_E",
    "viseme_I",
    "viseme_O",
    "viseme_U",
]

# ONLY rename head/neck/spine bones for ANDY's viewer camera framing & idle motion.
# Keep mixamorig:LeftArm / mixamorig:RightArm prefixed so index.html does NOT apply
# its extra T-pose arm-down rotation onto MPFB2's already-relaxed A-pose rig.
BONE_RENAMES = {
    "mixamorig:Head": "Head",
    "mixamorig:Neck": "Neck",
    "mixamorig:Spine1": "Spine1",
    "mixamorig:Spine": "Spine",
}


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Build ANDY MPFB2 3D avatar")
    home = Path.home()
    default_red_sheet = home / ".openjarvis/avatars/batik_red_model_sheet.jpg"
    default_portrait = home / ".openjarvis/avatars/andy_portrait.jpg"
    default_batik_src = str(default_red_sheet if default_red_sheet.is_file() else default_portrait)
    parser.add_argument(
        "--out-glb",
        default=str(home / ".openjarvis/avatars/andy.glb"),
        help="Output GLB path",
    )
    parser.add_argument(
        "--out-blend",
        default=str(home / ".openjarvis/avatars/andy_mpfb2.blend"),
        help="Output editable .blend path",
    )
    parser.add_argument(
        "--preview-dir",
        default=str(home / ".openjarvis/avatars"),
        help="Directory for rendered preview PNGs",
    )
    parser.add_argument(
        "--batik-source",
        default=default_batik_src,
        help="Model sheet or portrait image containing the Indonesian Batik shirt pattern",
    )
    parser.add_argument(
        "--batik-crop",
        default="",
        help="Optional normalized crop box 'x0,y0,x1,y1' (0..1) inside --batik-source",
    )
    parser.add_argument(
        "--batik-tile-out",
        default="",
        help="Optional explicit path for generated seamless Batik tile PNG",
    )
    parser.add_argument(
        "--short-sleeve",
        dest="short_sleeve",
        action="store_true",
        default=True,
        help="Trim button-down shirt to short sleeves (default: True)",
    )
    parser.add_argument(
        "--long-sleeve",
        dest="short_sleeve",
        action="store_false",
        help="Keep original long sleeves on the shirt",
    )
    parser.add_argument(
        "--facial-hair",
        dest="facial_hair",
        action="store_true",
        default=True,
        help="Paint subtle mustache & chin stubble onto skin texture (default: True)",
    )
    parser.add_argument(
        "--no-facial-hair",
        dest="facial_hair",
        action="store_false",
        help="Keep face clean-shaven",
    )
    parser.add_argument(
        "--add-sneakers",
        dest="add_sneakers",
        action="store_true",
        default=True,
        help="Equip black sneakers with white soles (default: True)",
    )
    parser.add_argument(
        "--no-sneakers",
        dest="add_sneakers",
        action="store_false",
        help="Do not equip sneakers",
    )
    parser.add_argument(
        "--skip-preview",
        action="store_true",
        help="Skip rendering preview PNGs",
    )
    parser.add_argument(
        "--render-samples",
        type=int,
        default=16,
        help="EEVEE TAA render samples for preview",
    )
    return parser.parse_args(argv)


def _load_rgba_array(path: str) -> np.ndarray:
    """Load image via Blender into a top-to-bottom float32 RGBA array [0, 1]."""
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size[0], img.size[1]
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    arr = arr.reshape((h, w, 4))
    # Blender image pixels start bottom-left; flip to top-down for intuitive cropping
    return np.flipud(arr).copy()


def _save_rgba_png(arr_topdown: np.ndarray, out_path: str) -> str:
    """Save a top-to-bottom float32 RGBA array [0, 1] as a PNG file via Blender."""
    h, w, c = arr_topdown.shape
    assert c == 4, f"Expected 4 channels, got {c}"
    arr_bl = np.flipud(np.clip(arr_topdown, 0.0, 1.0)).astype(np.float32)
    img = bpy.data.images.new(name=Path(out_path).name, width=w, height=h, alpha=True)
    img.pixels.foreach_set(arr_bl.ravel())
    img.filepath_raw = out_path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return out_path


def _resize_nn_or_bilinear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Simple vectorized bilinear resize for float32 HxWxC arrays (no PIL/cv2 needed)."""
    h, w, c = arr.shape
    if h == out_h and w == out_w:
        return arr.copy()
    ys = np.linspace(0, h - 1, out_h, dtype=np.float32)
    xs = np.linspace(0, w - 1, out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    top = arr[y0][:, x0] * (1.0 - wx) + arr[y0][:, x1] * wx
    bot = arr[y1][:, x0] * (1.0 - wx) + arr[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def build_seamless_batik_tile(
    portrait_path: str,
    out_path: str,
    size: int = 1024,
    crop_box: tuple[float, float, float, float] | None = None,
) -> str:
    """Crop pure Batik fabric from a model sheet or portrait and create a seamless tile."""
    if not os.path.exists(portrait_path):
        raise FileNotFoundError(f"Batik source not found: {portrait_path}")
    arr = _load_rgba_array(portrait_path)
    h, w, _ = arr.shape
    if crop_box is not None:
        cx0, cy0, cx1, cy1 = crop_box
    elif (w / float(max(h, 1))) > 1.4:
        # Wide character model sheet: grab clean flat Batik Modern Red from BACK VIEW
        cx0, cy0, cx1, cy1 = 0.658, 0.355, 0.720, 0.545
    else:
        # Portrait image: avoid center shirt placket and outer sleeve edges
        cx0, cy0, cx1, cy1 = 0.60, 0.77, 0.84, 0.98
    y0, y1 = int(h * cy0), int(h * cy1)
    x0, x1 = int(w * cx0), int(w * cx1)
    crop = arr[y0:y1, x0:x1, :]
    half = size // 2
    q = _resize_nn_or_bilinear(crop, half, half)
    # 2x2 mirror tile guarantees seamless wrap on both U and V
    top = np.concatenate([q, q[:, ::-1, :]], axis=1)
    bot = np.concatenate([q[::-1, :, :], q[::-1, ::-1, :]], axis=1)
    tile = np.concatenate([top, bot], axis=0)
    # Mild richness boost for crisp red & silver readability under studio lighting
    rgb = tile[:, :, :3]
    tile[:, :, :3] = np.clip(np.power(np.clip(rgb, 0.0, 1.0), 0.95) * 1.05, 0.0, 1.0)
    tile[:, :, 3] = 1.0
    _save_rgba_png(tile, out_path)
    print(f"[BATIK] Built seamless tile from ({cx0:.3f},{cy0:.3f})-({cx1:.3f},{cy1:.3f}) -> {out_path}")
    return out_path


def _paint_facial_hair_uv(rgb: np.ndarray, xn: np.ndarray, yn: np.ndarray) -> np.ndarray:
    """Blend a neat thin Indonesian mustache, tiny soul patch, and soft chin stubble
    directly onto MakeHuman's young_asian_male face UV coordinates (verified against
    mouth_uv_zoom.png: face center y=0.520, nostrils x~0.878, lips x~0.896..0.927).
    """
    h, w, _ = rgb.shape
    rng = np.random.default_rng(42)
    fine_noise = rng.uniform(0.55, 1.0, size=(h, w)).astype(np.float32)
    # Slight directional hair-strand grain horizontally along face X/Y
    strand_noise = 0.5 * fine_noise + 0.5 * np.roll(fine_noise, 1, axis=0)

    dy = yn - 0.520
    ady = np.abs(dy)

    # 1. Neat thin arched mustache right above the upper lip (stays clear of nostrils & lips)
    must_span = np.clip(1.0 - (ady / 0.030) ** 2.6, 0.0, 1.0)
    # Curve gently downward toward mouth corners (increasing x)
    must_cx = 0.8932 + 0.0112 * np.clip(ady / 0.027, 0.0, 1.0) ** 1.55
    must_half_w = 0.0044 + 0.0014 * (1.0 - np.clip(ady / 0.028, 0.0, 1.0))
    must_band = np.clip(1.0 - np.abs(xn - must_cx) / np.maximum(must_half_w, 1e-4), 0.0, 1.0)
    # Tiny subtle philtrum soften in the very center
    philtrum_dip = 0.80 + 0.20 * np.clip(ady / 0.004, 0.0, 1.0)
    # Never paint over pink lips (starts x ~ 0.896 near center, curving to ~0.908 at corners)
    lip_safe_x = 0.8962 + 0.0125 * np.clip(ady / 0.026, 0.0, 1.0) ** 1.8
    must_safe = np.clip((lip_safe_x - xn) / 0.0016, 0.0, 1.0)
    must_mask = must_span * (must_band ** 0.70) * philtrum_dip * must_safe * (0.72 + 0.28 * strand_noise)

    # 2. Small clean soul patch right beneath the lower lip
    soul_x = np.clip(1.0 - np.abs(xn - 0.9315) / 0.0042, 0.0, 1.0)
    soul_y = np.clip(1.0 - (ady / 0.0080) ** 2.0, 0.0, 1.0)
    soul_mask = (soul_x * soul_y) * (0.62 + 0.38 * strand_noise)

    # 3. Soft subtle chin stubble tracing the bottom contour of the chin
    chin_span = np.clip(1.0 - (ady / 0.027) ** 2.1, 0.0, 1.0)
    chin_cx = 0.9468 - 0.0048 * np.clip(ady / 0.027, 0.0, 1.0) ** 1.4
    chin_band = np.clip(1.0 - np.abs(xn - chin_cx) / 0.0085, 0.0, 1.0)
    chin_mask = chin_span * (chin_band ** 0.80) * (0.60 + 0.40 * strand_noise)

    facial_color = np.array([0.070, 0.054, 0.044], dtype=np.float32)
    alpha_must = np.clip(must_mask * 0.68, 0.0, 0.74)
    alpha_soul = np.clip(soul_mask * 0.56, 0.0, 0.62)
    alpha_chin = np.clip(chin_mask * 0.48, 0.0, 0.52)
    alpha = np.maximum(np.maximum(alpha_must, alpha_soul), alpha_chin)
    return rgb * (1.0 - alpha[:, :, None]) + facial_color[None, None, :] * alpha[:, :, None]


def build_sawo_matang_skin(skin_png_path: str, out_path: str, facial_hair: bool = True) -> str:
    """Warm young_asian_male skin diffuse toward natural Indonesian sawo matang,
    darken the painted scalp hair region so no pale skin peeks under hair, and
    optionally blend subtle mustache + soul patch + chin stubble.
    """
    arr = _load_rgba_array(skin_png_path)
    rgb = arr[:, :, :3].copy()

    # Mild warm golden-tan shift (preserve natural luminance gradients & lips)
    # Detect bright neutral/pink skin vs dark hair/lips
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    # Lips tend to have higher (r - g) and lower b; keep lip shift gentler
    lip_mask = np.clip((r - g - 0.13) * 8.0, 0.0, 1.0)
    skin_gain = np.stack(
        [
            0.90 + 0.04 * lip_mask,  # slightly deeper red
            0.79 + 0.03 * lip_mask,  # warm tan green
            0.66 + 0.05 * lip_mask,  # reduce cool pink/blue cast
        ],
        axis=-1,
    )
    rgb = np.power(np.clip(rgb, 0.0, 1.0), 1.08) * skin_gain

    # Darken the brownish buzzcut hair areas on the UV map (right hemisphere of MakeHuman UV)
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w]
    yn = yy / float(h)
    xn = xx / float(w)
    # Keep the central face (xn > 0.72, yn in [0.36, 0.64]) protected from scalp darkening
    in_face_box = (xn > 0.73) & (xn < 0.94) & (yn > 0.35) & (yn < 0.65)
    orig_scalp_region = (xn > 0.62) & (xn < 0.95) & (yn > 0.16) & (yn < 0.86) & (~in_face_box)
    hair_w = np.clip((0.63 - luma) / 0.18, 0.0, 1.0) * orig_scalp_region.astype(np.float32)
    hair_color = np.array([0.065, 0.055, 0.050], dtype=np.float32)
    rgb = rgb * (1.0 - hair_w[:, :, None] * 0.82) + hair_color[None, None, :] * (hair_w[:, :, None] * 0.82)

    if facial_hair:
        rgb = _paint_facial_hair_uv(rgb, xn, yn)
        print("[SKIN] Painted subtle mustache, soul patch, and chin stubble on face UV.")

    arr[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    # Resize to 1024x1024 for crisp quality + lighter GLB download
    if arr.shape[0] > 1024 or arr.shape[1] > 1024:
        arr = _resize_nn_or_bilinear(arr, 1024, 1024)
    _save_rgba_png(arr, out_path)
    return out_path


def _find_arm_segments(rig: bpy.types.Object) -> list[tuple[Vector, Vector]]:
    """Return world-space (shoulder_head, elbow_head) segments for left & right upper arms."""
    segs: list[tuple[Vector, Vector]] = []
    for upper_name, lower_name in (
        ("mixamorig:LeftArm", "mixamorig:LeftForeArm"),
        ("mixamorig:RightArm", "mixamorig:RightForeArm"),
    ):
        ub = rig.data.bones.get(upper_name)
        lb = rig.data.bones.get(lower_name)
        if ub and lb:
            p0 = rig.matrix_world @ ub.head_local
            p1 = rig.matrix_world @ lb.head_local
            segs.append((p0, p1))
    return segs


def trim_shirt_to_short_sleeves(
    shirt: bpy.types.Object,
    rig: bpy.types.Object,
    cut_ratio: float = 0.54,
) -> int:
    """Trim a long-sleeved MPFB2 shirt cleanly at mid-bicep to match short-sleeve Batik."""
    arm_segs = _find_arm_segments(rig)
    if not arm_segs:
        print("[WARN] Could not find mixamorig upper-arm bones; skipping sleeve trim.")
        return 0

    forearm_vg_indices = set()
    for vg in shirt.vertex_groups:
        ln = vg.name.lower()
        if any(k in ln for k in ("forearm", "hand", "thumb", "index", "middle", "ring", "pinky")):
            forearm_vg_indices.add(vg.index)

    mesh = shirt.data
    mw = shirt.matrix_world
    del_verts: set[int] = set()
    for v in mesh.vertices:
        wco = mw @ v.co
        # Delete vertices weighted significantly to forearm/hand
        if any(g.group in forearm_vg_indices and g.weight > 0.10 for g in v.groups):
            del_verts.add(v.index)
            continue
        # Delete vertices along either upper arm past cut_ratio
        for p0, p1 in arm_segs:
            axis = p1 - p0
            length = axis.length
            if length < 1e-4:
                continue
            axis_n = axis / length
            rel = wco - p0
            t = rel.dot(axis_n) / length
            perp = (rel - axis_n * (t * length)).length
            if t > cut_ratio and perp < 0.14:
                del_verts.add(v.index)
                break

    if not del_verts:
        print("[SHIRT] No sleeve vertices matched trim criteria.")
        return 0

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    # Delete any face that touches a trimmed vertex (gives crisp horizontal sleeve cuff edge)
    del_faces = [f for f in bm.faces if any(v.index in del_verts for v in f.verts)]
    bmesh.ops.delete(bm, geom=del_faces, context="FACES")
    loose_verts = [v for v in bm.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    print(f"[SHIRT] Trimmed {len(del_faces)} sleeve faces ({len(del_verts)} verts) to short sleeves (t>{cut_ratio:.2f}).")
    return len(del_faces)


def add_shirt_front_buttons(shirt: bpy.types.Object, count: int = 5) -> bpy.types.Object:
    """Create crisp white round buttons down the front center placket of the Batik shirt,
    skinned to the exact nearest shirt vertex weights so they move naturally with the rig.
    """
    mesh = shirt.data
    mw = shirt.matrix_world
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return shirt

    # Find torso center bounds using vertices close to X=0 on the front (-Y in Blender)
    front_pts = []
    kd = KDTree(n_verts)
    for v in mesh.vertices:
        wco = mw @ v.co
        kd.insert(wco, v.index)
        if abs(wco.x) < 0.025 and wco.y < -0.04:
            front_pts.append(wco)
    kd.balance()

    if len(front_pts) < 10:
        print("[WARN] Not enough front shirt vertices to place buttons.")
        return shirt

    zs = sorted(p.z for p in front_pts)
    z_bot = zs[int(len(zs) * 0.14)]
    z_top = zs[int(len(zs) * 0.84)]

    # Build a small button mesh object and join weights cleanly
    btn_bm = bmesh.new()
    btn_mat = bpy.data.materials.new(name="ANDY_Shirt_Button_Mat")
    btn_mat.use_nodes = True
    bsdf = btn_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.94, 0.94, 0.95, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.25
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.45

    button_centers: list[tuple[Vector, int]] = []
    for i in range(count):
        frac = i / float(max(count - 1, 1))
        z_target = z_bot + frac * (z_top - z_bot)
        # Pick the frontmost vertex near X=0, Z=z_target
        band = [p for p in front_pts if abs(p.z - z_target) < 0.032]
        if not band:
            continue
        best = min(band, key=lambda p: p.y)
        hit_co, hit_idx, _ = kd.find(best)
        # Push slightly outward (-Y) so button sits cleanly atop the placket fabric
        b_center = Vector((0.0, hit_co.y - 0.0045, hit_co.z))
        button_centers.append((b_center, hit_idx))

    btn_mesh = bpy.data.meshes.new("ANDY_Shirt_Buttons_Mesh")
    btn_obj = bpy.data.objects.new("ANDY_Shirt_Buttons", btn_mesh)
    bpy.context.scene.collection.objects.link(btn_obj)

    for b_center, _ in button_centers:
        # Build flattened disk aligned to front (-Y normal)
        ret = bmesh.ops.create_uvsphere(btn_bm, u_segments=12, v_segments=6, radius=0.0055)
        for v in ret["verts"]:
            v.co.y *= 0.35
            v.co += b_center
    btn_bm.to_mesh(btn_mesh)
    btn_bm.free()
    set_smooth_shading(btn_obj)
    btn_obj.data.materials.append(btn_mat)

    # Copy vertex groups and armature parent from shirt
    for vg in shirt.vertex_groups:
        btn_obj.vertex_groups.new(name=vg.name)

    verts_per_btn = len(btn_mesh.vertices) // max(len(button_centers), 1)
    for bi, (_, shirt_vi) in enumerate(button_centers):
        src_v = mesh.vertices[shirt_vi]
        start_i = bi * verts_per_btn
        end_i = start_i + verts_per_btn if bi < len(button_centers) - 1 else len(btn_mesh.vertices)
        target_indices = list(range(start_i, end_i))
        for g in src_v.groups:
            vg_name = shirt.vertex_groups[g.group].name
            btn_obj.vertex_groups[vg_name].add(target_indices, g.weight, "REPLACE")

    if shirt.parent:
        btn_obj.parent = shirt.parent
        btn_obj.matrix_parent_inverse = shirt.matrix_parent_inverse.copy()
    for mod in shirt.modifiers:
        if mod.type == "ARMATURE":
            amod = btn_obj.modifiers.new(name=mod.name, type="ARMATURE")
            amod.object = mod.object

    print(f"[SHIRT] Added {len(button_centers)} white front buttons skinned to rig.")
    return btn_obj


def clean_sneakers_texture(src_path: str, out_path: str) -> str:
    """Keep white soles crisp white and deepen dark upper to clean matte black."""
    arr = _load_rgba_array(src_path)
    rgb = arr[:, :, :3]
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    # Smooth separation: bright sole stays crisp white; dark upper becomes clean charcoal-black
    sole_w = np.clip((luma - 0.45) / 0.25, 0.0, 1.0)
    upper_col = np.array([0.055, 0.058, 0.065], dtype=np.float32)[None, None, :] + rgb * 0.15
    sole_col = np.clip(rgb * 1.04 + 0.02, 0.0, 1.0)
    arr[:, :, :3] = np.clip(upper_col * (1.0 - sole_w[:, :, None]) + sole_col * sole_w[:, :, None], 0.0, 1.0)
    arr[:, :, 3] = 1.0
    if arr.shape[0] > 1024 or arr.shape[1] > 1024:
        arr = _resize_nn_or_bilinear(arr, 1024, 1024)
    _save_rgba_png(arr, out_path)
    return out_path


def build_tinted_texture(
    src_path: str,
    out_path: str,
    rgb_mult: tuple[float, float, float],
    gamma: float = 1.0,
    min_alpha_preserve: bool = True,
) -> str:
    """Tint a texture (e.g. hair, eyebrows, trousers, eyelashes) cleanly preserving alpha."""
    arr = _load_rgba_array(src_path)
    rgb = np.power(np.clip(arr[:, :, :3], 0.0, 1.0), gamma)
    mult = np.array(rgb_mult, dtype=np.float32)[None, None, :]
    arr[:, :, :3] = np.clip(rgb * mult, 0.0, 1.0)
    if not min_alpha_preserve:
        arr[:, :, 3] = 1.0
    _save_rgba_png(arr, out_path)
    return out_path


def build_solid_texture(color_rgb: tuple[float, float, float], out_path: str, size: int = 128) -> str:
    """Create a small solid-color PNG for clean glTF Principled BSDF baseColor."""
    arr = np.ones((size, size, 4), dtype=np.float32)
    arr[:, :, 0] = color_rgb[0]
    arr[:, :, 1] = color_rgb[1]
    arr[:, :, 2] = color_rgb[2]
    _save_rgba_png(arr, out_path)
    return out_path


def _find_image_in_material(mat: bpy.types.Material) -> str | None:
    if not mat or not mat.node_tree:
        return None
    for node in mat.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None:
            fp = bpy.path.abspath(node.image.filepath)
            if fp and os.path.exists(fp):
                return fp
    return None


def set_clean_gltf_material(
    obj: bpy.types.Object,
    name: str,
    base_color_png: str | None = None,
    base_color_rgb: tuple[float, float, float] | None = None,
    roughness: float = 0.5,
    metallic: float = 0.0,
    specular: float = 0.35,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.1,
    alpha_mode: str | None = None,  # None | 'BLEND' | 'CLIP'
    alpha_threshold: float = 0.35,
    normal_png: str | None = None,
    normal_strength: float = 0.6,
) -> bpy.types.Material:
    """Replace an object's material with a clean glTF-2.0-ready Principled BSDF graph."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if base_color_png and os.path.exists(base_color_png):
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.location = (-280, 120)
        img = bpy.data.images.load(base_color_png, check_existing=False)
        img.colorspace_settings.name = "sRGB"
        img.pack()
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_mode in ("BLEND", "CLIP"):
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    elif base_color_rgb is not None:
        bsdf.inputs["Base Color"].default_value = (
            base_color_rgb[0],
            base_color_rgb[1],
            base_color_rgb[2],
            1.0,
        )

    if normal_png and os.path.exists(normal_png):
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.location = (-520, -180)
        nimg = bpy.data.images.load(normal_png, check_existing=False)
        nimg.colorspace_settings.name = "Non-Color"
        nimg.pack()
        ntex.image = nimg
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-220, -180)
        nmap.inputs["Strength"].default_value = normal_strength
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if alpha_mode == "BLEND":
        mat.blend_method = "BLEND"
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
    elif alpha_mode == "CLIP":
        mat.blend_method = "CLIP"
        if hasattr(mat, "alpha_threshold"):
            mat.alpha_threshold = alpha_threshold
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "DITHERED"
    else:
        mat.blend_method = "OPAQUE"

    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat


def scale_object_uvs(obj: bpy.types.Object, scale_u: float, scale_v: float) -> None:
    """Scale active UV layer directly in mesh data for universal glTF compatibility."""
    mesh = obj.data
    if not mesh.uv_layers:
        return
    uv_layer = mesh.uv_layers.active.data
    for loop_uv in uv_layer:
        loop_uv.uv.x *= scale_u
        loop_uv.uv.y *= scale_v


def load_facial_targets(basemesh: bpy.types.Object, user_data: str) -> list[str]:
    """Load Oculus visemes + ARKit face units onto basemesh."""
    loaded: list[str] = []
    vis_dir = os.path.join(user_data, "targets/visemes")
    for name in OCULUS_VISEMES:
        tpath = os.path.join(vis_dir, f"{name}.target")
        if os.path.exists(tpath):
            TargetService.load_target(basemesh, tpath, weight=0.0, name=name)
            loaded.append(name)
        else:
            print(f"[WARN] Missing viseme target: {tpath}")

    fu_dir = os.path.join(user_data, "targets/faceunits")
    for name in ARKIT_FACE_UNITS:
        tpath = os.path.join(fu_dir, f"{name}.target")
        if os.path.exists(tpath):
            TargetService.load_target(basemesh, tpath, weight=0.0, name=name)
            loaded.append(name)
        else:
            print(f"[WARN] Missing faceunit target: {tpath}")

    # Guarantee viseme_sil exists even if target file had zero deltas
    if basemesh.data.shape_keys and "viseme_sil" not in basemesh.data.shape_keys.key_blocks:
        basemesh.shape_key_add(name="viseme_sil", from_mix=False)
        loaded.append("viseme_sil")

    return loaded


def transfer_shape_keys_via_kdtree(
    source_obj: bpy.types.Object,
    target_obj: bpy.types.Object,
    key_names: list[str],
    max_dist: float = 0.035,
) -> int:
    """Transfer facial shape key deltas from source basemesh to attached mesh (brows/lashes)."""
    src_sk = source_obj.data.shape_keys
    if not src_sk or not src_sk.key_blocks:
        return 0
    src_basis = src_sk.key_blocks["Basis"].data
    n_src = len(src_basis)

    kd = KDTree(n_src)
    for i, v in enumerate(src_basis):
        kd.insert(source_obj.matrix_world @ v.co, i)
    kd.balance()

    n_tgt = len(target_obj.data.vertices)
    if n_tgt == 0:
        return 0

    tgt_inv = target_obj.matrix_world.inverted()
    nearest_indices = []
    nearest_weights = []
    for tv in target_obj.data.vertices:
        wco = target_obj.matrix_world @ tv.co
        # Blend 3 closest vertices for smooth eyebrow/eyelash motion
        hits = kd.find_n(wco, 3)
        if hits[0][2] > max_dist:
            nearest_indices.append([hits[0][1]])
            nearest_weights.append([1.0])
        else:
            inv_d = [1.0 / (d + 1e-4) for _, _, d in hits]
            s = sum(inv_d)
            nearest_indices.append([idx for _, idx, _ in hits])
            nearest_weights.append([w / s for w in inv_d])

    if not target_obj.data.shape_keys:
        target_obj.shape_key_add(name="Basis", from_mix=False)
    tgt_basis = target_obj.data.shape_keys.key_blocks["Basis"].data

    # Extract basis in world space for fast delta math
    src_basis_np = np.empty(n_src * 3, dtype=np.float32)
    src_sk.key_blocks["Basis"].data.foreach_get("co", src_basis_np)
    src_basis_np = src_basis_np.reshape((n_src, 3))

    src_rot = source_obj.matrix_world.to_3x3()
    tgt_rot_inv = tgt_inv.to_3x3()
    delta_mat = np.array(tgt_rot_inv @ src_rot, dtype=np.float32)

    transferred = 0
    for kname in key_names:
        if kname not in src_sk.key_blocks or kname == "Basis":
            continue
        kblock = src_sk.key_blocks[kname]
        k_np = np.empty(n_src * 3, dtype=np.float32)
        kblock.data.foreach_get("co", k_np)
        deltas = k_np.reshape((n_src, 3)) - src_basis_np

        # Skip keys that have zero effect on the target mesh
        max_move = 0.0
        out_coords = np.empty((n_tgt, 3), dtype=np.float32)
        for ti in range(n_tgt):
            d = np.zeros(3, dtype=np.float32)
            for idx, w in zip(nearest_indices[ti], nearest_weights[ti]):
                d += deltas[idx] * w
            md = float(np.linalg.norm(d))
            if md > max_move:
                max_move = md
            bco = tgt_basis[ti].co
            local_d = delta_mat @ d
            out_coords[ti, 0] = bco.x + local_d[0]
            out_coords[ti, 1] = bco.y + local_d[1]
            out_coords[ti, 2] = bco.z + local_d[2]

        if max_move > 1e-4:
            if kname in target_obj.data.shape_keys.key_blocks:
                tblock = target_obj.data.shape_keys.key_blocks[kname]
            else:
                tblock = target_obj.shape_key_add(name=kname, from_mix=False)
            tblock.data.foreach_set("co", out_coords.ravel())
            tblock.value = 0.0
            transferred += 1
    return transferred


def remove_masked_vertices_preserving_shapekeys(
    basemesh: bpy.types.Object,
    short_sleeve_rig: bpy.types.Object | None = None,
) -> tuple[int, int]:
    """Delete vertices hidden by MASK modifiers (helpers + occluded torso/legs)
    while preserving all shape keys intact. When ``short_sleeve_rig`` is supplied,
    keep forearm, elbow, and hand vertices intact so bare lower arms stay visible.
    """
    mask_mods = [m for m in basemesh.modifiers if m.type == "MASK"]
    if not mask_mods:
        return 0, len(basemesh.data.vertices)

    mesh = basemesh.data
    n_verts = len(mesh.vertices)
    hidden = np.zeros(n_verts, dtype=bool)

    for mod in mask_mods:
        vg_name = mod.vertex_group
        if not vg_name or vg_name not in basemesh.vertex_groups:
            continue
        vg_idx = basemesh.vertex_groups[vg_name].index
        in_group = np.zeros(n_verts, dtype=bool)
        for v in mesh.vertices:
            for g in v.groups:
                if g.group == vg_idx and g.weight > 0.5:
                    in_group[v.index] = True
                    break
        # In Blender MASK: invert_vertex_group=True hides vertices IN the group;
        # invert_vertex_group=False hides vertices NOT in the group.
        mod_hidden = in_group if mod.invert_vertex_group else ~in_group
        count = int(mod_hidden.sum())
        print(
            f"[MASK] {mod.name}: group='{vg_name}' invert={mod.invert_vertex_group} -> hides {count} verts"
        )
        # Safety check: never allow a mask to delete the whole head/body
        if count > n_verts * 0.90:
            print(f"[WARN] Skipping suspicious mask {mod.name} (would hide {count}/{n_verts})")
            continue
        # Only protect lower-arm skin on clothing delete-groups (NOT helper geometry!)
        if short_sleeve_rig is not None and "helper" not in vg_name.lower() and "delete" in vg_name.lower():
            arm_segs = _find_arm_segments(short_sleeve_rig)
            keep_vg = {
                vg.index
                for vg in basemesh.vertex_groups
                if any(k in vg.name.lower() for k in ("forearm", "hand", "thumb", "index", "middle", "ring", "pinky"))
            }
            mw = basemesh.matrix_world
            protected = 0
            for v in mesh.vertices:
                if not mod_hidden[v.index]:
                    continue
                if any(g.group in keep_vg and g.weight > 0.05 for g in v.groups):
                    mod_hidden[v.index] = False
                    protected += 1
                    continue
                wco = mw @ v.co
                for p0, p1 in arm_segs:
                    axis = p1 - p0
                    length = axis.length
                    if length < 1e-4:
                        continue
                    axis_n = axis / length
                    rel = wco - p0
                    t = rel.dot(axis_n) / length
                    perp = (rel - axis_n * (t * length)).length
                    if t > 0.16 and perp < 0.16:
                        mod_hidden[v.index] = False
                        protected += 1
                        break
            if protected:
                print(f"[MASK] Protected {protected} bare forearm/hand verts for short sleeves in '{vg_name}'.")
        hidden |= mod_hidden

    total_hidden = int(hidden.sum())
    if total_hidden == 0:
        for mod in mask_mods:
            basemesh.modifiers.remove(mod)
        return 0, n_verts

    # Preserve shape keys by deleting in Edit Mode via bpy.ops.mesh.delete
    bpy.ops.object.select_all(action="DESELECT")
    basemesh.select_set(True)
    bpy.context.view_layer.objects.active = basemesh

    # Ensure vertex selection matches hidden array in OBJECT mode first
    for v in mesh.vertices:
        v.select = bool(hidden[v.index])
    for e in mesh.edges:
        e.select = False
    for p in mesh.polygons:
        p.select = False

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="VERT")
    bpy.ops.mesh.delete(type="VERT")
    bpy.ops.object.mode_set(mode="OBJECT")

    for mod in mask_mods:
        basemesh.modifiers.remove(mod)

    remaining = len(basemesh.data.vertices)
    print(f"[MASK] Deleted {total_hidden} hidden verts, {remaining} verts remaining.")
    return total_hidden, remaining


def set_smooth_shading(obj: bpy.types.Object) -> None:
    if obj.type != "MESH":
        return
    mesh = obj.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()


def setup_studio_scene(focus_z: float) -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    """Create clean studio lighting and portrait camera for .blend inspection & previews."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "AgX" if "AgX" in [
        i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items
    ] else "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.10

    # Dark studio background matching ANDY console
    world = bpy.data.worlds.new("ANDY_Studio_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.04, 0.065, 0.12, 1.0)
        bg.inputs["Strength"].default_value = 0.9

    lights: list[bpy.types.Object] = []

    def add_area(name: str, loc: tuple[float, float, float], rot_target: Vector, energy: float, color: tuple[float, float, float], size: float) -> None:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.size = size
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        scene.collection.objects.link(lobj)
        lobj.location = loc
        direction = rot_target - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        lights.append(lobj)

    target = Vector((0.0, -0.02, focus_z - 0.08))
    add_area("KeyLight", (1.2, -1.6, focus_z + 0.45), target, 52.0, (1.0, 0.95, 0.89), 1.4)
    add_area("FillLight", (-1.4, -1.3, focus_z + 0.15), target, 28.0, (0.82, 0.90, 1.0), 1.7)
    add_area("RimLight", (-0.9, 1.4, focus_z + 0.45), target, 60.0, (0.50, 0.84, 1.0), 1.2)

    cdata = bpy.data.cameras.new("PreviewCamera")
    cdata.lens = 58.0
    cobj = bpy.data.objects.new("PreviewCamera", cdata)
    scene.collection.objects.link(cobj)
    cobj.location = (0.0, -0.92, focus_z - 0.06)
    cam_dir = Vector((0.0, 0.0, focus_z - 0.08)) - cobj.location
    cobj.rotation_euler = cam_dir.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cobj

    return cobj, lights


def render_preview(out_path: str, width: int = 768, height: int = 768, samples: int = 16) -> None:
    scene = bpy.context.scene
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = out_path
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = samples
    bpy.ops.render.render(write_still=True)


def set_shape_key_weights(objects: list[bpy.types.Object], weights: dict[str, float]) -> None:
    for obj in objects:
        if obj.type != "MESH" or not obj.data.shape_keys:
            continue
        for k in obj.data.shape_keys.key_blocks:
            if k.name != "Basis":
                k.value = float(weights.get(k.name, 0.0))


def build_avatar(args: argparse.Namespace) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ud = LocationService.get_user_data()
    if not ud or not os.path.isdir(ud):
        raise RuntimeError(f"MPFB2 user data directory not found: {ud}")

    tmp_dir = tempfile.mkdtemp(prefix="andy_mpfb2_")
    print(f"[BUILD] MPFB2 user_data: {ud}")
    print(f"[BUILD] Temp texture cache: {tmp_dir}")

    # 1. Create adult Indonesian male basemesh
    macro = TargetService.get_default_macro_info_dict()
    macro["gender"] = 1.0
    macro["age"] = 0.56  # >= 0.5 ensures adult male proportions (no child $ch targets)
    macro["muscle"] = 0.55
    macro["weight"] = 0.48
    macro["height"] = 0.52
    macro["proportions"] = 0.50
    macro["race"] = {"asian": 0.88, "caucasian": 0.08, "african": 0.04}

    basemesh = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
        macro_detail_dict=macro,
    )
    basemesh.name = "ANDY_Body"
    zmin = min(v.co.z for v in basemesh.data.vertices)
    zmax = max(v.co.z for v in basemesh.data.vertices)
    print(f"[BODY] {basemesh.name}: verts={len(basemesh.data.vertices)} z=({zmin:.3f}, {zmax:.3f}) height={zmax - zmin:.3f}m")

    # 2. Apply warm sawo matang Indonesian male skin (+ optional facial hair)
    skin_mhmat = os.path.join(ud, "skins/young_asian_male/young_asian_male.mhmat")
    skin_src_png = os.path.join(ud, "skins/young_asian_male/young_lightskinned_male_diffuse3.png")
    skin_warm_png = os.path.join(tmp_dir, "andy_skin_sawo_matang.png")
    build_sawo_matang_skin(skin_src_png, skin_warm_png, facial_hair=args.facial_hair)
    HumanService.set_character_skin(skin_mhmat, basemesh, skin_type="MAKESKIN", material_instances=False)
    set_clean_gltf_material(
        basemesh,
        name="ANDY_Skin_Mat",
        base_color_png=skin_warm_png,
        roughness=0.46,
        specular=0.35,
    )

    # 3. Add Mixamo rig (keep mixamorig:LeftArm/RightArm prefixed!)
    rig = HumanService.add_builtin_rig(basemesh, "mixamo", import_weights=True)
    rig.name = "ANDY_Rig"
    for old_name, new_name in BONE_RENAMES.items():
        if old_name in rig.data.bones:
            rig.data.bones[old_name].name = new_name
    head_bone = rig.data.bones.get("Head")
    head_z = head_bone.head_local.z if head_bone else zmax * 0.88
    print(f"[RIG] {rig.name}: head_z={head_z:.3f}m bones={len(rig.data.bones)}")

    # 4. Equip facial & clothing assets (subdiv_levels=0 for clean glTF export)
    def equip(rel_mhclo: str, asset_type: str, obj_name: str) -> bpy.types.Object:
        path = os.path.join(ud, rel_mhclo)
        obj = HumanService.add_mhclo_asset(
            path,
            basemesh,
            asset_type=asset_type,
            subdiv_levels=0,
            material_type="MAKESKIN",
        )
        obj.name = obj_name
        # Remove any stray subsurf modifiers
        for m in list(obj.modifiers):
            if m.type == "SUBSURF":
                obj.modifiers.remove(m)
        print(f"[ASSET] Equipped {obj_name} ({rel_mhclo}) verts={len(obj.data.vertices)}")
        return obj

    eyes = equip("eyes/high-poly/high-poly.mhclo", "Eyes", "ANDY_Eyes")
    eye_tex = os.path.join(ud, "eyes/materials/mindfront_brown_eye_02/brown_eye_02.png")
    if not os.path.exists(eye_tex):
        eye_tex = os.path.join(ud, "eyes/materials/brown_eye.png")
    # Preserve natural crisp white sclera + transparent cornea alpha (do NOT darken sclera!)
    eye_clean_png = os.path.join(tmp_dir, "andy_eye_dark_brown.png")
    eye_arr = _load_rgba_array(eye_tex)
    eye_rgb = eye_arr[:, :, :3]
    eye_luma = 0.299 * eye_rgb[:, :, 0] + 0.587 * eye_rgb[:, :, 1] + 0.114 * eye_rgb[:, :, 2]
    # Keep sclera bright/clean while slightly deepening dark brown iris only
    iris_w = np.clip((0.55 - eye_luma) / 0.25, 0.0, 1.0)
    eye_arr[:, :, :3] = np.clip(
        eye_rgb * (1.0 - iris_w[:, :, None] * 0.22) + (1.0 - iris_w[:, :, None]) * 0.03,
        0.0,
        1.0,
    )
    _save_rgba_png(eye_arr, eye_clean_png)
    # Remove outer cornea shell faces mapped to the bottom-right UV quadrant (u > 0.80, v < 0.20)
    # so eyes render crisp & glossy with zero milky overlay in EEVEE, Three.js, and Quick Look.
    eye_mesh = eyes.data
    if eye_mesh.uv_layers:
        uv_data = eye_mesh.uv_layers.active.data
        cornea_polys = set()
        for poly in eye_mesh.polygons:
            us = [uv_data[li].uv.x for li in poly.loop_indices]
            vs = [uv_data[li].uv.y for li in poly.loop_indices]
            if (sum(us) / len(us)) > 0.82 and (sum(vs) / len(vs)) < 0.18:
                cornea_polys.add(poly.index)
        if cornea_polys:
            bm = bmesh.new()
            bm.from_mesh(eye_mesh)
            bm.faces.ensure_lookup_table()
            to_del = [f for f in bm.faces if f.index in cornea_polys]
            bmesh.ops.delete(bm, geom=to_del, context="FACES")
            bm.to_mesh(eye_mesh)
            bm.free()
            eye_mesh.update()
            print(f"[EYES] Removed {len(cornea_polys)} outer cornea shell faces for clean glTF eyes.")
    set_clean_gltf_material(
        eyes,
        name="ANDY_Eyes_Mat",
        base_color_png=eye_clean_png,
        roughness=0.05,
        specular=0.55,
        coat_weight=0.30,
        coat_roughness=0.05,
        alpha_mode=None,
    )

    eyebrows = equip("eyebrows/mindfront_eyebrows_05/mindfront_eyebrows_05.mhclo", "Eyebrows", "ANDY_Eyebrows")
    brow_src = _find_image_in_material(eyebrows.data.materials[0]) if eyebrows.data.materials else None
    if brow_src:
        brow_png = os.path.join(tmp_dir, "andy_eyebrows_black.png")
        b_arr = _load_rgba_array(brow_src)
        b_arr[:, :, :3] = np.clip(
            np.power(np.clip(b_arr[:, :, :3], 0.0, 1.0), 1.45) * np.array([0.12, 0.10, 0.09], dtype=np.float32),
            0.0,
            1.0,
        )
        b_arr[:, :, 3] = np.clip(np.power(np.clip(b_arr[:, :, 3], 0.0, 1.0), 0.72) * 1.15, 0.0, 1.0)
        _save_rgba_png(b_arr, brow_png)
        brow_mat = set_clean_gltf_material(
            eyebrows,
            name="ANDY_Eyebrows_Mat",
            base_color_png=brow_png,
            roughness=0.78,
            specular=0.12,
            alpha_mode="CLIP",
            alpha_threshold=0.28,
        )
        brow_mat.use_backface_culling = False

    eyelashes = equip("eyelashes/eyelashes01/eyelashes01.mhclo", "Eyelashes", "ANDY_Eyelashes")
    lash_src = _find_image_in_material(eyelashes.data.materials[0]) if eyelashes.data.materials else None
    if lash_src:
        lash_png = os.path.join(tmp_dir, "andy_eyelashes_black.png")
        build_tinted_texture(lash_src, lash_png, rgb_mult=(0.14, 0.13, 0.12), gamma=1.25)
        set_clean_gltf_material(
            eyelashes,
            name="ANDY_Eyelashes_Mat",
            base_color_png=lash_png,
            roughness=0.72,
            specular=0.15,
            alpha_mode="CLIP",
            alpha_threshold=0.32,
        )

    teeth = equip("teeth/teeth_base/teeth_base.mhclo", "Teeth", "ANDY_Teeth")
    teeth_src = os.path.join(ud, "teeth/teeth_base/teeth.png")
    if os.path.exists(teeth_src):
        t_arr = _resize_nn_or_bilinear(_load_rgba_array(teeth_src), 1024, 1024)
        # Composite semi-transparent pixels over dark natural mouth gum color
        gum_bg = np.array([0.38, 0.14, 0.14], dtype=np.float32)
        ta = t_arr[:, :, 3:4]
        t_arr[:, :, :3] = np.clip(t_arr[:, :, :3] * ta + gum_bg[None, None, :] * (1.0 - ta), 0.0, 1.0)
        t_arr[:, :, 3] = 1.0
        teeth_clean_png = os.path.join(tmp_dir, "andy_teeth_clean.png")
        _save_rgba_png(t_arr, teeth_clean_png)
        set_clean_gltf_material(
            teeth,
            name="ANDY_Teeth_Mat",
            base_color_png=teeth_clean_png,
            roughness=0.28,
            specular=0.40,
        )
    else:
        set_clean_gltf_material(
            teeth,
            name="ANDY_Teeth_Mat",
            base_color_rgb=(0.90, 0.87, 0.81),
            roughness=0.24,
            specular=0.45,
        )

    tongue = equip("tongue/tongue01/tongue01.mhclo", "Tongue", "ANDY_Tongue")
    tongue_src = _find_image_in_material(tongue.data.materials[0]) if tongue.data.materials else None
    set_clean_gltf_material(
        tongue,
        name="ANDY_Tongue_Mat",
        base_color_png=tongue_src,
        base_color_rgb=(0.68, 0.30, 0.30),
        roughness=0.48,
        specular=0.30,
    )

    hair = equip("hair/short02/short02.mhclo", "Hair", "ANDY_Hair")
    hair_src = os.path.join(ud, "hair/short02/short02_diffuse.png")
    hair_nrm = os.path.join(ud, "hair/short02/short02_normal.png")
    hair_png = os.path.join(tmp_dir, "andy_hair_black.png")
    h_arr = _load_rgba_array(hair_src)
    # Resize 2048->1024 for fast web loading while preserving crisp hair strands
    h_arr = _resize_nn_or_bilinear(h_arr, 1024, 1024)
    h_arr[:, :, :3] = np.clip(
        np.power(np.clip(h_arr[:, :, :3], 0.0, 1.0), 1.38) * np.array([0.16, 0.145, 0.135], dtype=np.float32),
        0.0,
        1.0,
    )
    _save_rgba_png(h_arr, hair_png)
    hair_nrm_sm = None
    if os.path.exists(hair_nrm):
        n_arr = _resize_nn_or_bilinear(_load_rgba_array(hair_nrm), 1024, 1024)
        hair_nrm_sm = os.path.join(tmp_dir, "andy_hair_nrm_1024.png")
        _save_rgba_png(n_arr, hair_nrm_sm)
    hair_mat = set_clean_gltf_material(
        hair,
        name="ANDY_Hair_Mat",
        base_color_png=hair_png,
        roughness=0.62,
        specular=0.22,
        alpha_mode="CLIP",
        alpha_threshold=0.38,
        normal_png=hair_nrm_sm,
        normal_strength=0.40,
    )
    hair_mat.use_backface_culling = False

    # Collared button-down shirt re-textured with seamless Indonesian Batik
    shirt = equip("clothes/elvs_male_shirt_untucked_bd1/elvs_male_shirt_untucked_bd1.mhclo", "Clothes", "ANDY_Batik_Shirt")
    if args.short_sleeve:
        trim_shirt_to_short_sleeves(shirt, rig, cut_ratio=0.52)
    crop_box = None
    if args.batik_crop.strip():
        parts = [float(x.strip()) for x in args.batik_crop.split(",")]
        if len(parts) == 4:
            crop_box = (parts[0], parts[1], parts[2], parts[3])
    batik_tile_path = args.batik_tile_out or os.path.join(tmp_dir, "andy_batik_tile.png")
    build_seamless_batik_tile(args.batik_source, batik_tile_path, size=1024, crop_box=crop_box)
    scale_object_uvs(shirt, 2.0, 2.0)
    set_clean_gltf_material(
        shirt,
        name="ANDY_Batik_Shirt_Mat",
        base_color_png=batik_tile_path,
        roughness=0.80,
        metallic=0.0,
        specular=0.22,
    )
    shirt_buttons = add_shirt_front_buttons(shirt, count=5)

    # Dark charcoal-black tailored trousers
    trousers = equip("clothes/mindfront_male_trousers_1/mindfront_male_trousers_1.mhclo", "Clothes", "ANDY_Trousers")
    trousers_png = os.path.join(tmp_dir, "andy_trousers_charcoal.png")
    build_solid_texture((0.055, 0.060, 0.068), trousers_png, size=64)
    trousers_nrm = os.path.join(ud, "clothes/mindfront_male_trousers_1/M_Trousers_01_NRM.png")
    set_clean_gltf_material(
        trousers,
        name="ANDY_Trousers_Mat",
        base_color_png=trousers_png,
        roughness=0.78,
        metallic=0.0,
        specular=0.22,
        normal_png=trousers_nrm if os.path.exists(trousers_nrm) else None,
        normal_strength=0.45,
    )

    # Optional black sneakers with crisp white soles
    sneakers = None
    if args.add_sneakers:
        sneakers_rel = "clothes/punkduck_comfortable_sneakers/punkduck_comfortable_sneakers.mhclo"
        if os.path.exists(os.path.join(ud, sneakers_rel)):
            sneakers = equip(sneakers_rel, "Shoes", "ANDY_Sneakers")
            sneakers_src = os.path.join(ud, "clothes/punkduck_comfortable_sneakers/sneakers.png")
            if os.path.exists(sneakers_src):
                sneakers_clean_png = os.path.join(tmp_dir, "andy_sneakers_clean.png")
                clean_sneakers_texture(sneakers_src, sneakers_clean_png)
                set_clean_gltf_material(
                    sneakers,
                    name="ANDY_Sneakers_Mat",
                    base_color_png=sneakers_clean_png,
                    roughness=0.62,
                    metallic=0.0,
                    specular=0.28,
                )
        else:
            print(f"[WARN] Sneakers asset not found: {sneakers_rel}")

    # 5. Bake macro targets into Basis, then load 15 Oculus visemes + 19 ARKit face units
    print("[TARGETS] Baking macro targets...")
    TargetService.bake_targets(basemesh)
    loaded_keys = load_facial_targets(basemesh, ud)
    print(f"[TARGETS] Loaded {len(loaded_keys)} facial shape keys on {basemesh.name}")

    # 6. Transfer facial deltas to eyebrows and eyelashes BEFORE deleting helper verts
    brows_xferred = transfer_shape_keys_via_kdtree(basemesh, eyebrows, loaded_keys)
    lashes_xferred = transfer_shape_keys_via_kdtree(basemesh, eyelashes, loaded_keys)
    print(f"[TARGETS] Transferred deltas -> eyebrows={brows_xferred}, eyelashes={lashes_xferred}")

    # 7. Delete hidden helper geometry & cloth-occluded torso/leg verts on basemesh
    remove_masked_vertices_preserving_shapekeys(
        basemesh,
        short_sleeve_rig=rig if args.short_sleeve else None,
    )

    # 8. Smooth shading on all exported meshes
    exported_meshes = [basemesh, eyes, eyebrows, eyelashes, teeth, tongue, hair, shirt, shirt_buttons, trousers]
    if sneakers is not None:
        exported_meshes.append(sneakers)
    for obj in exported_meshes:
        set_smooth_shading(obj)

    # Verify shape keys survived deletion
    final_keys = [k.name for k in basemesh.data.shape_keys.key_blocks] if basemesh.data.shape_keys else []
    print(f"[VERIFY] Final shape keys on {basemesh.name} ({len(final_keys)}): {final_keys[:10]} ...")

    # Pack all textures so .blend is completely portable
    bpy.ops.file.pack_all()

    # 9. Add studio camera & lighting (excluded from GLB export)
    cam, lights = setup_studio_scene(focus_z=head_z + 0.08)

    # Ensure output directories exist
    Path(args.out_blend).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_glb).parent.mkdir(parents=True, exist_ok=True)
    Path(args.preview_dir).mkdir(parents=True, exist_ok=True)

    # Save editable .blend in neutral resting pose
    set_shape_key_weights(exported_meshes, {})
    bpy.ops.wm.save_as_mainfile(filepath=args.out_blend)
    print(f"[SAVE] Saved editable .blend -> {args.out_blend}")

    # 10. Export ONLY character rig + meshes to GLB
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    for obj in exported_meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = rig

    bpy.ops.export_scene.gltf(
        filepath=args.out_glb,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_morph=True,
        export_morph_normal=True,
        export_skins=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_jpeg_quality=88,
        export_texcoords=True,
        export_normals=True,
    )
    glb_mb = os.path.getsize(args.out_glb) / (1024 * 1024)
    print(f"[EXPORT] Exported GLB -> {args.out_glb} ({glb_mb:.2f} MB)")

    # 11. Render visual verification previews
    if not args.skip_preview:
        prev_rest = os.path.join(args.preview_dir, "andy_mpfb2_preview.png")
        prev_speak = os.path.join(args.preview_dir, "andy_mpfb2_speak_preview.png")
        prev_bust = os.path.join(args.preview_dir, "andy_mpfb2_bust_preview.png")

        # Resting portrait with gentle friendly smile
        set_shape_key_weights(exported_meshes, {"mouthSmileLeft": 0.16, "mouthSmileRight": 0.16})
        render_preview(prev_rest, width=768, height=768, samples=args.render_samples)
        print(f"[PREVIEW] Rendered {prev_rest}")

        # Speaking pose (viseme_aa + jawOpen)
        set_shape_key_weights(
            exported_meshes,
            {"viseme_aa": 0.85, "jawOpen": 0.35, "mouthSmileLeft": 0.12, "mouthSmileRight": 0.12},
        )
        render_preview(prev_speak, width=768, height=768, samples=args.render_samples)
        print(f"[PREVIEW] Rendered {prev_speak}")

        # Upper-body bust view showing short-sleeve red Batik shirt + buttons + forearms
        cam.location = (0.0, -1.65, head_z - 0.22)
        cam_dir = Vector((0.0, 0.0, head_z - 0.26)) - cam.location
        cam.rotation_euler = cam_dir.to_track_quat("-Z", "Y").to_euler()
        set_shape_key_weights(exported_meshes, {"mouthSmileLeft": 0.16, "mouthSmileRight": 0.16})
        render_preview(prev_bust, width=768, height=768, samples=args.render_samples)
        print(f"[PREVIEW] Rendered {prev_bust}")

        # Full-body view showing Batik short-sleeve + black trousers + black/white sneakers
        prev_full = os.path.join(args.preview_dir, "andy_mpfb2_fullbody_preview.png")
        mid_z = (zmax + zmin) * 0.50
        cam.location = (0.0, -3.55, mid_z + 0.06)
        cam_dir = Vector((0.0, 0.0, mid_z)) - cam.location
        cam.rotation_euler = cam_dir.to_track_quat("-Z", "Y").to_euler()
        render_preview(prev_full, width=768, height=1024, samples=args.render_samples)
        print(f"[PREVIEW] Rendered {prev_full}")


if __name__ == "__main__":
    build_avatar(_parse_args())
