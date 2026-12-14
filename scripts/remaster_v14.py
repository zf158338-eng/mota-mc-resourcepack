#!/usr/bin/env python3
"""
ElementPoemRPG_Pack v14 Deterministic 3D VFX Remaster & Contact-Sheet Renderer.
Remasters all 20 weak VFX models (18 unique model JSONs + 18 animated 128x1024 textures)
in base assets/, overlay_v42/, and overlay_v75/ (light_emission: 15), preserving all
existing weapons, bows, sounds, and other assets 100% untouched.
"""
import argparse
import hashlib
import io
import json
import math
import os
import zipfile
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FIXED_ZIP_TIME = (2026, 12, 14, 0, 0, 0)
DISPLAY_STD = {
    "fixed": {"rotation": [0, 0, 0], "translation": [0, 0, 0], "scale": [1, 1, 1]},
    "ground": {"rotation": [0, 0, 0], "translation": [0, 0, 0], "scale": [1, 1, 1]},
    "gui": {"rotation": [30, 45, 0], "translation": [0, 0, 0], "scale": [0.45, 0.45, 0.45]},
    "head": {"rotation": [0, 0, 0], "translation": [0, 0, 0], "scale": [1, 1, 1]},
}
MCMETA_ANIM = json.dumps({"animation": {"frametime": 2, "interpolate": True}}, indent=2).encode("utf-8")

REMASTERED_CMDS = {
    25026, 25032, 25033, 25036, 25039, 25040, 25041,
    25043, 25044, 25045, 25046, 25047, 25048, 25049,
    25050, 25051, 25052, 25053, 25054, 25055, 25056, 25057,
}


def clamp_mc(v: float) -> float:
    return round(max(-16.0, min(32.0, float(v))), 3)


def snap_angle(deg: float) -> float:
    valid = (-45.0, -22.5, 0.0, 22.5, 45.0)
    return min(valid, key=lambda a: abs(a - deg))


def make_box(
    cx: float, cy: float, cz: float,
    sx: float, sy: float, sz: float,
    rot_axis: str = None, rot_angle: float = 0.0,
    origin: Tuple[float, float, float] = None,
    uv: Tuple[float, float, float, float] = (0, 0, 16, 16),
    tex: str = "#0",
    faces_only: List[str] = None,
) -> dict:
    x1, x2 = clamp_mc(cx - sx / 2.0), clamp_mc(cx + sx / 2.0)
    y1, y2 = clamp_mc(cy - sy / 2.0), clamp_mc(cy + sy / 2.0)
    z1, z2 = clamp_mc(cz - sz / 2.0), clamp_mc(cz + sz / 2.0)
    if x2 <= x1:
        x2 = clamp_mc(x1 + 0.4)
    if y2 <= y1:
        y2 = clamp_mc(y1 + 0.4)
    if z2 <= z1:
        z2 = clamp_mc(z1 + 0.4)
    face_names = faces_only or ["north", "south", "east", "west", "up", "down"]
    u1, v1, u2, v2 = [round(float(x), 2) for x in uv]
    el = {
        "from": [x1, y1, z1],
        "to": [x2, y2, z2],
        "shade": False,
        "faces": {f: {"uv": [u1, v1, u2, v2], "texture": tex} for f in face_names},
    }
    if rot_axis and abs(rot_angle) > 0.1:
        ang = snap_angle(rot_angle)
        if ang != 0.0:
            orig = origin if origin is not None else (cx, cy, cz)
            el["rotation"] = {
                "origin": [round(float(orig[0]), 3), round(float(orig[1]), 3), round(float(orig[2]), 3)],
                "axis": rot_axis,
                "angle": ang,
            }
    return el


def center_elements(elements: List[dict], target=(8.0, 8.0, 8.0)) -> List[dict]:
    xs, ys, zs = [], [], []
    for e in elements:
        xs.extend([e["from"][0], e["to"][0]])
        ys.extend([e["from"][1], e["to"][1]])
        zs.extend([e["from"][2], e["to"][2]])
    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    cz = (min(zs) + max(zs)) / 2.0
    dx, dy, dz = target[0] - cx, target[1] - cy, target[2] - cz
    out = []
    for e in elements:
        ne = json.loads(json.dumps(e))
        ne["from"] = [clamp_mc(ne["from"][0] + dx), clamp_mc(ne["from"][1] + dy), clamp_mc(ne["from"][2] + dz)]
        ne["to"] = [clamp_mc(ne["to"][0] + dx), clamp_mc(ne["to"][1] + dy), clamp_mc(ne["to"][2] + dz)]
        if "rotation" in ne:
            o = ne["rotation"]["origin"]
            ne["rotation"]["origin"] = [round(o[0] + dx, 3), round(o[1] + dy, 3), round(o[2] + dz, 3)]
        out.append(ne)
    return out


def wrap_model(name: str, elements: List[dict], light_emission: bool = False) -> dict:
    els = center_elements(elements, (8.0, 8.0, 8.0))
    if light_emission:
        for e in els:
            e["light_emission"] = 15
    tex_ref = f"mota_rpg:item/vfx/{name}"
    return {
        "textures": {"0": tex_ref, "particle": tex_ref},
        "elements": els,
        "display": DISPLAY_STD,
    }


def add_ring_segments(
    els: List[dict],
    cy: float,
    radius: float,
    thick_r: float,
    thick_y: float,
    n_seg: int = 8,
    plane: str = "xz",
    uv=(0, 0, 16, 16),
):
    seg_len = 2.0 * radius * math.tan(math.pi / n_seg) * 1.06
    for i in range(n_seg):
        theta = (2.0 * math.pi * i) / n_seg
        deg = (360.0 * i) / n_seg
        if plane == "xz":
            x = 8.0 + radius * math.sin(theta)
            z = 8.0 + radius * math.cos(theta)
            q = round(deg / 90.0) % 4
            rem = ((deg - q * 90.0 + 180.0) % 360.0) - 180.0
            sx, sz = (seg_len, thick_r) if q % 2 == 0 else (thick_r, seg_len)
            els.append(make_box(x, cy, z, sx, thick_y, sz, "y", snap_angle(rem), (x, cy, z), uv))
        elif plane == "xy":
            x = 8.0 + radius * math.sin(theta)
            y = cy + radius * math.cos(theta)
            q = round(deg / 90.0) % 4
            rem = ((deg - q * 90.0 + 180.0) % 360.0) - 180.0
            sx, sy = (seg_len, thick_r) if q % 2 == 0 else (thick_r, seg_len)
            els.append(make_box(x, y, 8.0, sx, sy, thick_y, "z", snap_angle(-rem), (x, y, 8.0), uv))


def build_meteor_fire() -> List[dict]:
    els = []
    els.append(make_box(8, 8, 8, 12.0, 12.0, 12.0, uv=(2, 2, 14, 14)))
    els.append(make_box(8, 8, 8, 11.5, 11.5, 11.5, "y", 45, (8, 8, 8), uv=(2, 2, 14, 14)))
    els.append(make_box(8, 8, 8, 11.0, 11.0, 11.0, "x", 45, (8, 8, 8), uv=(2, 2, 14, 14)))
    els.append(make_box(8, 8, 8, 11.0, 11.0, 11.0, "z", 45, (8, 8, 8), uv=(2, 2, 14, 14)))
    for dx, dy, dz, sx, sy, sz in [
        (0, 6.2, 0, 9.0, 3.0, 9.0), (0, -6.2, 0, 9.0, 3.0, 9.0),
        (6.2, 0, 0, 3.0, 9.0, 9.0), (-6.2, 0, 0, 3.0, 9.0, 9.0),
        (0, 0, 6.2, 9.0, 9.0, 3.0), (0, 0, -6.2, 9.0, 9.0, 3.0),
    ]:
        els.append(make_box(8 + dx, 8 + dy, 8 + dz, sx, sy, sz, uv=(0, 8, 8, 16)))
    for i in range(4):
        ang = i * math.pi / 2.0 + math.pi / 4.0
        px, pz = 8 + 7.2 * math.cos(ang), 8 + 7.2 * math.sin(ang)
        els.append(make_box(px, 8.0, pz, 4.2, 7.6, 4.2, "y", 45, (px, 8, pz), uv=(8, 8, 16, 16)))
    for i in range(8):
        ang = i * math.pi / 4.0
        r = 10.6
        fx, fz = 8 + r * math.cos(ang), 8 + r * math.sin(ang)
        fy = 8.0 + (2.4 if i % 2 == 0 else -2.4)
        rot_a = "z" if i % 2 == 0 else "x"
        els.append(make_box(fx, fy, fz, 5.2, 6.8, 1.8, rot_a, 22.5 if i < 4 else -22.5, (fx, fy, fz), uv=(0, 0, 16, 8)))
    return els


def build_destruction_thunder_lance() -> List[dict]:
    els = []
    els.append(make_box(8, -7.0, 8, 2.2, 10.0, 2.2, uv=(5, 0, 11, 16)))
    els.append(make_box(8, 3.0, 8, 2.6, 12.0, 2.6, "y", 45, (8, 3, 8), uv=(5, 0, 11, 16)))
    els.append(make_box(8, 13.5, 8, 3.0, 10.0, 3.0, uv=(5, 0, 11, 16)))
    els.append(make_box(8, -12.8, 8, 3.6, 4.2, 3.6, "y", 45, (8, -12.8, 8), uv=(2, 2, 14, 14)))
    els.append(make_box(8, 21.5, 8, 5.4, 8.0, 2.8, uv=(2, 0, 14, 10)))
    els.append(make_box(8, 21.5, 8, 2.8, 8.0, 5.4, uv=(2, 0, 14, 10)))
    els.append(make_box(8, 27.5, 8, 3.2, 6.5, 3.2, "y", 45, (8, 27.5, 8), uv=(4, 0, 12, 8)))
    els.append(make_box(11.6, 17.5, 8, 4.5, 5.5, 1.8, "z", -22.5, (11.6, 17.5, 8), uv=(0, 4, 16, 12)))
    els.append(make_box(4.4, 17.5, 8, 4.5, 5.5, 1.8, "z", 22.5, (4.4, 17.5, 8), uv=(0, 4, 16, 12)))
    els.append(make_box(8, 17.5, 11.6, 1.8, 5.5, 4.5, "x", 22.5, (8, 17.5, 11.6), uv=(0, 4, 16, 12)))
    els.append(make_box(8, 17.5, 4.4, 1.8, 5.5, 4.5, "x", -22.5, (8, 17.5, 4.4), uv=(0, 4, 16, 12)))
    for i in range(12):
        t = i / 11.0
        y = -10.0 + t * 34.0
        ang = i * (math.pi / 3.0)
        r = 3.8 + 1.8 * math.sin(t * math.pi)
        ax = 8.0 + r * math.cos(ang)
        az = 8.0 + r * math.sin(ang)
        axis = "z" if i % 2 == 0 else "x"
        tilt = 45.0 if (i % 4 < 2) else -45.0
        els.append(make_box(ax, y, az, 1.4, 6.2, 2.2, axis, tilt, (ax, y, az), uv=(0, 0, 16, 16)))
    return els


def build_phoenix_flame() -> List[dict]:
    els = []
    els.append(make_box(8, 7.5, 8, 5.4, 9.0, 6.4, "x", 22.5, (8, 7.5, 8), uv=(2, 2, 14, 14)))
    els.append(make_box(8, 13.5, 6.0, 4.2, 6.5, 5.0, "x", -22.5, (8, 13.5, 6.0), uv=(3, 0, 13, 10)))
    els.append(make_box(8, 18.0, 5.2, 2.4, 5.5, 3.6, "x", -45, (8, 18.0, 5.2), uv=(4, 0, 12, 8)))
    for side in (-1, 1):
        wing_specs = [
            (5.5, 10.0, 7.5, 6.0, 4.6, 2.2, 22.5),
            (10.2, 12.6, 8.6, 7.2, 4.8, 2.0, 22.5),
            (14.8, 15.8, 10.2, 8.0, 4.5, 1.8, 45.0),
            (18.6, 19.2, 11.8, 7.2, 3.8, 1.6, 45.0),
            (13.2, 10.4, 10.8, 7.6, 4.0, 1.8, 22.5),
            (7.2, 6.4, 9.4, 6.4, 3.6, 1.8, -22.5),
            (11.8, 6.8, 11.2, 7.2, 3.4, 1.6, -22.5),
            (16.4, 9.6, 12.4, 7.4, 3.2, 1.5, 0.0),
            (19.4, 13.4, 13.2, 6.4, 2.8, 1.4, 22.5),
        ]
        for dx, dy, dz, sx, sy, sz, ang in wing_specs:
            els.append(make_box(8 + side * dx, dy, dz, sx, sy, sz, "z", side * ang, (8 + side * dx, dy, dz), uv=(0, 0, 16, 16)))
    for dx, dy, dz, sx, sy, sz, ax, ang in [
        (0.0, 2.5, 12.2, 4.0, 8.5, 2.0, "x", 45),
        (-3.6, 3.2, 13.2, 3.2, 7.8, 1.8, "x", 45),
        (3.6, 3.2, 13.2, 3.2, 7.8, 1.8, "x", 45),
        (-6.8, 1.5, 14.8, 2.8, 7.2, 1.6, "z", -22.5),
        (6.8, 1.5, 14.8, 2.8, 7.2, 1.6, "z", 22.5),
    ]:
        els.append(make_box(8 + dx, dy, dz, sx, sy, sz, ax, ang, (8 + dx, dy, dz), uv=(0, 4, 16, 16)))
    return els


def build_comet_arcane() -> List[dict]:
    els = []
    hz = -3.0
    els.append(make_box(8, 8, hz, 9.6, 9.6, 9.6, uv=(2, 2, 14, 14)))
    els.append(make_box(8, 8, hz, 9.2, 9.2, 9.2, "z", 45, (8, 8, hz), uv=(2, 2, 14, 14)))
    els.append(make_box(8, 8, hz, 8.8, 8.8, 8.8, "x", 45, (8, 8, hz), uv=(2, 2, 14, 14)))
    els.append(make_box(8, 8, hz - 5.2, 5.8, 5.8, 6.4, "z", 45, (8, 8, hz - 5.2), uv=(4, 0, 12, 8)))
    for dx, dy, ax, ang in [(6.8, 0, "y", 22.5), (-6.8, 0, "y", -22.5), (0, 6.8, "x", -22.5), (0, -6.8, "x", 22.5)]:
        els.append(make_box(8 + dx, 8 + dy, hz + 2.5, 3.2 if dx == 0 else 2.2, 2.2 if dy == 0 else 3.2, 10.5, ax, ang, (8 + dx, 8 + dy, hz + 2.5), uv=(0, 0, 16, 16)))
    for i in range(6):
        z = hz + 7.5 + i * 4.2
        w = max(2.2, 8.2 - i * 1.1)
        els.append(make_box(8, 8, z, w, w * 0.55, 5.4, "z", 45 if i % 2 else 0, (8, 8, z), uv=(0, 4, 16, 16)))
    for i in range(8):
        z = hz + 8.0 + i * 3.2
        ang = i * math.pi / 4.0
        r = max(1.8, 6.2 - i * 0.55)
        sx, sy = 8 + r * math.cos(ang), 8 + r * math.sin(ang)
        els.append(make_box(sx, sy, z, 2.0, 2.0, 5.6, "z", 45, (sx, sy, z), uv=(0, 0, 16, 8)))
    return els


def build_shockwave_ring() -> List[dict]:
    els = []
    add_ring_segments(els, 8.0, radius=18.0, thick_r=4.2, thick_y=3.2, n_seg=16, plane="xz", uv=(0, 0, 16, 16))
    add_ring_segments(els, 8.0, radius=14.6, thick_r=2.8, thick_y=4.8, n_seg=8, plane="xz", uv=(2, 2, 14, 14))
    return els


def build_priest_tree_of_life() -> List[dict]:
    els = []
    for dx, dz, ax, ang in [(4.2, 0, "z", -45), (-4.2, 0, "z", 45), (0, 4.2, "x", 45), (0, -4.2, "x", -45)]:
        els.append(make_box(8 + dx, -6.5, 8 + dz, 3.2, 8.5, 3.2, ax, ang, (8 + dx, -6.5, 8 + dz), uv=(0, 8, 8, 16)))
    els.append(make_box(8.0, -3.0, 8.0, 4.6, 8.5, 4.6, "y", 22.5, (8, -3, 8), uv=(0, 8, 8, 16)))
    els.append(make_box(8.4, 3.2, 7.6, 4.0, 8.0, 4.0, "y", 45, (8.4, 3.2, 7.6), uv=(0, 8, 8, 16)))
    els.append(make_box(7.8, 9.0, 8.2, 3.6, 7.5, 3.6, "y", -22.5, (7.8, 9.0, 8.2), uv=(0, 8, 8, 16)))
    for dx, dz, ax, ang in [(5.2, 0, "z", 45), (-5.2, 0, "z", -45), (0, 5.2, "x", -45), (0, -5.2, "x", 45)]:
        els.append(make_box(8 + dx, 13.5, 8 + dz, 2.6, 8.5, 2.6, ax, ang, (8 + dx, 13.5, 8 + dz), uv=(0, 8, 8, 16)))
    canopy_ring = [
        (8.0, 21.5, 8.0, 12.0, 6.2, 12.0, "y", 45),
        (8.0, 25.5, 8.0, 8.4, 4.8, 8.4, "y", 0),
        (14.5, 17.5, 8.0, 9.5, 5.4, 9.5, "z", -22.5),
        (1.5, 17.5, 8.0, 9.5, 5.4, 9.5, "z", 22.5),
        (8.0, 17.5, 14.5, 9.5, 5.4, 9.5, "x", 22.5),
        (8.0, 17.5, 1.5, 9.5, 5.4, 9.5, "x", -22.5),
        (13.2, 19.5, 13.2, 7.8, 4.6, 7.8, "y", 45),
        (2.8, 19.5, 13.2, 7.8, 4.6, 7.8, "y", 45),
        (13.2, 19.5, 2.8, 7.8, 4.6, 7.8, "y", 45),
        (2.8, 19.5, 2.8, 7.8, 4.6, 7.8, "y", 45),
        (8.0, 16.0, 8.0, 14.5, 4.2, 14.5, "y", 22.5),
    ]
    for cx, cy, cz, sx, sy, sz, ax, ang in canopy_ring:
        els.append(make_box(cx, cy, cz, sx, sy, sz, ax, ang, (cx, cy, cz), uv=(0, 0, 16, 10)))
    for i in range(6):
        ang = i * math.pi / 3.0
        mx, mz = 8 + 14.0 * math.cos(ang), 8 + 14.0 * math.sin(ang)
        my = 10.0 + (i % 3) * 5.0
        els.append(make_box(mx, my, mz, 2.2, 2.2, 2.2, "y", 45, (mx, my, mz), uv=(6, 0, 10, 4)))
    return els


def build_ranger_bear_trap() -> List[dict]:
    els = []
    add_ring_segments(els, 6.2, radius=11.5, thick_r=2.8, thick_y=2.2, n_seg=8, plane="xz", uv=(0, 8, 16, 16))
    for i in range(8):
        ang = i * math.pi / 4.0
        r = 10.6
        fx, fz = 8 + r * math.cos(ang), 8 + r * math.sin(ang)
        ax = "z" if abs(math.cos(ang)) >= abs(math.sin(ang)) else "x"
        sign = 1 if (math.cos(ang) if ax == "z" else -math.sin(ang)) > 0 else -1
        els.append(make_box(fx, 9.2, fz, 2.2, 5.2, 2.2, ax, sign * 22.5, (fx, 9.2, fz), uv=(0, 0, 16, 8)))
    els.append(make_box(8, 6.2, 8, 21.0, 1.4, 2.2, "y", 0, (8, 6.2, 8), uv=(0, 8, 16, 16)))
    els.append(make_box(8, 6.2, 8, 2.2, 1.4, 21.0, "y", 0, (8, 6.2, 8), uv=(0, 8, 16, 16)))
    els.append(make_box(8, 6.6, 8, 18.0, 1.2, 1.6, "y", 45, (8, 6.6, 8), uv=(0, 8, 16, 16)))
    els.append(make_box(8, 6.6, 8, 1.6, 1.2, 18.0, "y", 45, (8, 6.6, 8), uv=(0, 8, 16, 16)))
    els.append(make_box(8, 8.2, 8, 5.0, 3.6, 5.0, "y", 45, (8, 8.2, 8), uv=(4, 0, 12, 8)))
    els.append(make_box(8, 9.6, 8, 3.2, 3.2, 3.2, "x", 45, (8, 9.6, 8), uv=(4, 0, 12, 8)))
    return els


def build_paladin_consecration_cross() -> List[dict]:
    els = []
    els.append(make_box(8, 8.0, 8, 26.0, 2.4, 4.6, uv=(0, 0, 16, 16)))
    els.append(make_box(8, 8.0, 8, 4.6, 2.4, 28.0, uv=(0, 0, 16, 16)))
    els.append(make_box(8, 8.4, 8, 22.0, 3.8, 2.8, uv=(2, 2, 14, 14)))
    els.append(make_box(8, 8.4, 8, 2.8, 3.8, 24.0, uv=(2, 2, 14, 14)))
    for dx, dz in [(13.5, 0), (-13.5, 0), (0, 14.5), (0, -14.5)]:
        els.append(make_box(8 + dx, 8.2, 8 + dz, 4.8, 3.2, 4.8, "y", 45, (8 + dx, 8.2, 8 + dz), uv=(2, 2, 14, 14)))
    add_ring_segments(els, 7.6, radius=11.0, thick_r=2.2, thick_y=2.2, n_seg=8, plane="xz", uv=(0, 4, 16, 12))
    for dx, dz in [(7.2, 7.2), (-7.2, 7.2), (7.2, -7.2), (-7.2, -7.2)]:
        els.append(make_box(8 + dx, 8.4, 8 + dz, 5.4, 2.0, 2.0, "y", 45 if dx * dz > 0 else -45, (8 + dx, 8.4, 8 + dz), uv=(0, 0, 16, 8)))
    els.append(make_box(8, 9.6, 8, 4.6, 4.6, 4.6, "y", 45, (8, 9.6, 8), uv=(4, 0, 12, 8)))
    return els


def build_paladin_thorns_aegis() -> List[dict]:
    els = []
    els.append(make_box(8, 8, 8.8, 8.4, 8.4, 4.4, "z", 45, (8, 8, 8.8), uv=(2, 2, 14, 14)))
    els.append(make_box(8, 8, 9.6, 5.6, 5.6, 4.8, uv=(4, 4, 12, 12)))
    for i in range(6):
        ang = i * math.pi / 3.0
        px = 8 + 8.6 * math.cos(ang)
        py = 8 + 8.6 * math.sin(ang)
        ax = "y" if abs(math.cos(ang)) >= abs(math.sin(ang)) else "x"
        tilt = 22.5 if (math.cos(ang) if ax == "y" else -math.sin(ang)) > 0 else -22.5
        els.append(make_box(px, py, 7.6, 7.2, 7.2, 2.6, ax, tilt, (px, py, 7.6), uv=(0, 0, 16, 16)))
        px2 = 8 + 5.8 * math.cos(ang)
        py2 = 8 + 5.8 * math.sin(ang)
        els.append(make_box(px2, py2, 8.6, 4.8, 4.8, 2.2, "z", 45, (px2, py2, 8.6), uv=(2, 2, 14, 14)))
    for i in range(6):
        ang = i * math.pi / 3.0 + math.pi / 6.0
        tx = 8 + 12.6 * math.cos(ang)
        ty = 8 + 12.6 * math.sin(ang)
        els.append(make_box(tx, ty, 7.0, 3.6, 3.6, 3.2, "z", 45, (tx, ty, 7.0), uv=(0, 0, 16, 8)))
    return els


def build_paladin_holy_crown() -> List[dict]:
    els = []
    add_ring_segments(els, 5.0, radius=10.5, thick_r=2.4, thick_y=3.2, n_seg=8, plane="xz", uv=(0, 8, 16, 16))
    for i in range(8):
        ang = i * math.pi / 4.0
        r = 10.6
        sx, sz = 8 + r * math.cos(ang), 8 + r * math.sin(ang)
        tall = (i % 2 == 0)
        h = 9.2 if tall else 6.2
        w = 3.2 if tall else 2.4
        ax = "z" if abs(math.cos(ang)) >= abs(math.sin(ang)) else "x"
        sign = -1 if (math.cos(ang) if ax == "z" else -math.sin(ang)) > 0 else 1
        els.append(make_box(sx, 6.2 + h / 2.0, sz, w, h, w, ax, sign * 22.5, (sx, 6.2 + h / 2.0, sz), uv=(0, 0, 16, 10)))
    for i in range(8):
        ang = i * math.pi / 4.0
        r = 11.4
        jx, jz = 8 + r * math.cos(ang), 8 + r * math.sin(ang)
        jy = 16.4 if i % 2 == 0 else 13.4
        els.append(make_box(jx, jy, jz, 2.2, 2.8, 2.2, "y", 45, (jx, jy, jz), uv=(4, 0, 12, 8)))
    return els


def build_priest_healing_cross() -> List[dict]:
    els = []
    els.append(make_box(8, 8, 8, 4.6, 20.0, 2.8, uv=(0, 0, 16, 16)))
    els.append(make_box(8, 8, 8, 20.0, 4.6, 2.8, uv=(0, 0, 16, 16)))
    els.append(make_box(8, 8, 8, 2.8, 17.5, 4.4, uv=(2, 2, 14, 14)))
    els.append(make_box(8, 8, 8, 17.5, 2.8, 4.4, uv=(2, 2, 14, 14)))
    for dx, dy in [(0, 10.4), (0, -10.4), (10.4, 0), (-10.4, 0)]:
        els.append(make_box(8 + dx, 8 + dy, 8, 3.6, 3.6, 3.2, "z", 45, (8 + dx, 8 + dy, 8), uv=(2, 2, 14, 14)))
    els.append(make_box(8, 8, 8, 4.8, 4.8, 5.2, "z", 45, (8, 8, 8), uv=(4, 0, 12, 8)))
    add_ring_segments(els, 8.0, radius=13.5, thick_r=1.8, thick_y=2.2, n_seg=8, plane="xy", uv=(0, 4, 16, 12))
    for dx, dy in [(9.5, 9.5), (-9.5, 9.5), (9.5, -9.5), (-9.5, -9.5)]:
        els.append(make_box(8 + dx, 8 + dy, 8, 2.4, 2.4, 2.4, "z", 45, (8 + dx, 8 + dy, 8), uv=(4, 0, 12, 8)))
    return els


def build_priest_holy_pillar() -> List[dict]:
    els = []
    add_ring_segments(els, 8.0, radius=9.2, thick_r=1.4, thick_y=44.0, n_seg=8, plane="xz", uv=(0, 0, 16, 16))
    els.append(make_box(8, 8, 8, 5.6, 44.0, 5.6, "y", 0, (8, 8, 8), uv=(4, 0, 12, 16)))
    els.append(make_box(8, 8, 8, 5.6, 44.0, 5.6, "y", 45, (8, 8, 8), uv=(4, 0, 12, 16)))
    for i in range(8):
        t = i / 7.0
        y = -11.0 + t * 38.0
        ang = i * (math.pi / 2.0)
        r = 11.4
        rx, rz = 8 + r * math.cos(ang), 8 + r * math.sin(ang)
        ax = "z" if i % 2 == 0 else "x"
        els.append(make_box(rx, y, rz, 2.4, 8.5, 5.2, ax, 45 if i % 4 < 2 else -45, (rx, y, rz), uv=(0, 0, 16, 16)))
    for y_ring in (-12.5, 28.5):
        els.append(make_box(8, y_ring, 8, 22.0, 2.2, 6.0, "y", 0, (8, y_ring, 8), uv=(0, 4, 16, 12)))
        els.append(make_box(8, y_ring, 8, 6.0, 2.2, 22.0, "y", 0, (8, y_ring, 8), uv=(0, 4, 16, 12)))
    return els


def build_battlemage_spirit_blade() -> List[dict]:
    els = []
    for cy, w, h, d in [(4.0, 5.6, 10.0, 2.6), (13.0, 5.0, 10.0, 2.4), (21.0, 4.2, 8.0, 2.0), (27.0, 2.8, 6.0, 1.6)]:
        els.append(make_box(8, cy, 8, w, h, d, uv=(2, 0, 14, 16)))
    els.append(make_box(8, 12.5, 8, 2.2, 26.0, 3.6, uv=(5, 0, 11, 16)))
    els.append(make_box(8, 29.5, 8, 2.6, 4.2, 2.0, "z", 45, (8, 29.5, 8), uv=(4, 0, 12, 8)))
    els.append(make_box(8, -1.5, 8, 14.0, 2.8, 3.4, uv=(0, 8, 16, 16)))
    els.append(make_box(14.8, -0.2, 8, 5.2, 2.4, 2.8, "z", 22.5, (14.8, -0.2, 8), uv=(0, 8, 16, 16)))
    els.append(make_box(1.2, -0.2, 8, 5.2, 2.4, 2.8, "z", -22.5, (1.2, -0.2, 8), uv=(0, 8, 16, 16)))
    els.append(make_box(8, -1.5, 8, 4.4, 4.4, 4.4, "z", 45, (8, -1.5, 8), uv=(4, 0, 12, 8)))
    els.append(make_box(11.6, 1.2, 8, 2.4, 3.6, 2.2, "z", -22.5, (11.6, 1.2, 8), uv=(2, 2, 14, 14)))
    els.append(make_box(4.4, 1.2, 8, 2.4, 3.6, 2.2, "z", 22.5, (4.4, 1.2, 8), uv=(2, 2, 14, 14)))
    els.append(make_box(8, -7.2, 8, 2.4, 9.2, 2.4, uv=(4, 8, 12, 16)))
    els.append(make_box(8, -7.2, 8, 3.2, 3.2, 3.2, "y", 45, (8, -7.2, 8), uv=(2, 2, 14, 14)))
    els.append(make_box(8, -12.6, 8, 4.0, 4.0, 4.0, "z", 45, (8, -12.6, 8), uv=(4, 0, 12, 8)))
    for side in (-1, 1):
        els.append(make_box(8 + side * 6.2, 10.0, 8, 1.8, 5.2, 1.8, "z", side * -22.5, (8 + side * 6.2, 10.0, 8), uv=(0, 0, 16, 8)))
        els.append(make_box(8 + side * 5.2, 19.0, 8, 1.6, 4.4, 1.6, "z", side * -22.5, (8 + side * 5.2, 19.0, 8), uv=(0, 0, 16, 8)))
    return els


def build_battlemage_rune_mirror() -> List[dict]:
    els = []
    add_ring_segments(els, 8.0, radius=13.0, thick_r=2.6, thick_y=3.2, n_seg=8, plane="xy", uv=(0, 8, 16, 16))
    add_ring_segments(els, 8.0, radius=8.6, thick_r=1.8, thick_y=4.4, n_seg=8, plane="xy", uv=(0, 0, 16, 8))
    els.append(make_box(8, 8, 8, 16.0, 16.0, 1.4, "z", 45, (8, 8, 8), uv=(2, 2, 14, 14)))
    els.append(make_box(8, 8, 8, 6.2, 6.2, 5.6, "z", 45, (8, 8, 8), uv=(4, 0, 12, 8)))
    els.append(make_box(8, 8, 8, 5.4, 5.4, 6.2, "x", 45, (8, 8, 8), uv=(4, 0, 12, 8)))
    for dx, dy in [(0, 15.2), (0, -15.2), (15.2, 0), (-15.2, 0)]:
        els.append(make_box(8 + dx, 8 + dy, 8, 3.6, 3.6, 3.8, "z", 45, (8 + dx, 8 + dy, 8), uv=(2, 2, 14, 14)))
    return els


def build_battlemage_spatial_rift() -> List[dict]:
    els = []
    for cx, cy, cz, sx, sy, sz, ang in [
        (8.0, 8.0, 8.0, 7.6, 14.0, 3.6, 0),
        (8.4, 16.0, 8.0, 5.6, 9.0, 3.0, -22.5),
        (7.6, 0.0, 8.0, 5.6, 9.0, 3.0, -22.5),
        (9.2, 22.5, 8.0, 3.2, 6.5, 2.4, 22.5),
        (6.8, -6.5, 8.0, 3.2, 6.5, 2.4, 22.5),
        (8.0, 8.0, 8.0, 5.2, 18.0, 5.2, 0),
    ]:
        els.append(make_box(cx, cy, cz, sx, sy, sz, "z", ang, (cx, cy, cz), uv=(0, 8, 16, 16)))
    for side in (-1, 1):
        for dy, dx, dz, sy, ang in [
            (0.0, 5.8, 1.8, 10.5, 22.5),
            (8.5, 4.8, -1.8, 8.5, -22.5),
            (-8.5, 4.8, -1.8, 8.5, 22.5),
            (15.5, 3.2, 1.4, 6.5, 45.0),
            (-15.5, 3.2, 1.4, 6.5, -45.0),
        ]:
            els.append(make_box(8 + side * dx, 8 + dy, 8 + dz, 2.4, sy, 3.2, "z", side * ang, (8 + side * dx, 8 + dy, 8 + dz), uv=(0, 0, 16, 8)))
    for dx, dy, dz in [(9.8, 5.0, 3.6), (-9.8, -5.0, 3.6), (8.6, -11.0, -3.2), (-8.6, 11.0, -3.2), (7.0, 18.0, 2.4), (-7.0, -18.0, -2.4)]:
        els.append(make_box(8 + dx, 8 + dy, 8 + dz, 2.4, 3.6, 2.4, "y", 45, (8 + dx, 8 + dy, 8 + dz), uv=(4, 0, 12, 8)))
    return els


def build_assassin_shadow_wisps() -> List[dict]:
    els = []
    for k in range(4):
        base_ang = k * (math.pi / 2.0)
        y_orb = 8.0 + (4.5 if k % 2 == 0 else -4.5)
        r = 10.5
        ox, oz = 8 + r * math.cos(base_ang), 8 + r * math.sin(base_ang)
        els.append(make_box(ox, y_orb, oz, 4.6, 4.6, 4.6, "y", 45, (ox, y_orb, oz), uv=(2, 0, 14, 10)))
        els.append(make_box(ox, y_orb, oz, 4.2, 4.2, 4.2, "x", 45, (ox, y_orb, oz), uv=(2, 0, 14, 10)))
        for s in range(1, 5):
            ta = base_ang - s * 0.34
            tr = r - s * 0.6
            tx, tz = 8 + tr * math.cos(ta), 8 + tr * math.sin(ta)
            ty = y_orb + (s * 1.1 if k % 2 == 0 else -s * 1.1)
            w = max(1.6, 3.8 - s * 0.5)
            els.append(make_box(tx, ty, tz, w, w, 4.2, "y", 45 if s % 2 else 22.5, (tx, ty, tz), uv=(0, 6, 16, 16)))
    return els


def build_assassin_venom_edge() -> List[dict]:
    els = []
    n = 14
    for i in range(n):
        t = (i / (n - 1)) * 2.0 - 1.0
        ang = t * (math.pi * 0.62)
        r = 14.5
        x = 8.0 + r * math.sin(ang)
        z = 8.0 - r * math.cos(ang) + 4.0
        env = math.cos(t * math.pi * 0.45)
        w_chord = 5.4 * (0.65 + 0.35 * env)
        d_blade = 5.6 * (0.35 + 0.65 * env)
        h_blade = 2.6 * (0.45 + 0.55 * env)
        deg = math.degrees(ang)
        q = round(deg / 90.0) % 4
        rem = ((deg - q * 90.0 + 180.0) % 360.0) - 180.0
        sx, sz = (w_chord, d_blade) if q % 2 == 0 else (d_blade, w_chord)
        els.append(make_box(x, 8.0, z, sx, h_blade, sz, "y", snap_angle(-rem), (x, 8.0, z), uv=(0, 0, 16, 16)))
    for i in range(8):
        t = (i / 7.0) * 1.8 - 0.9
        ang = t * (math.pi * 0.60)
        r = 18.2
        x = 8.0 + r * math.sin(ang)
        z = 8.0 - r * math.cos(ang) + 4.0
        y = 8.0 + (1.6 if i % 2 == 0 else -1.6)
        els.append(make_box(x, y, z, 2.4, 1.8, 3.2, "y", 45 if i % 2 else -45, (x, y, z), uv=(2, 0, 14, 8)))
    return els


def build_assassin_hunter_eye() -> List[dict]:
    els = []
    for dx, dy, sx, sy, ang in [
        (0.0, 9.2, 9.0, 2.4, 0), (0.0, -9.2, 9.0, 2.4, 0),
        (7.5, 5.4, 8.2, 2.2, -22.5), (-7.5, 5.4, 8.2, 2.2, 22.5),
        (7.5, -5.4, 8.2, 2.2, 22.5), (-7.5, -5.4, 8.2, 2.2, -22.5),
        (13.2, 0.0, 4.2, 4.2, 45), (-13.2, 0.0, 4.2, 4.2, 45),
    ]:
        els.append(make_box(8 + dx, 8 + dy, 8.0, sx, sy, 3.2, "z", ang, (8 + dx, 8 + dy, 8.0), uv=(0, 8, 16, 16)))
    add_ring_segments(els, 8.0, radius=6.2, thick_r=1.8, thick_y=3.8, n_seg=8, plane="xy", uv=(0, 0, 16, 8))
    els.append(make_box(8, 8, 8, 2.2, 9.2, 5.0, uv=(5, 0, 11, 16)))
    els.append(make_box(8, 8, 8, 3.8, 3.8, 4.6, "z", 45, (8, 8, 8), uv=(4, 0, 12, 8)))
    for dx, dy, sx, sy in [(0, 13.6, 2.0, 5.2), (0, -13.6, 2.0, 5.2), (16.8, 0, 5.2, 2.0), (-16.8, 0, 5.2, 2.0)]:
        els.append(make_box(8 + dx, 8 + dy, 8, sx, sy, 2.6, uv=(0, 0, 16, 8)))
    return els


def build_assassin_shadow_clone() -> List[dict]:
    els = []
    els.append(make_box(8, 20.5, 8.0, 7.6, 7.6, 7.6, uv=(0, 8, 16, 16)))
    els.append(make_box(8, 23.8, 8.6, 6.4, 3.6, 7.2, "x", -22.5, (8, 23.8, 8.6), uv=(0, 8, 16, 16)))
    els.append(make_box(8, 21.8, 11.4, 5.2, 5.6, 3.6, "x", 22.5, (8, 21.8, 11.4), uv=(0, 8, 16, 16)))
    els.append(make_box(6.2, 20.6, 4.0, 2.0, 1.4, 1.2, "z", -22.5, (6.2, 20.6, 4.0), uv=(4, 0, 12, 4)))
    els.append(make_box(9.8, 20.6, 4.0, 2.0, 1.4, 1.2, "z", 22.5, (9.8, 20.6, 4.0), uv=(4, 0, 12, 4)))
    els.append(make_box(8, 14.2, 8.0, 13.6, 5.4, 6.8, uv=(0, 8, 16, 16)))
    els.append(make_box(14.0, 12.2, 8.2, 4.2, 9.6, 5.4, "z", -22.5, (14.0, 12.2, 8.2), uv=(0, 8, 16, 16)))
    els.append(make_box(2.0, 12.2, 8.2, 4.2, 9.6, 5.4, "z", 22.5, (2.0, 12.2, 8.2), uv=(0, 8, 16, 16)))
    els.append(make_box(8, 7.2, 8.0, 9.6, 10.5, 5.8, uv=(0, 6, 16, 16)))
    els.append(make_box(8, 4.0, 11.4, 11.0, 14.0, 2.8, "x", 22.5, (8, 4.0, 11.4), uv=(0, 6, 16, 16)))
    els.append(make_box(8, -1.8, 7.6, 10.8, 9.0, 6.4, "y", 45, (8, -1.8, 7.6), uv=(0, 6, 16, 16)))
    for dx, dz, ax, ang in [(4.8, 1.0, "z", -22.5), (-4.8, 1.0, "z", 22.5), (0, 4.8, "x", 22.5), (0, -3.6, "x", -22.5)]:
        els.append(make_box(8 + dx, -5.8, 8 + dz, 3.8, 8.2, 3.2, ax, ang, (8 + dx, -5.8, 8 + dz), uv=(0, 4, 16, 16)))
    for i in range(6):
        ang = i * math.pi / 3.0
        mx, mz = 8 + 9.2 * math.cos(ang), 8 + 9.2 * math.sin(ang)
        my = -3.0 + (i % 3) * 5.2
        els.append(make_box(mx, my, mz, 2.2, 5.2, 2.2, "y", 45, (mx, my, mz), uv=(0, 0, 16, 8)))
    return els


def build_destruction_flame_vortex() -> List[dict]:
    els = []
    for t_idx, (y_base, r, w_seg, h_seg) in enumerate([(-7.0, 5.6, 4.4, 7.2), (4.5, 9.6, 5.6, 8.8), (17.0, 13.8, 7.2, 9.6)]):
        for i in range(8):
            ang = i * (math.pi / 4.0) + t_idx * 0.35
            fx = 8.0 + r * math.cos(ang)
            fz = 8.0 + r * math.sin(ang)
            fy = y_base + (i % 4) * 1.4
            ax = "z" if abs(math.cos(ang)) >= abs(math.sin(ang)) else "x"
            sign = -1 if (math.cos(ang) if ax == "z" else -math.sin(ang)) > 0 else 1
            els.append(make_box(fx, fy, fz, w_seg if ax == "x" else 2.2, h_seg, w_seg if ax == "z" else 2.2, ax, sign * 22.5, (fx, fy, fz), uv=(0, 0, 16, 16)))
    els.append(make_box(8, -5.0, 8, 4.2, 12.0, 4.2, "y", 45, (8, -5.0, 8), uv=(4, 0, 12, 12)))
    els.append(make_box(8, 6.0, 8, 5.8, 13.0, 5.8, "y", 0, (8, 6.0, 8), uv=(4, 0, 12, 12)))
    els.append(make_box(8, 17.5, 8, 7.4, 12.0, 7.4, "y", 45, (8, 17.5, 8), uv=(4, 0, 12, 12)))
    els.append(make_box(8, 25.0, 8, 10.0, 4.2, 10.0, "y", 22.5, (8, 25.0, 8), uv=(2, 0, 14, 8)))
    return els


MODEL_BUILDERS = {
    "meteor_fire": build_meteor_fire,
    "destruction_thunder_lance": build_destruction_thunder_lance,
    "phoenix_flame": build_phoenix_flame,
    "comet_arcane": build_comet_arcane,
    "shockwave_ring": build_shockwave_ring,
    "priest_tree_of_life": build_priest_tree_of_life,
    "ranger_bear_trap": build_ranger_bear_trap,
    "paladin_consecration_cross": build_paladin_consecration_cross,
    "paladin_thorns_aegis": build_paladin_thorns_aegis,
    "paladin_holy_crown": build_paladin_holy_crown,
    "priest_healing_cross": build_priest_healing_cross,
    "priest_holy_pillar": build_priest_holy_pillar,
    "battlemage_spirit_blade": build_battlemage_spirit_blade,
    "battlemage_rune_mirror": build_battlemage_rune_mirror,
    "battlemage_spatial_rift": build_battlemage_spatial_rift,
    "assassin_shadow_wisps": build_assassin_shadow_wisps,
    "assassin_venom_edge": build_assassin_venom_edge,
    "assassin_hunter_eye": build_assassin_hunter_eye,
    "assassin_shadow_clone": build_assassin_shadow_clone,
    "destruction_flame_vortex": build_destruction_flame_vortex,
}

TEXTURE_SPECS = {
    "meteor_fire": ((255, 250, 210), (255, 130, 20), (200, 35, 10), (42, 18, 22), "magma"),
    "destruction_thunder_lance": ((245, 252, 255), (90, 220, 255), (145, 70, 255), (38, 16, 95), "lightning"),
    "phoenix_flame": ((255, 252, 220), (255, 180, 35), (245, 75, 15), (120, 20, 10), "feather_flame"),
    "comet_arcane": ((235, 255, 255), (65, 225, 255), (150, 80, 255), (40, 20, 105), "stardust"),
    "shockwave_ring": ((245, 255, 255), (105, 225, 255), (60, 140, 255), (25, 55, 140), "ripple"),
    "priest_tree_of_life": ((255, 252, 210), (110, 245, 165), (45, 195, 115), (185, 145, 45), "spirit_tree"),
    "ranger_bear_trap": ((225, 255, 235), (55, 240, 145), (30, 145, 95), (48, 62, 68), "rune_steel"),
    "paladin_consecration_cross": ((255, 252, 225), (255, 215, 75), (235, 155, 25), (130, 75, 15), "holy_gold"),
    "paladin_thorns_aegis": ((255, 248, 205), (255, 190, 45), (225, 115, 15), (115, 50, 10), "hex_aegis"),
    "paladin_holy_crown": ((255, 255, 245), (255, 225, 110), (235, 175, 45), (140, 95, 25), "holy_gold"),
    "priest_healing_cross": ((255, 255, 250), (255, 230, 150), (155, 245, 205), (90, 160, 130), "holy_gold"),
    "priest_holy_pillar": ((255, 255, 240), (255, 230, 120), (245, 185, 55), (120, 85, 25), "beam"),
    "battlemage_spirit_blade": ((240, 255, 255), (75, 225, 255), (45, 130, 255), (25, 55, 145), "crystal"),
    "battlemage_rune_mirror": ((240, 252, 255), (95, 215, 255), (165, 105, 255), (55, 35, 120), "mirror"),
    "battlemage_spatial_rift": ((230, 250, 255), (225, 60, 255), (65, 225, 255), (24, 8, 52), "rift"),
    "assassin_shadow_wisps": ((255, 210, 220), (235, 40, 95), (145, 35, 195), (32, 10, 52), "shadow_flame"),
    "assassin_venom_edge": ((235, 255, 200), (70, 255, 110), (20, 185, 95), (14, 65, 38), "venom"),
    "assassin_hunter_eye": ((255, 240, 200), (255, 55, 55), (235, 165, 35), (85, 12, 20), "eye"),
    "assassin_shadow_clone": ((255, 85, 110), (140, 45, 215), (75, 25, 135), (24, 10, 44), "phantom"),
    "destruction_flame_vortex": ((255, 252, 215), (255, 150, 25), (235, 50, 12), (95, 15, 12), "vortex"),
}


def generate_animated_texture(name: str) -> bytes:
    core, mid, edge, dark, style = TEXTURE_SPECS[name]
    W, H, N = 128, 128, 8
    y_idx, x_idx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = x_idx / W, y_idx / H
    cx, cy = (u - 0.5) * 2.0, (v - 0.5) * 2.0
    rad = np.sqrt(cx * cx + cy * cy)
    ang = np.arctan2(cy, cx)
    strip = Image.new("RGBA", (W, H * N), (0, 0, 0, 0))
    for f in range(N):
        phase = 2.0 * math.pi * f / N
        w1 = 0.5 + 0.5 * np.sin(u * 6.0 * math.pi + v * 4.0 * math.pi + phase)
        w2 = 0.5 + 0.5 * np.cos(u * 10.0 * math.pi - v * 8.0 * math.pi - phase)
        w3 = 0.5 + 0.5 * np.sin(rad * 12.0 - phase + 2.0 * ang)
        if style == "magma":
            cracks = np.power(np.abs(np.sin(u * 12.0 + 0.7 * np.sin(v * 10.0 + phase)) * np.cos(v * 11.0 - phase)), 0.35)
            flame_zone = np.clip(1.0 - v * 1.4, 0.0, 1.0)
            heat = np.clip(0.55 * flame_zone + 0.45 * (1.0 - cracks) + 0.25 * w3, 0.0, 1.0)
            alpha = np.clip(210 + 45 * heat - 90 * np.maximum(0.0, rad - 0.85), 140, 255)
        elif style == "lightning":
            bolt = np.exp(-np.abs(cx + 0.28 * np.sin(v * 14.0 + phase) + 0.12 * np.sin(v * 28.0 - 2 * phase)) * 11.0)
            bolt2 = np.exp(-np.abs(cx - 0.35 * np.cos(v * 11.0 - phase)) * 13.0)
            heat = np.clip(bolt * 1.15 + bolt2 * 0.7 + 0.25 * w1, 0.0, 1.0)
            alpha = np.clip(115 + 140 * heat, 110, 255)
        elif style == "feather_flame":
            vane = 0.5 + 0.5 * np.sin((u * 16.0 - np.abs(cy) * 6.0) * math.pi + phase)
            grad = np.clip(1.15 - rad * 0.85, 0.0, 1.0)
            heat = np.clip(0.65 * grad + 0.35 * vane * (0.5 + 0.5 * w2), 0.0, 1.0)
            alpha = np.clip(145 + 110 * heat, 130, 255)
        elif style == "stardust":
            stars = np.power(np.maximum(0.0, np.sin(u * 24.0 + phase) * np.sin(v * 24.0 - phase)), 6.0)
            heat = np.clip(0.65 * (1.0 - 0.55 * rad) + 0.3 * w3 + 0.8 * stars, 0.0, 1.0)
            alpha = np.clip(150 + 105 * heat, 135, 255)
        elif style == "ripple":
            ring_wave = 0.5 + 0.5 * np.sin(v * 10.0 * math.pi - phase)
            edge_fade = np.sin(np.clip(v, 0.0, 1.0) * math.pi)
            heat = np.clip(0.6 * ring_wave + 0.4 * w1, 0.0, 1.0)
            alpha = np.clip(95 + 160 * (0.45 + 0.55 * edge_fade) * (0.5 + 0.5 * heat), 115, 255)
        elif style == "spirit_tree":
            foliage = np.clip((0.62 - v) * 4.0, 0.0, 1.0)
            veins = 0.5 + 0.5 * np.sin(u * 14.0 * math.pi + np.sin(v * 8.0 + phase) * 2.0)
            heat = np.clip(0.45 + 0.35 * veins * foliage + 0.25 * w3, 0.0, 1.0)
            alpha = np.clip(175 + 80 * heat, 165, 255)
        elif style == "rune_steel":
            rune = np.exp(-np.abs(np.sin(u * 8.0 * math.pi) * np.sin(v * 8.0 * math.pi)) * 8.0)
            top_glow = np.clip((0.55 - v) * 3.0, 0.0, 1.0)
            heat = np.clip(0.2 + 0.65 * top_glow + 0.45 * rune * (0.6 + 0.4 * math.sin(phase)), 0.0, 1.0)
            alpha = np.full_like(heat, 245.0)
        elif style == "hex_aegis":
            hx = np.abs(np.sin(u * 9.0 * math.pi) + np.sin((u * 4.5 + v * 7.8) * math.pi))
            grid = np.exp(-hx * 3.2)
            heat = np.clip(0.45 * (1.0 - 0.5 * rad) + 0.55 * grid * (0.7 + 0.3 * np.sin(phase + rad * 4.0)) + 0.2 * w1, 0.0, 1.0)
            alpha = np.clip(170 + 85 * heat, 160, 255)
        elif style == "beam":
            streaks = 0.5 + 0.5 * np.sin(u * 14.0 * math.pi + 0.6 * np.sin(v * 6.0 * math.pi - phase))
            core_x = np.exp(-cx * cx * 2.4)
            heat = np.clip(0.55 * core_x + 0.45 * streaks * (0.6 + 0.4 * w2), 0.0, 1.0)
            alpha = np.clip(125 + 130 * heat, 120, 255)
        elif style == "crystal":
            facet = 0.5 + 0.5 * np.sin((u * 8.0 + v * 4.0) * math.pi) * np.cos((u * 4.0 - v * 8.0) * math.pi)
            shimmer = np.exp(-((v - ((f / N) % 1.0)) ** 2) * 18.0)
            heat = np.clip(0.45 + 0.35 * facet + 0.45 * shimmer, 0.0, 1.0)
            alpha = np.clip(185 + 70 * heat, 175, 255)
        elif style == "mirror":
            rings = 0.5 + 0.5 * np.cos(rad * 14.0 - phase)
            oct_glow = 0.5 + 0.5 * np.cos(ang * 8.0 + phase)
            heat = np.clip(0.45 * rings + 0.35 * oct_glow * (1.0 - 0.4 * rad) + 0.3 * (1.0 - rad), 0.0, 1.0)
            alpha = np.clip(165 + 90 * heat, 155, 255)
        elif style == "rift":
            edge_zone = np.clip((0.55 - v) * 3.5, 0.0, 1.0)
            crackle = np.exp(-np.abs(np.sin(u * 10.0 * math.pi + np.sin(v * 12.0 + phase))) * 6.0)
            heat = np.clip(0.15 + 0.65 * edge_zone + 0.55 * crackle * (0.5 + 0.5 * w2), 0.0, 1.0)
            alpha = np.clip(185 + 70 * heat, 175, 255)
        elif style == "shadow_flame":
            swirl = 0.5 + 0.5 * np.sin(rad * 10.0 - 3.0 * ang - phase)
            heat = np.clip(0.55 * (1.0 - 0.6 * rad) + 0.45 * swirl, 0.0, 1.0)
            alpha = np.clip(155 + 100 * heat, 145, 255)
        elif style == "venom":
            flow = 0.5 + 0.5 * np.sin(u * 10.0 * math.pi - phase + 2.0 * np.sin(v * 8.0))
            edge_sharp = np.exp(-((v - 0.25) ** 2) * 14.0)
            heat = np.clip(0.5 * flow + 0.55 * edge_sharp + 0.2 * w2, 0.0, 1.0)
            alpha = np.clip(150 + 105 * heat, 140, 255)
        elif style == "eye":
            iris = 0.5 + 0.5 * np.sin(ang * 12.0 + phase) * np.exp(-((rad - 0.45) ** 2) * 10.0)
            heat = np.clip(0.45 * (1.0 - 0.5 * rad) + 0.55 * iris + 0.25 * w1, 0.0, 1.0)
            alpha = np.clip(195 + 60 * heat, 185, 255)
        elif style == "phantom":
            eye_band = np.clip((0.28 - v) * 8.0, 0.0, 1.0)
            mist = 0.5 + 0.5 * np.sin(u * 8.0 * math.pi + np.cos(v * 6.0 * math.pi - phase) * 2.0)
            heat = np.clip(0.2 + 0.8 * eye_band + 0.35 * mist, 0.0, 1.0)
            alpha = np.clip(165 + 90 * eye_band + 45 * mist, 150, 255)
        elif style == "vortex":
            helix = 0.5 + 0.5 * np.sin((u * 8.0 + v * 6.0) * math.pi - phase)
            heat = np.clip(0.5 * helix + 0.35 * (1.0 - 0.5 * rad) + 0.25 * w2, 0.0, 1.0)
            alpha = np.clip(145 + 110 * heat, 135, 255)
        else:
            rays = 0.5 + 0.5 * np.cos(ang * 8.0 + phase)
            sheen = 0.5 + 0.5 * np.sin((u + v) * 6.0 * math.pi - phase)
            heat = np.clip(0.55 * (1.0 - 0.45 * rad) + 0.25 * rays + 0.25 * sheen, 0.0, 1.0)
            alpha = np.clip(185 + 70 * heat, 175, 255)

        rgb = np.zeros((H, W, 3), dtype=np.float32)
        c0, c1, c2, c3 = [np.array(c, dtype=np.float32) for c in (dark, edge, mid, core)]
        h = np.clip(heat, 0.0, 1.0)
        for ch in range(3):
            v_ch = np.where(
                h < 0.33, c0[ch] + (c1[ch] - c0[ch]) * (h / 0.33),
                np.where(h < 0.68, c1[ch] + (c2[ch] - c1[ch]) * ((h - 0.33) / 0.35),
                         c2[ch] + (c3[ch] - c2[ch]) * ((h - 0.68) / 0.32)),
            )
            rgb[:, :, ch] = np.clip(v_ch, 0, 255)
        rgba = np.dstack([rgb.astype(np.uint8), np.clip(alpha, 0, 255).astype(np.uint8)])
        frame_img = Image.fromarray(rgba, mode="RGBA")
        bloom = frame_img.filter(ImageFilter.GaussianBlur(radius=1.2))
        frame_img = Image.blend(frame_img, bloom, 0.22)
        strip.paste(frame_img, (0, f * H))

    buf = io.BytesIO()
    strip.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def build_v14_zip(input_zip: str, output_zip: str) -> Tuple[str, int, Dict[str, dict]]:
    remastered_entries: Dict[str, bytes] = {}
    stats = {}
    for name, builder in MODEL_BUILDERS.items():
        els = builder()
        base_m = wrap_model(name, els, light_emission=False)
        glow_m = wrap_model(name, els, light_emission=True)
        base_bytes = json.dumps(base_m, indent=2).encode("utf-8")
        glow_bytes = json.dumps(glow_m, indent=2).encode("utf-8")
        remastered_entries[f"assets/mota_rpg/models/item/vfx/{name}.json"] = base_bytes
        remastered_entries[f"overlay_v42/assets/mota_rpg/models/item/vfx/{name}.json"] = glow_bytes
        remastered_entries[f"overlay_v75/assets/mota_rpg/models/item/vfx/{name}.json"] = glow_bytes
        tex_png = generate_animated_texture(name)
        remastered_entries[f"assets/mota_rpg/textures/item/vfx/{name}.png"] = tex_png
        remastered_entries[f"assets/mota_rpg/textures/item/vfx/{name}.png.mcmeta"] = MCMETA_ANIM
        stats[name] = {"elements": len(base_m["elements"]), "tex_bytes": len(tex_png)}

    written = set()
    os.makedirs(os.path.dirname(os.path.abspath(output_zip)), exist_ok=True)
    with zipfile.ZipFile(input_zip, "r") as zin, zipfile.ZipFile(
        output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zout:
        for info in zin.infolist():
            fname = info.filename
            if fname in remastered_entries:
                zi = zipfile.ZipInfo(fname, date_time=FIXED_ZIP_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zout.writestr(zi, remastered_entries[fname])
                written.add(fname)
            elif fname == "pack.mcmeta":
                pm = json.loads(zin.read(fname).decode("utf-8"))
                pm["pack"]["description"] = (
                    "§6§l魔塔MC v14.0 §b全版本兼容(1.20.4–1.21.11)·全57款3D发光技能特效精修·3D弓箭精修"
                )
                zi = zipfile.ZipInfo(fname, date_time=FIXED_ZIP_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zout.writestr(zi, json.dumps(pm, ensure_ascii=False, indent=2).encode("utf-8"))
                written.add(fname)
            else:
                zout.writestr(info, zin.read(fname))
                written.add(fname)
        for fname in sorted(remastered_entries.keys()):
            if fname not in written:
                zi = zipfile.ZipInfo(fname, date_time=FIXED_ZIP_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zout.writestr(zi, remastered_entries[fname])

    with open(output_zip, "rb") as f:
        raw = f.read()
    return hashlib.sha1(raw).hexdigest(), len(raw), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    sha1, size, stats = build_v14_zip(args.input, args.output)
    print(f"V14_ZIP_OK size={size} sha1={sha1} remastered_unique={len(stats)}")


if __name__ == "__main__":
    main()
