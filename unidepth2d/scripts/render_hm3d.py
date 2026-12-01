"""Render metric RGB-D training frames from HM3D (Habitat-Matterport 3D) meshes for the b20dws student.

Why: every fix on existing data failed to decompress near depth (docs/V2C_RESULTS_*.md); the training
mix has almost no 0-2 m labels (own <1 m 2.7 %, NYU 0.3 %, SUN 0 %). HM3D is a TRAINING-only dataset
in the literature (never a zero-shot depth benchmark), so rendering it keeps every comparison clean.

What it renders (per scene, Windows-friendly: trimesh + pyrender, no habitat-sim):
  * camera at a walking phone height (floor + 1.1..1.6 m), pitch -25..+5 deg, roll +-5 deg
  * phone-like intrinsics: 640x480, fx = fy ~ U(440, 560) px (HFOV ~60-72 deg), principal point jitter
  * --near-frac of views are pushed toward the surface in front of the camera so the centre ends
    0.3..1.8 m away (doors, walls, furniture, stair edges) -> the 0-2 m regime the student is bad at
  * views rejected if > 3 % pixels have no mesh (holes / outside), if the camera is inside geometry
    (any pixel closer than 0.12 m), or if floor/ceiling can't be found (camera outside the building)
Depth is pyrender's linear (planar z) depth in metres = the trainer's convention.

Output: same layout and manifest schema as scripts/build_extra_gt.py, source name 'xhm3d'
(sorts after 'sun', so the nyu/own/sun val split stays bit-identical), is_gt = 1.

  python -m scripts.render_hm3d --hm3d-root Z:/Datasets/HM3D/train --per-scene 80 --max-scenes 800
  python -m scripts.render_hm3d --append-to Z:/Datasets/student_gt_extra/manifest_plus.csv   # merge rows
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import zlib

if os.environ.get("PYOPENGL_PLATFORM", None) == "":
    del os.environ["PYOPENGL_PLATFORM"]  # empty value breaks pyrender; unset = pyglet hidden window (Windows)

import cv2
import numpy as np

W, H = 640, 480
FIELDS = ["id", "source", "img", "depth", "conf", "is_gt", "dmin", "dmax", "fx", "fy", "cx", "cy"]
SRC = "xhm3d"


def look_pose(pos, yaw, pitch, roll):
    """camera-to-world, OpenGL camera (looks down -Z, +Y up), world Y-up (glTF / HM3D convention)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Ry @ Rx @ Rz
    T[:3, 3] = pos
    return T


def forward_vec(yaw):
    return np.array([-math.sin(yaw), 0.0, -math.cos(yaw)])


class Renderer:
    def __init__(self):
        import pyrender
        self.pr = pyrender
        self.r = pyrender.OffscreenRenderer(W, H)
        self.flags = pyrender.RenderFlags.FLAT  # HM3D textures carry baked lighting

    def render(self, scene, cam, pose, depth_only=False):
        node = scene.add(cam, pose=pose)
        try:
            if depth_only:
                d = self.r.render(scene, flags=self.flags | self.pr.RenderFlags.DEPTH_ONLY)
                return None, d
            c, d = self.r.render(scene, flags=self.flags)
            return c, d
        finally:
            scene.remove_node(node)


def probe(rd, scene, pos, direction):
    """centre-patch distance along +Y ('up') or -Y ('down') with a narrow camera; 0 = nothing hit."""
    cam = rd.pr.IntrinsicsCamera(fx=2000, fy=2000, cx=W / 2, cy=H / 2, znear=0.02, zfar=50)
    pitch = math.pi / 2 if direction == "up" else -math.pi / 2
    _, d = rd.render(scene, cam, look_pose(pos, 0.0, pitch, 0.0), depth_only=True)
    patch = d[H // 2 - 8:H // 2 + 8, W // 2 - 8:W // 2 + 8]
    v = patch[patch > 0]
    return float(np.median(v)) if v.size > 50 else 0.0


def render_scene(rd, glb, out_root, per_scene, near_frac, rng, max_tries):
    import trimesh
    tm = trimesh.load(glb, force="scene")
    scene = rd.pr.Scene.from_trimesh_scene(tm, bg_color=[0, 0, 0, 0], ambient_light=[1.0, 1.0, 1.0])
    lo, hi = tm.bounds
    sname = os.path.basename(os.path.dirname(glb)) or os.path.splitext(os.path.basename(glb))[0]
    rows, tries, n_near = [], 0, 0
    while len(rows) < per_scene and tries < max_tries:
        tries += 1
        p = np.array([rng.uniform(lo[0], hi[0]), rng.uniform(lo[1] + 0.3, hi[1] - 0.3), rng.uniform(lo[2], hi[2])])
        dn, up = probe(rd, scene, p, "down"), probe(rd, scene, p, "up")
        if dn <= 0 or up <= 0 or not (2.0 <= dn + up <= 4.5):
            continue  # outside the building, or in a void / stairwell shaft
        floor = p[1] - dn
        pos = np.array([p[0], floor + rng.uniform(1.1, 1.6), p[2]])
        if pos[1] >= p[1] + up - 0.25:
            continue
        yaw = rng.uniform(-math.pi, math.pi)
        pitch = math.radians(rng.uniform(-25, 5))
        roll = math.radians(rng.uniform(-5, 5))
        fx = rng.uniform(440, 560)
        cx, cy = W / 2 + rng.uniform(-8, 8), H / 2 + rng.uniform(-8, 8)
        cam = rd.pr.IntrinsicsCamera(fx=fx, fy=fx, cx=cx, cy=cy, znear=0.05, zfar=30.0)
        want_near = n_near < near_frac * per_scene
        if want_near:  # walk toward whatever is in front so it ends 0.3..1.8 m away
            _, d0 = rd.render(scene, cam, look_pose(pos, yaw, pitch, roll), depth_only=True)
            c = d0[H // 2 - 20:H // 2 + 20, W // 2 - 20:W // 2 + 20]
            c = c[c > 0]
            if c.size < 400:
                continue
            step = float(np.median(c)) - rng.uniform(0.3, 1.8)
            if step > 0:
                pos = pos + forward_vec(yaw) * step * math.cos(pitch)
        col, dep = rd.render(scene, cam, look_pose(pos, yaw, pitch, roll))
        valid = dep > 0
        if valid.mean() < 0.97 or dep[valid].min() < 0.12:
            continue  # holes / outside mesh / camera inside geometry
        med = float(np.median(dep[valid]))
        is_near = med < 2.0
        if want_near and not is_near:
            continue
        if not want_near and is_near and rng.random() < 0.5:
            continue  # keep the far share mostly 2-10 m
        n_near += int(is_near)
        sid = f"{SRC}_{sname}_{len(rows):04d}"
        img_d, dep_d = os.path.join(out_root, SRC, "images"), os.path.join(out_root, SRC, "depth_mm")
        os.makedirs(img_d, exist_ok=True)
        os.makedirs(dep_d, exist_ok=True)
        ip, dp = os.path.join(img_d, sid + ".jpg"), os.path.join(dep_d, sid + ".png")
        cv2.imwrite(ip, cv2.cvtColor(col[..., :3], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(dp, (np.clip(dep, 0, 20.0) * 1000.0).astype(np.uint16))
        rows.append([sid, SRC, ip, dp, "", 1, 0.2, 20.0, fx / W, fx / H, cx / W, cy / H])
    rd.r.delete()
    rd.__init__()  # fresh GL context per scene (avoids texture memory growth)
    return rows, tries, n_near


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hm3d-root", default="Z:/Datasets/HM3D/train")
    ap.add_argument("--out-root", default="Z:/Datasets/student_gt_extra")
    ap.add_argument("--per-scene", type=int, default=80)
    ap.add_argument("--near-frac", type=float, default=0.6)
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("--max-tries", type=int, default=3000)
    ap.add_argument("--rows-csv", default="Z:/Datasets/student_gt_extra/xhm3d_rows.csv")
    ap.add_argument("--append-to", default="", help="merge rows-csv into this manifest (writes <name>_hm3d.csv)")
    a = ap.parse_args()

    if a.append_to:
        base = list(csv.reader(open(a.append_to, newline="", encoding="utf-8")))
        new = list(csv.reader(open(a.rows_csv, newline="", encoding="utf-8")))
        assert base[0] == FIELDS and new[0] == FIELDS
        out = a.append_to.replace(".csv", "_hm3d.csv")
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerows(base)
            w.writerows([r for r in new[1:] if r[1] == SRC])
        print(f"wrote {out}: {len(base) - 1} + {len(new) - 1} rows")
        return

    glbs = sorted(g for g in glob.glob(os.path.join(a.hm3d_root, "*", "*.glb")) if ".basis." not in g)
    if a.max_scenes:
        glbs = glbs[:a.max_scenes]
    print(f"{len(glbs)} scenes under {a.hm3d_root}")
    done = set()
    if os.path.isfile(a.rows_csv):
        done = {r[0].rsplit("_", 1)[0] for r in csv.reader(open(a.rows_csv, encoding="utf-8")) if r and r[0] != "id"}
    os.makedirs(os.path.dirname(os.path.abspath(a.rows_csv)), exist_ok=True)
    fh = open(a.rows_csv, "a", newline="", encoding="utf-8")
    w = csv.writer(fh)
    if fh.tell() == 0:
        w.writerow(FIELDS)
    rd = Renderer()
    for i, g in enumerate(glbs):
        sname = os.path.basename(os.path.dirname(g))
        if f"{SRC}_{sname}" in done:
            continue
        rng = np.random.default_rng(zlib.crc32(sname.encode()))  # deterministic per scene
        try:
            rows, tries, n_near = render_scene(rd, g, a.out_root, a.per_scene, a.near_frac, rng, a.max_tries)
        except Exception as ex:  # a broken mesh must not stop the run
            print(f"[{i + 1}/{len(glbs)}] {sname}: FAILED {type(ex).__name__}: {ex}")
            rd = Renderer()
            continue
        w.writerows(rows)
        fh.flush()
        print(f"[{i + 1}/{len(glbs)}] {sname}: {len(rows)} views ({n_near} near) in {tries} tries")
    fh.close()


if __name__ == "__main__":
    main()
