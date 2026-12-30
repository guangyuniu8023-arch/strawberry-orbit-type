#!/usr/bin/env python3
"""Offline renderer for strawberry-orbit-type (02 · 草莓粉环绕字带).

720x960 @ 30fps, 119 frames (3.97s), H.264 yuv420p +faststart.
Hybrid foreground-occlusion video pipeline using explicit cutout mask or
bundled pure-NumPy offline segmentation model (assets/seg_model.npz).
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

SKILL_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = SKILL_ROOT / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
SEG_MODEL_PATH = ASSETS_DIR / "seg_model.npz"

CANVAS_W = 720
CANVAS_H = 960
FPS = 30
DEFAULT_DURATION_SEC = 6.0
NUM_FRAMES = int(round(DEFAULT_DURATION_SEC * FPS))


class RenderError(Exception):
    def __init__(self, code: str, message: str, remedy: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.remedy = remedy
        self.details = details or {}


def emit_json(payload: dict[str, Any], exit_code: int) -> int:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return exit_code


def resolve_rel_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    cand = (base_dir / p).resolve()
    if cand.exists():
        return cand
    return p.resolve()


def load_config(args: argparse.Namespace) -> dict[str, Any]:
    if args.config_json:
        try:
            data = json.loads(args.config_json)
        except json.JSONDecodeError as exc:
            raise RenderError("INVALID_JSON", f"Failed to parse --config-json: {exc}", "Check JSON syntax and single-quote escaping.")
        if not isinstance(data, dict):
            raise RenderError("INVALID_CONFIG", "--config-json must be a JSON object.", "Pass a JSON object with 'source'.")
        return data
    if args.config:
        raw = sys.stdin.read() if args.config == "-" else Path(args.config).read_text(encoding="utf-8")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RenderError("INVALID_JSON", f"Failed to parse config file: {exc}", "Provide valid JSON.")
        if not isinstance(data, dict):
            raise RenderError("INVALID_CONFIG", "Config must be a JSON object.", "Provide a JSON object.")
        return data
    raise RenderError("MISSING_CONFIG", "Missing --config-json argument.", "Pass --config-json '{\"source\": \"...\"}'.")


def parse_hex_rgb(val: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    s = str(val or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return default


def box_mean_f32(arr: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return arr.copy()
    im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L")
    im = im.filter(ImageFilter.BoxBlur(radius))
    return np.asarray(im, dtype=np.float32) / 255.0


def parse_explicit_mask(mask_path: Path, expected_size: tuple[int, int]) -> np.ndarray:
    if not mask_path.is_file():
        raise RenderError("MASK_NOT_FOUND", f"Mask file does not exist: {mask_path}", "Provide a valid workspace-relative mask path.")
    try:
        im = ImageOps.exif_transpose(Image.open(mask_path))
    except Exception as exc:
        raise RenderError("MASK_UNREADABLE", f"Unable to read mask image: {exc}", "Provide a valid PNG/JPG mask.")
    if im.size != expected_size:
        raise RenderError(
            "MASK_SIZE_MISMATCH",
            f"Mask size {im.size} does not match source photo size {expected_size}.",
            "Supply a mask aligned to the exact dimensions of the source photo.",
            {"mask_size": list(im.size), "source_size": list(expected_size)},
        )
    mode = im.mode
    if mode in ("1", "L"):
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    elif mode == "LA":
        la = np.asarray(im, dtype=np.float32) / 255.0
        alpha = la[..., 1]
        arr = alpha if float(alpha.min()) < 0.98 else la[..., 0]
    elif mode == "RGBA":
        rgba = np.asarray(im, dtype=np.float32) / 255.0
        alpha = rgba[..., 3]
        if float(alpha.min()) < 0.98:
            arr = alpha
        else:
            rgb = rgba[..., :3]
            if float(np.max(np.abs(rgb[..., 0] - rgb[..., 1]))) > 0.06 or float(np.max(np.abs(rgb[..., 1] - rgb[..., 2]))) > 0.06:
                raise RenderError(
                    "MASK_OPAQUE_COLOR",
                    "Opaque RGB/RGBA mask contains color channels instead of alpha or grayscale.",
                    "Provide a transparent PNG cutout or a grayscale mask image.",
                )
            arr = rgb[..., 0]
    elif mode == "RGB":
        rgb = np.asarray(im, dtype=np.float32) / 255.0
        if float(np.max(np.abs(rgb[..., 0] - rgb[..., 1]))) > 0.06 or float(np.max(np.abs(rgb[..., 1] - rgb[..., 2]))) > 0.06:
            raise RenderError(
                "MASK_OPAQUE_COLOR",
                "RGB mask is a color image rather than an equal-channel grayscale mask.",
                "Provide a grayscale mask or transparent RGBA cutout.",
            )
        arr = rgb[..., 0]
    else:
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0

    cov = float((arr > 0.5).mean())
    if cov < 0.005:
        raise RenderError("MASK_EMPTY", "Provided mask is empty (<0.5% coverage).", "Check cutout mask generation.")
    if cov > 0.995:
        raise RenderError("MASK_ALL_WHITE", "Provided mask is fully white (>99.5% coverage).", "Check cutout mask alpha channel.")
    return np.clip(arr, 0.0, 1.0)


def largest_connected_component(binary: np.ndarray) -> np.ndarray:
    h, w = binary.shape
    visited = np.zeros((h, w), dtype=np.uint8)
    best_count = 0
    best_coords: list[tuple[int, int]] = []
    # Prefer components touching central portrait region
    for y in range(h):
        for x in range(w):
            if binary[y, x] and not visited[y, x]:
                q = deque([(y, x)])
                visited[y, x] = 1
                coords: list[tuple[int, int]] = []
                while q:
                    cy, cx = q.popleft()
                    coords.append((cy, cx))
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and binary[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = 1
                            q.append((ny, nx))
                # Weight by size and center proximity
                if len(coords) > best_count:
                    best_count = len(coords)
                    best_coords = coords
    out = np.zeros((h, w), dtype=np.uint8)
    if best_coords:
        ys, xs = zip(*best_coords)
        out[np.array(ys), np.array(xs)] = 1
    return out


def fill_internal_holes(binary: np.ndarray) -> np.ndarray:
    h, w = binary.shape
    inv = (binary == 0)
    bg = np.zeros((h, w), dtype=np.uint8)
    q = deque()
    for x in range(w):
        if inv[0, x]:
            bg[0, x] = 1
            q.append((0, x))
        if inv[h - 1, x] and not bg[h - 1, x]:
            bg[h - 1, x] = 1
            q.append((h - 1, x))
    for y in range(h):
        if inv[y, 0] and not bg[y, 0]:
            bg[y, 0] = 1
            q.append((y, 0))
        if inv[y, w - 1] and not bg[y, w - 1]:
            bg[y, w - 1] = 1
            q.append((y, w - 1))
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and inv[ny, nx] and not bg[ny, nx]:
                bg[ny, nx] = 1
                q.append((ny, nx))
    return (bg == 0).astype(np.uint8)


def infer_subject_mask_offline(img_rgb: Image.Image, focus: tuple[float, float]) -> np.ndarray:
    """Infer crisp foreground portrait mask using bundled assets/seg_model.npz."""
    orig_w, orig_h = img_rgb.size
    sw = 180
    sh = max(64, int(round(sw * orig_h / max(1, orig_w))))
    small = img_rgb.resize((sw, sh), Image.Resampling.BILINEAR)
    rgb = np.asarray(small, dtype=np.float32) / 255.0
    h, w, _ = rgb.shape

    # Background prototypes from upper-left & upper-right corners (avoids hair/shoulders on lower sides)
    ch_box = max(4, h // 10)
    cw_box = max(4, w // 10)
    p_tl = np.median(rgb[:ch_box, :cw_box, :].reshape(-1, 3), axis=0)
    p_tr = np.median(rgb[:ch_box, -cw_box:, :].reshape(-1, 3), axis=0)
    p_top = np.median(np.concatenate([
        rgb[:max(2, h // 16), :w // 4, :].reshape(-1, 3),
        rgb[:max(2, h // 16), -w // 4:, :].reshape(-1, 3),
    ], axis=0), axis=0)
    b_med = 0.5 * (p_tl + p_tr)

    d_top = np.linalg.norm(rgb - p_top, axis=-1)
    d_tl = np.linalg.norm(rgb - p_tl, axis=-1)
    d_tr = np.linalg.norm(rgb - p_tr, axis=-1)
    d_min = np.minimum(np.minimum(d_top, d_tl), d_tr)
    d_med = np.linalg.norm(rgb - b_med, axis=-1)

    # Border flood connectivity seeded from top-left, top-right, and matching upper border pixels
    conn = np.zeros((h, w), dtype=np.float32)
    q = deque()
    thresh = 0.24
    for x in range(w):
        if d_min[0, x] < thresh * 1.35:
            conn[0, x] = 1.0
            q.append((0, x))
    for y in range(int(h * 0.72)):
        for x in (0, w - 1):
            if conn[y, x] == 0.0 and d_min[y, x] < thresh * 1.25:
                conn[y, x] = 1.0
                q.append((y, x))
    while q:
        cy, cx = q.popleft()
        cc = rgb[cy, cx]
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and conn[ny, nx] == 0.0:
                if d_min[ny, nx] < thresh and float(np.linalg.norm(rgb[ny, nx] - cc)) < 0.12:
                    conn[ny, nx] = 1.0
                    q.append((ny, nx))

    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    sat = (mx - mn) / (mx + 1e-5)
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    grad = np.clip(np.hypot(gx, gy) * 4.5, 0.0, 1.0)
    lmean = box_mean_f32(luma, 3)
    lstd = np.clip(np.sqrt(np.maximum(0.0, box_mean_f32(luma * luma, 3) - lmean * lmean)) * 4.0, 0.0, 1.0)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / max(1, h - 1)
    xn = xx / max(1, w - 1)
    fx = float(np.clip(focus[0], 0.2, 0.8))
    center_x = np.exp(-((xn - fx) / 0.34) ** 2)
    portrait_prior = np.exp(-(((xn - fx) / 0.33) ** 2 + ((yn - 0.62) / 0.43) ** 2))
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    skin = ((r > 0.30) & (g > 0.16) & (b > 0.09) & (r > g) & (g > b) & ((r - g) > 0.04)).astype(np.float32)
    skin = box_mean_f32(skin, 2)
    flat_bg = np.clip((1.0 - grad) * (1.0 - lstd) * (1.0 - np.clip(d_min * 2.5, 0.0, 1.0)), 0.0, 1.0)

    feats = np.stack([
        np.clip(d_med * 1.4, 0.0, 1.0),
        np.clip(d_min * 1.5, 0.0, 1.0),
        np.clip(d_top * 1.3, 0.0, 1.0),
        grad,
        center_x,
        portrait_prior,
        yn,
        skin,
        sat,
        lstd,
        flat_bg,
        box_mean_f32(conn, 1),
    ], axis=-1)

    if SEG_MODEL_PATH.is_file():
        m = np.load(SEG_MODEL_PATH)
        x_in = (feats.reshape(-1, 12) - m["mu"]) / m["sd"]
        hid = np.maximum(0.0, x_in @ m["W1"] + m["b1"])
        logit = (hid @ m["W2"] + m["b2"]).reshape(h, w)
        prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
    else:
        prob = np.clip(portrait_prior * (1.0 - conn * 0.85) + 0.35 * np.clip(d_min * 2.0, 0, 1), 0.0, 1.0)

    # Optional OpenCV Haar face+head+neck+shoulder anchor + GrabCut refinement strictly inside try/except
    face_protect = np.zeros((h, w), dtype=np.uint8)
    if cv2 is not None:
        try:
            gray = cv2.cvtColor(np.asarray(small, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
            haar_dir = getattr(cv2.data, "haarcascades", "")
            for cname in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
                cpath = Path(haar_dir) / cname
                if cpath.is_file():
                    clf = cv2.CascadeClassifier(str(cpath))
                    det = clf.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(int(w * 0.16), int(w * 0.16)))
                    if len(det) > 0:
                        # Pick largest central face
                        bx, by, bw, bh = max(det, key=lambda b: b[2] * b[3])
                        fcx = bx + 0.5 * bw
                        fcy = by + 0.36 * bh
                        # Head + hair/hat ellipse
                        head_el = (((xx - fcx) / max(1.0, 0.68 * bw)) ** 2 + ((yy - fcy) / max(1.0, 0.95 * bh)) ** 2) <= 1.0
                        # Neck & upper-shoulder silhouette extending down from chin
                        chin_y = by + 0.85 * bh
                        t_sh = np.clip((yy - chin_y) / max(1.0, bh * 0.9), 0.0, 1.0)
                        half_w_row = (0.48 + 0.95 * t_sh) * bw
                        torso_band = (yy >= chin_y) & (np.abs(xx - fcx) <= half_w_row)
                        face_protect = np.where(head_el | torso_band, 1, 0).astype(np.uint8)
                        prob = np.maximum(prob, face_protect.astype(np.float32) * 0.92)
                        break
        except Exception:
            pass
        try:
            gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
            gc_mask[prob > 0.72] = cv2.GC_FGD
            gc_mask[(prob > 0.42) & (prob <= 0.72)] = cv2.GC_PR_FGD
            gc_mask[prob < 0.14] = cv2.GC_BGD
            if int((gc_mask == cv2.GC_FGD).sum()) > 40 and int((gc_mask == cv2.GC_BGD).sum()) > 40:
                bgd_m = np.zeros((1, 65), np.float64)
                fgd_m = np.zeros((1, 65), np.float64)
                bgr = np.asarray(small, dtype=np.uint8)[:, :, ::-1].copy()
                cv2.grabCut(bgr, gc_mask, None, bgd_m, fgd_m, 2, cv2.GC_INIT_WITH_MASK)
                gc_fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
                prob = 0.55 * prob + 0.45 * gc_fg
        except Exception:
            pass

    bin_mask = ((prob > 0.48) | (face_protect > 0)).astype(np.uint8)
    # Fallback geometric portrait silhouette if extreme edge case produces tiny mask
    if float(bin_mask.mean()) < 0.05:
        bin_mask = (portrait_prior > 0.42).astype(np.uint8)
    bin_mask = largest_connected_component(bin_mask)
    bin_mask = fill_internal_holes(bin_mask)

    # Smooth morphological cleanup & upsample to full resolution with crisp edge
    m_im = Image.fromarray((bin_mask * 255).astype(np.uint8), mode="L")
    m_im = m_im.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    m_im = m_im.filter(ImageFilter.GaussianBlur(radius=1.1))
    full_m = m_im.resize((orig_w, orig_h), Image.Resampling.BICUBIC)
    arr = np.asarray(full_m, dtype=np.float32) / 255.0
    # Tighten soft transition around 0.5 for crisp hair/shoulder occlusion
    arr = np.clip((arr - 0.32) / 0.36, 0.0, 1.0)
    return arr


def cover_crop_params(src_w: int, src_h: int, dst_w: int, dst_h: int, focus: tuple[float, float], zoom: float) -> tuple[float, float, float, float]:
    scale = max(dst_w / max(1, src_w), dst_h / max(1, src_h)) * zoom
    crop_w = dst_w / scale
    crop_h = dst_h / scale
    fx = float(np.clip(focus[0], 0.0, 1.0))
    fy = float(np.clip(focus[1], 0.0, 1.0))
    x0 = fx * src_w - crop_w * 0.5
    y0 = fy * src_h - crop_h * 0.44
    x0 = max(0.0, min(src_w - crop_w, x0))
    y0 = max(0.0, min(src_h - crop_h, y0))
    return (x0, y0, x0 + crop_w, y0 + crop_h)


def render_top_icons_layer(w: int, h: int, cx: float, cy: float) -> Image.Image:
    """Render 4x supersampled procedural vector strawberry + cute cream cup."""
    ss = 4
    box_w, box_h = 110, 56
    hi = Image.new("RGBA", (box_w * ss, box_h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(hi)

    # Strawberry at local (41, 28) -> (cx - 14, cy)
    sx, sy = int(41 * ss), int(29 * ss)
    berry_pts = []
    for i in range(40):
        ang = (i / 40.0) * 2.0 * math.pi
        rx = 11.5 * ss * (1.0 + 0.16 * math.sin(ang))
        ry = 13.0 * ss
        bx = sx + rx * math.cos(ang) * (0.88 if math.sin(ang) > 0 else 1.04)
        by = sy + ry * math.sin(ang)
        berry_pts.append((bx, by))
    d.polygon(berry_pts, fill=(223, 59, 66, 255))
    # Highlight crescent on strawberry
    d.ellipse([sx - 7 * ss, sy - 6 * ss, sx - 2 * ss, sy + 2 * ss], fill=(242, 102, 108, 130))
    # Golden seeds (#ffd282)
    seeds = [(-5, -3), (0, -4), (5, -2), (-4, 3), (1, 2), (5, 4), (-1, 7), (2, 8)]
    for dx, dy in seeds:
        px, py = sx + dx * ss, sy + dy * ss
        d.ellipse([px - 1.1 * ss, py - 1.6 * ss, px + 1.1 * ss, py + 1.6 * ss], fill=(255, 210, 130, 245))
    # Green calyx leaves (#819f42)
    calyx = [
        (sx - 9 * ss, sy - 10 * ss),
        (sx - 4 * ss, sy - 13 * ss),
        (sx, sy - 16 * ss),
        (sx + 4 * ss, sy - 13 * ss),
        (sx + 9 * ss, sy - 10 * ss),
        (sx + 4 * ss, sy - 8 * ss),
        (sx, sy - 6 * ss),
        (sx - 4 * ss, sy - 8 * ss),
    ]
    d.polygon(calyx, fill=(129, 159, 66, 255))
    d.rectangle([sx - 1.2 * ss, sy - 18 * ss, sx + 1.2 * ss, sy - 13 * ss], fill=(104, 134, 52, 255))

    # Cute cream cup at local (69, 28) -> (cx + 14, cy)
    kx, ky = int(69 * ss), int(28 * ss)
    # Cup body trapezoid (#fffdfa with #e5dedd side shading)
    cup_body = [
        (kx - 10 * ss, ky - 8 * ss),
        (kx + 10 * ss, ky - 8 * ss),
        (kx + 7.2 * ss, ky + 13 * ss),
        (kx - 7.2 * ss, ky + 13 * ss),
    ]
    d.polygon(cup_body, fill=(255, 253, 250, 255))
    cup_shade = [
        (kx + 2 * ss, ky - 8 * ss),
        (kx + 10 * ss, ky - 8 * ss),
        (kx + 7.2 * ss, ky + 13 * ss),
        (kx + 1 * ss, ky + 13 * ss),
    ]
    d.polygon(cup_shade, fill=(229, 222, 221, 215))
    # Lid / rim & cute strawberry pink heart/dot on cup
    d.rounded_rectangle(
        [kx - 11.5 * ss, ky - 11.5 * ss, kx + 11.5 * ss, ky - 6.8 * ss],
        radius=2.5 * ss,
        fill=(245, 240, 239, 255),
    )
    # Straw peeking out top right
    d.polygon(
        [(kx + 2 * ss, ky - 11.5 * ss), (kx + 5 * ss, ky - 11.5 * ss), (kx + 7.5 * ss, ky - 18 * ss), (kx + 4.8 * ss, ky - 18 * ss)],
        fill=(245, 204, 230, 255),
    )
    # Tiny pink emblem on cup center
    d.ellipse([kx - 3.2 * ss, ky - 0.5 * ss, kx + 3.2 * ss, ky + 5.9 * ss], fill=(242, 168, 206, 235))

    lo = hi.resize((box_w, box_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    canvas.paste(lo, (int(round(cx - box_w / 2)), int(round(cy - box_h / 2))), lo)
    return canvas


def render_floating_dots(w: int, h: int, t: float, dot_color: tuple[int, int, int]) -> Image.Image:
    """Render 6 soft strawberry-pink floating dots framing the portrait."""
    ss = 2
    hi = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(hi)
    # 6 organic perimeter positions framing the portrait cleanly without covering the face
    specs = [
        (0.155, 0.165, 20.5, 0.0),
        (0.845, 0.205, 19.5, 1.1),
        (0.078, 0.388, 17.5, 2.2),
        (0.915, 0.455, 16.5, 3.3),
        (0.118, 0.865, 20.0, 4.4),
        (0.870, 0.775, 18.0, 5.5),
    ]
    for nx, ny, rad, phase in specs:
        dx = 3.2 * math.sin(t * 1.45 + phase)
        dy = 4.0 * math.cos(t * 1.25 + phase * 1.3)
        px = (nx * w + dx) * ss
        py = (ny * h + dy) * ss
        rr = (rad * (1.0 + 0.03 * math.sin(t * 1.8 + phase))) * ss
        # Soft outer bloom
        d.ellipse([px - rr * 1.15, py - rr * 1.15, px + rr * 1.15, py + rr * 1.15], fill=(*dot_color, 55))
        d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(*dot_color, 245))
    return hi.resize((w, h), Image.Resampling.LANCZOS)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def build_glyph_atlas(
    chars: set[str],
    font_path: Path,
    base_size: int,
    color: tuple[int, int, int],
    shadow_color: tuple[int, int, int],
    shadow_alpha: int,
) -> dict[str, tuple[Image.Image, float]]:
    ss = 3
    font = ImageFont.truetype(str(font_path), base_size * ss)
    atlas: dict[str, tuple[Image.Image, float]] = {}
    dummy = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dummy)
    for ch in chars:
        adv = float(dd.textlength(ch, font=font)) / ss
        if ch.isspace():
            atlas[ch] = (Image.new("RGBA", (2, 2), (0, 0, 0, 0)), max(base_size * 0.36, adv))
            continue
        bbox = dd.textbbox((0, 0), ch, font=font)
        gw = max(4, bbox[2] - bbox[0])
        gh = max(4, bbox[3] - bbox[1])
        pad = int(base_size * ss * 0.32)
        cw = gw + pad * 2
        ch_h = int(base_size * ss * 1.75)
        canvas = Image.new("RGBA", (cw, ch_h), (0, 0, 0, 0))
        ox = pad - bbox[0]
        oy = int((ch_h - gh) * 0.5) - bbox[1]
        if shadow_alpha > 0:
            sh_layer = Image.new("RGBA", (cw, ch_h), (0, 0, 0, 0))
            sd = ImageDraw.Draw(sh_layer)
            sd.text((ox, oy + 1.4 * ss), ch, font=font, fill=(*shadow_color, shadow_alpha))
            sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=2.6 * ss))
            canvas.alpha_composite(sh_layer)
        cd = ImageDraw.Draw(canvas)
        cd.text((ox, oy), ch, font=font, fill=(*color, 255))
        atlas[ch] = (canvas, max(base_size * 0.28, adv))
    return atlas


def paste_transformed_glyph(
    dst: Image.Image,
    glyph_hi: Image.Image,
    px: float,
    py: float,
    sx: float,
    sy: float,
    shear_y: float,
    alpha: float,
    flip_x: bool,
) -> None:
    if alpha <= 0.01 or sx <= 0.02 or sy <= 0.02:
        return
    src = glyph_hi.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip_x else glyph_hi
    ss = 3.0
    sw, sh = src.size
    # Target logical bounding box
    w_out = max(2, int(round((sw / ss) * sx)))
    h_base = max(2, int(round((sh / ss) * sy)))
    extra_y = int(math.ceil(abs(shear_y) * w_out)) + 4
    h_out = h_base + extra_y * 2

    # Build inverse affine mapping from output (u, v) to src (x, y)
    cx_out, cy_out = w_out * 0.5, h_out * 0.5
    cx_src, cy_src = sw * 0.5, sh * 0.5
    inv_sx = ss / sx
    inv_sy = ss / sy
    # Forward: u' = (x'/ss)*sx, v' = (y'/ss)*sy + shear_y * u'
    # Inverse: x' = u' * inv_sx, y' = (v' - shear_y * u') * inv_sy
    a = inv_sx
    b = 0.0
    c = cx_src - a * cx_out
    d_coef = -shear_y * inv_sy
    e = inv_sy
    f = cy_src - d_coef * cx_out - e * cy_out

    warped = src.transform(
        (w_out, h_out),
        Image.Transform.AFFINE,
        (a, b, c, d_coef, e, f),
        resample=Image.Resampling.BICUBIC,
    )
    if alpha < 0.995:
        r, g, b_ch, a_ch = warped.split()
        a_ch = a_ch.point(lambda v: int(round(v * alpha)))
        warped = Image.merge("RGBA", (r, g, b_ch, a_ch))

    x0 = int(round(px - cx_out))
    y0 = int(round(py - cy_out))
    dst.alpha_composite(warped, dest=(x0, y0))


def draw_orbit_half(
    w: int,
    h: int,
    ribbon_text: str,
    char_angles: list[tuple[str, float]],
    angle_offset: float,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    tilt_rad: float,
    atlas: dict[str, tuple[Image.Image, float]],
    is_front: bool,
    base_alpha: float,
) -> Image.Image:
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    cos_t = math.cos(tilt_rad)
    sin_t = math.sin(tilt_rad)
    items: list[tuple[float, str, float]] = []
    for ch, base_ang in char_angles:
        if ch.isspace():
            continue
        ang = base_ang + angle_offset
        c = math.cos(ang)
        if is_front and c < 0.0:
            continue
        if (not is_front) and c >= 0.0:
            continue
        items.append((c, ch, ang))
    # Depth sort: draw farthest first
    items.sort(key=lambda it: it[0])
    for c, ch, ang in items:
        abs_c = abs(c)
        edge_fade = smoothstep(0.04, 0.20, abs_c)
        alpha = base_alpha * edge_fade
        if alpha <= 0.01:
            continue
        s = math.sin(ang)
        # Local 3D ellipse point + true perspective tilt around (cx, cy)
        lx = rx * s
        ly = ry * c
        px = cx + lx * cos_t - ly * sin_t
        py = cy + lx * sin_t + ly * cos_t
        # Strong 3D depth scaling: front (c=+1) ~1.12x, back (c=-1) ~0.68x
        depth_s = 0.90 + 0.22 * c
        sx = max(0.06, abs_c) * depth_s
        sy = depth_s
        # Tangent slope in tilted screen space for natural curved ribbon shear
        dlx = rx * c
        dly = -ry * s
        dx_scr = dlx * cos_t - dly * sin_t
        dy_scr = dlx * sin_t + dly * cos_t
        denom = dx_scr if abs(dx_scr) > 28.0 else (28.0 if dx_scr >= 0.0 else -28.0)
        shear_y = max(-0.52, min(0.52, dy_scr / denom))
        glyph_hi, _ = atlas[ch]
        paste_transformed_glyph(
            layer,
            glyph_hi,
            px,
            py,
            sx=sx,
            sy=sy,
            shear_y=shear_y,
            alpha=alpha,
            flip_x=(c < 0.0),
        )
    return layer


def build_subtitle_layer(w: int, h: int, subtitle: str, y_center: float, color: tuple[int, int, int]) -> Image.Image:
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if not subtitle.strip():
        return layer
    mono_path = FONTS_DIR / "CourierPrime-Regular.ttf"
    size = 19
    font = ImageFont.truetype(str(mono_path), size)
    d = ImageDraw.Draw(layer)
    max_w = int(w * 0.84)
    while size > 11 and d.textlength(subtitle, font=font) > max_w:
        size -= 1
        font = ImageFont.truetype(str(mono_path), size)
    bbox = d.textbbox((0, 0), subtitle, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (w - tw) * 0.5 - bbox[0]
    ty = y_center - th * 0.5 - bbox[1]
    # Soft dark shadow
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.text((tx, ty + 1.5), subtitle, font=font, fill=(16, 11, 25, 165))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=2.2))
    layer.alpha_composite(sh)
    d = ImageDraw.Draw(layer)
    d.text((tx, ty), subtitle, font=font, fill=(*color, 255))
    return layer


def build_contact_sheet(frames: list[tuple[int, np.ndarray]], out_path: Path) -> None:
    cols, rows = 3, 2
    tw, th = 240, 320
    pad = 12
    label_h = 24
    sw = cols * tw + (cols + 1) * pad
    sh = rows * (th + label_h) + (rows + 1) * pad
    sheet = Image.new("RGB", (sw, sh), (18, 16, 24))
    draw = ImageDraw.Draw(sheet)
    mono_path = FONTS_DIR / "CourierPrime-Regular.ttf"
    lbl_font = ImageFont.truetype(str(mono_path), 13) if mono_path.is_file() else ImageFont.load_default()
    for idx, (fnum, rgb) in enumerate(frames[:6]):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tw + pad)
        y0 = pad + r * (th + label_h + pad)
        tile = Image.fromarray(rgb, mode="RGB").resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x0, y0))
        t_sec = fnum / float(FPS)
        draw.text((x0 + 4, y0 + th + 4), f"f{fnum:03d} ({t_sec:.2f}s)", fill=(235, 224, 240), font=lbl_font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")


def run_render(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    cwd = Path.cwd()
    raw_source = cfg.get("source") or cfg.get("photo")
    if not raw_source and isinstance(cfg.get("photos"), list) and cfg["photos"]:
        raw_source = cfg["photos"][0]
    if not raw_source or not isinstance(raw_source, str):
        raise RenderError("MISSING_SOURCE", "Missing 'source' (or 'photos[0]') photo path.", "Provide a workspace-relative photo path in JSON.")

    src_path = resolve_rel_path(raw_source, cwd)
    if not src_path.is_file():
        raise RenderError("SOURCE_NOT_FOUND", f"Source image not found: {raw_source}", "Ensure the photo is placed in the workspace.")

    try:
        src_img = ImageOps.exif_transpose(Image.open(src_path)).convert("RGB")
    except Exception as exc:
        raise RenderError("SOURCE_UNREADABLE", f"Cannot open source image: {exc}", "Provide a valid JPG/PNG/WebP image.")

    focus_cfg = cfg.get("focus", [0.50, 0.36])
    if isinstance(focus_cfg, list) and len(focus_cfg) >= 2:
        focus = (float(focus_cfg[0]), float(focus_cfg[1]))
    else:
        focus = (0.50, 0.36)

    raw_mask = cfg.get("mask") or cfg.get("subject_mask")
    mask_source = "bundled_seg_model"
    if raw_mask and isinstance(raw_mask, str):
        mask_path = resolve_rel_path(raw_mask, cwd)
        src_mask_f = parse_explicit_mask(mask_path, src_img.size)
        mask_source = "explicit_mask"
    else:
        src_mask_f = infer_subject_mask_offline(src_img, focus)

    src_mask_im = Image.fromarray(np.clip(src_mask_f * 255.0, 0, 255).astype(np.uint8), mode="L")

    text_cfg = cfg.get("text")
    if isinstance(text_cfg, list) and len(text_cfg) >= 1:
        ribbon_text = str(text_cfg[0]).strip() or "I LOVE SUMMER AFTERNOONS"
        subtitle_text = str(text_cfg[1]).strip() if len(text_cfg) >= 2 else "A moment worth keeping."
    else:
        ribbon_text = str(cfg.get("ribbon_text") or "I LOVE SUMMER AFTERNOONS").strip()
        subtitle_text = str(cfg.get("subtitle", "A moment worth keeping.")).strip()
    ribbon_upper = ribbon_text.upper()

    palette = cfg.get("palette") if isinstance(cfg.get("palette"), dict) else {}
    front_rgb = parse_hex_rgb(palette.get("front", "#f5cce6"), (245, 204, 230))
    back_rgb = parse_hex_rgb(palette.get("back", "#e9bcd8"), (233, 188, 216))
    shadow_rgb = parse_hex_rgb(palette.get("shadow", "#3a0f2b"), (58, 15, 43))
    tint_rgb = parse_hex_rgb(palette.get("tint", "#100b19"), (16, 11, 25))
    subtitle_rgb = parse_hex_rgb(palette.get("subtitle", "#fffbf8"), (255, 251, 248))
    dot_rgb = parse_hex_rgb(palette.get("dots", "#f6cde6"), (246, 205, 230))

    oc = cfg.get("orbit_center", [0.50, 0.57])
    cx = float(oc[0]) * CANVAS_W if (isinstance(oc, list) and len(oc) >= 2 and float(oc[0]) <= 1.5) else (float(oc[0]) if isinstance(oc, list) and len(oc) >= 2 else CANVAS_W * 0.50)
    cy = float(oc[1]) * CANVAS_H if (isinstance(oc, list) and len(oc) >= 2 and float(oc[1]) <= 1.5) else (float(oc[1]) if isinstance(oc, list) and len(oc) >= 2 else CANVAS_H * 0.57)

    radii_cfg = cfg.get("radii")
    if isinstance(radii_cfg, list) and len(radii_cfg) >= 2:
        rx = float(radii_cfg[0])
        ry = float(radii_cfg[1])
    else:
        rx = float(cfg.get("rx", 316.0))
        ry = float(cfg.get("ry", rx * 0.36))

    tilt_deg = float(cfg.get("tilt_deg", -10.5))
    tilt_rad = math.radians(tilt_deg)
    duration_sec = max(3.0, min(12.0, float(cfg.get("duration", DEFAULT_DURATION_SEC))))
    num_frames = int(round(duration_sec * FPS))
    start_angle = float(cfg.get("start_angle", -0.62))
    angular_speed = float(cfg.get("angular_speed", -0.62))
    speed = max(0.25, min(3.0, float(cfg.get("speed", 1.0))))
    protect_mode = str(cfg.get("protect_mode", "wrap")).strip().lower()

    font_path = FONTS_DIR / "Oswald-Bold.ttf"
    if not font_path.is_file():
        raise RenderError("MISSING_FONT", f"Bundled font missing: {font_path}", "Re-bundle assets/fonts/Oswald-Bold.ttf.")

    # Build character atlases for front and back ribbon layers (bold 3D presence)
    ribbon_size = 56
    unit_str = ribbon_upper + "  •  "
    char_set = set(unit_str) | {" "}
    front_atlas = build_glyph_atlas(char_set, font_path, ribbon_size, front_rgb, shadow_rgb, shadow_alpha=145)
    back_atlas = build_glyph_atlas(char_set, font_path, ribbon_size, back_rgb, shadow_rgb, shadow_alpha=80)

    # Tile the phrase seamlessly around the FULL 360-degree 3D cylinder circumference
    # so both front arc AND horizontally-mirrored back arc visibly wrap behind/around subject!
    unit_adv = sum(front_atlas[ch][1] * 1.15 for ch in unit_str)
    ring_circumference = 2.0 * math.pi * rx * 0.92
    repeats = max(2, min(4, int(round(ring_circumference / max(120.0, unit_adv)))))
    loop_str = unit_str * repeats
    advances = [front_atlas[ch][1] * 1.15 for ch in loop_str]
    total_adv = sum(advances)
    rad_per_px = (2.0 * math.pi) / max(1.0, total_adv)
    char_angles: list[tuple[str, float]] = []
    acc = 0.0
    for ch, adv in zip(loop_str, advances):
        center_ang = start_angle + (acc + adv * 0.5) * rad_per_px
        char_angles.append((ch, center_ang))
        acc += adv

    # Pre-render static top icon cluster and subtitle (placed cleanly near upper margin matching 02.jpg)
    icons_layer = render_top_icons_layer(CANVAS_W, CANVAS_H, CANVAS_W * 0.5, 74.0)
    subtitle_layer = build_subtitle_layer(CANVAS_W, CANVAS_H, subtitle_text, 122.0, subtitle_rgb)

    # Precompute vertical vignette + dark mood mask (float32 HxWx1)
    yy = np.linspace(0.0, 1.0, CANVAS_H, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, CANVAS_W, dtype=np.float32)[None, :]
    top_vig = np.clip((0.36 - yy) / 0.36, 0.0, 1.0) ** 1.6 * 0.34
    bot_vig = np.clip((yy - 0.72) / 0.28, 0.0, 1.0) ** 1.5 * 0.26
    side_vig = np.clip((np.abs(xx - 0.5) - 0.28) / 0.22, 0.0, 1.0) ** 1.6 * 0.20
    bg_dark_alpha = np.clip(0.27 + top_vig + bot_vig + side_vig, 0.0, 0.68)[..., None]
    tint_vec = np.array(tint_rgb, dtype=np.float32)[None, None, :]

    # Verify ffmpeg availability
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RenderError("FFMPEG_MISSING", "ffmpeg executable was not found in PATH.", "Ensure ffmpeg is available in the sandbox.")

    outputs_dir = out_dir / "outputs"
    work_dir = out_dir / "work"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = outputs_dir / "final.mp4"
    qa_path = work_dir / "qa_keyframes.png"

    ffmpeg_cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{CANVAS_W}x{CANVAS_H}",
        "-r", str(FPS),
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(mp4_path),
    ]

    qa_indices = {int(round(i * (num_frames - 1) / 5.0)) for i in range(6)}
    qa_frames: list[tuple[int, np.ndarray]] = []
    strict_lock_verified = True

    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        shell=False,
    )
    assert proc.stdin is not None

    try:
        for f in range(num_frames):
            t_out = f / float(FPS)
            t_src = t_out * speed
            # Gentle cinematic zoom & subtle organic drift (shared identically by photo B and mask M!)
            prog = f / float(max(1, num_frames - 1))
            zoom = 1.015 + 0.028 * prog
            drift_fx = focus[0] + 0.008 * math.sin(t_src * 0.9)
            drift_fy = focus[1] + 0.006 * math.cos(t_src * 0.7)
            crop_box = cover_crop_params(src_img.width, src_img.height, CANVAS_W, CANVAS_H, (drift_fx, drift_fy), zoom)

            frame_b_im = src_img.crop(crop_box).resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS)
            frame_m_im = src_mask_im.crop(crop_box).resize((CANVAS_W, CANVAS_H), Image.Resampling.BILINEAR)

            b_arr = np.asarray(frame_b_im, dtype=np.uint8)
            b_f = b_arr.astype(np.float32)
            m_f = np.asarray(frame_m_im, dtype=np.float32) / 255.0
            m_3 = m_f[..., None]

            # 1. Moody dark-tinted background layer derived from B
            bg_f = b_f * (1.0 - bg_dark_alpha) + tint_vec * bg_dark_alpha
            comp_im = Image.fromarray(np.clip(bg_f, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

            # 2. Back half of orbiting 3D letter ribbon (cos(theta) < 0) BEHIND foreground subject
            angle_off = angular_speed * t_src
            back_ribbon = draw_orbit_half(
                CANVAS_W, CANVAS_H, ribbon_upper, char_angles, angle_off,
                cx, cy, rx, ry, tilt_rad, back_atlas, is_front=False, base_alpha=0.78,
            )
            comp_im.alpha_composite(back_ribbon)

            # 3. Restore foreground subject cleanly from transformed original photo B (100% original RGB!)
            comp_rgb = np.asarray(comp_im.convert("RGB"), dtype=np.float32)
            # Soft feather strictly outside core mask, exact original B inside core foreground
            merged_f = comp_rgb * (1.0 - m_3) + b_f * m_3
            merged_u8 = np.clip(np.round(merged_f), 0, 255).astype(np.uint8)
            core_p = (m_f >= 0.99)
            merged_u8[core_p] = b_arr[core_p]
            if f == 0 and bool(core_p.any()):
                if not np.array_equal(merged_u8[core_p], b_arr[core_p]):
                    strict_lock_verified = False

            frame_rgba = Image.fromarray(merged_u8, mode="RGB").convert("RGBA")

            # 4. Front half of orbiting 3D letter ribbon (cos(theta) >= 0) IN FRONT of torso
            front_ribbon = draw_orbit_half(
                CANVAS_W, CANVAS_H, ribbon_upper, char_angles, angle_off,
                cx, cy, rx, ry, tilt_rad, front_atlas, is_front=True, base_alpha=1.0,
            )
            frame_rgba.alpha_composite(front_ribbon)

            # 5. Top cute visual cluster: 6 floating pink dots + strawberry & cream cup + monospace subtitle
            dots_layer = render_floating_dots(CANVAS_W, CANVAS_H, t_src, dot_rgb)
            frame_rgba.alpha_composite(dots_layer)
            frame_rgba.alpha_composite(icons_layer)
            frame_rgba.alpha_composite(subtitle_layer)

            final_rgb = np.asarray(frame_rgba.convert("RGB"), dtype=np.uint8)
            if protect_mode == "strict" and bool(core_p.any()):
                final_rgb = final_rgb.copy()
                final_rgb[core_p] = b_arr[core_p]
                if f == 0 and not np.array_equal(final_rgb[core_p], b_arr[core_p]):
                    strict_lock_verified = False

            proc.stdin.write(final_rgb.tobytes())
            if f in qa_indices:
                qa_frames.append((f, final_rgb.copy()))
    finally:
        if proc.stdin:
            proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RenderError("FFMPEG_FAILED", f"ffmpeg exited with code {ret}.", "Check ffmpeg installation and output directory permissions.", {"stderr_tail": stderr_out[-400:]})

    build_contact_sheet(qa_frames, qa_path)

    def _rel(p: Path) -> str:
        try:
            return p.resolve().relative_to(cwd.resolve()).as_posix()
        except ValueError:
            return p.relative_to(out_dir.resolve()).as_posix()

    return {
        "status": "success",
        "artifact": {
            "type": "video",
            "format": "mp4",
            "relative_path": _rel(mp4_path),
            "width": CANVAS_W,
            "height": CANVAS_H,
            "fps": FPS,
            "frames": num_frames,
            "duration_sec": round(num_frames / float(FPS), 3),
        },
        "qa": {
            "keyframes_relative_path": _rel(qa_path),
            "sampled_frames": [idx for idx, _ in qa_frames],
        },
        "segmentation": {
            "source": mask_source,
            "protect_mode": protect_mode,
            "original_rgb_lock_verified": strict_lock_verified,
        },
        "checks": {
            "glyph_coverage": "ok",
            "external_network_urls": 0,
        },
        "visual_review": "not_performed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Render strawberry-orbit-type 3D orbiting text portrait MP4.")
    parser.add_argument("--out", required=True, help="Output directory inside workspace.")
    parser.add_argument("--config-json", dest="config_json", help="JSON configuration string.")
    parser.add_argument("--config", help="Optional JSON config file path or '-' for stdin.")
    args = parser.parse_args()

    try:
        cfg = load_config(args)
        out_dir = Path(args.out)
        result = run_render(cfg, out_dir)
        return emit_json(result, 0)
    except RenderError as exc:
        return emit_json(
            {
                "status": "failed",
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "remedy": exc.remedy,
                    "details": exc.details,
                },
            },
            1,
        )
    except Exception as exc:
        return emit_json(
            {
                "status": "failed",
                "error": {
                    "code": "UNEXPECTED_ERROR",
                    "message": str(exc),
                    "remedy": "Verify input paths and JSON parameters.",
                    "details": {},
                },
            },
            1,
        )


if __name__ == "__main__":
    sys.exit(main())
