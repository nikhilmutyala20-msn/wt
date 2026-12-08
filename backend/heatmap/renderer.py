"""Pitching-point visualizations, broadcast thermal KDE heatmaps, and dashboard rendering."""

from __future__ import annotations

import gc
import math
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.config import (
    HALFWAY_M,
    LENGTH_ZONE_STYLES,
    PITCH_HALF_WIDTH_M,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    POPPING_CREASE_M,
    RETURN_CREASE_HALF_WIDTH_M,
    STUMPS_HALF_WIDTH_M,
    STUMPS_HEIGHT_M,
    WIDE_GUIDELINE_HALF_WIDTH_M,
)
from backend.heatmap.report import (
    build_deliveries_report_html,
    build_wickets_report_html,
    render_line_length_matrix,
)
from backend.length_classification import length_zones
from backend.pitch_detection import PitchGeometry
from backend.pitching_point import PitchingPointResult


def build_broadcast_heatmap_lut() -> Tuple[np.ndarray, np.ndarray]:
    """Build a 256-entry BGR color LUT and alpha LUT for broadcast KDE heatmaps."""
    stops_x = np.array([0.0, 0.05, 0.16, 0.26, 0.36, 0.52, 0.68, 0.82, 0.92, 1.00], dtype=np.float32)
    stops_b = np.array([150, 155, 175, 235, 220, 65, 25, 10, 10, 15], dtype=np.float32)
    stops_g = np.array([70, 70, 75, 110, 225, 242, 248, 225, 130, 55], dtype=np.float32)
    stops_r = np.array([105, 105, 115, 30, 15, 20, 155, 250, 255, 248], dtype=np.float32)
    stops_a = np.array([0.0, 0.0, 0.36, 0.62, 0.78, 0.88, 0.92, 0.95, 0.96, 0.97], dtype=np.float32)

    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    b_lut = np.interp(xs, stops_x, stops_b).astype(np.uint8)
    g_lut = np.interp(xs, stops_x, stops_g).astype(np.uint8)
    r_lut = np.interp(xs, stops_x, stops_r).astype(np.uint8)
    a_lut = np.interp(xs, stops_x, stops_a).astype(np.float32)
    return np.stack([b_lut, g_lut, r_lut], axis=1), a_lut


BGR_LUT, ALPHA_LUT = build_broadcast_heatmap_lut()


def _blend_rect(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    bgr: Tuple[int, int, int],
    alpha: float,
) -> None:
    """Alpha-blend a solid rectangle directly inside its ROI slice."""
    h, w = canvas.shape[:2]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return
    roi = canvas[cy1:cy2, cx1:cx2]
    patch = np.empty_like(roi)
    patch[:] = bgr
    cv2.addWeighted(patch, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _add_separable_gaussian(
    target: np.ndarray,
    xs_1d: np.ndarray,
    ys_1d: np.ndarray,
    xm: float,
    ym: float,
    sx: float,
    sy: float,
    weight: float,
) -> None:
    """Accumulate an anisotropic 2D Gaussian kernel using a 1D outer product."""
    gx = np.exp(-0.5 * ((xs_1d - xm) / sx) ** 2).astype(np.float32)
    gy = np.exp(-0.5 * ((ys_1d - ym) / sy) ** 2).astype(np.float32)
    target += weight * gy[:, None] * gx[None, :]


def draw_dashed_line(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 7,
    gap_len: int = 5,
) -> None:
    dx = pt2[0] - pt1[0]
    dy = pt2[1] - pt1[1]
    dist = max(1.0, math.hypot(dx, dy))
    ux, uy = dx / dist, dy / dist
    curr = 0.0
    while curr < dist:
        end_d = min(dist, curr + dash_len)
        p_start = (int(round(pt1[0] + ux * curr)), int(round(pt1[1] + uy * curr)))
        p_end = (int(round(pt1[0] + ux * end_d)), int(round(pt1[1] + uy * end_d)))
        cv2.line(img, p_start, p_end, color, thickness, cv2.LINE_AA)
        curr += dash_len + gap_len


def draw_royal_blue_pitch_strip(canvas: np.ndarray, pitch_geom: PitchGeometry) -> np.ndarray:
    """Blend the translucent stump-to-stump inline channel onto the pitch canvas."""
    h, w = canvas.shape[:2]
    poly = pitch_geom.inline_strip_polygon()
    x1 = max(0, int(np.min(poly[:, 0])) - 4)
    x2 = min(w, int(np.max(poly[:, 0])) + 5)
    y1 = max(0, int(np.min(poly[:, 1])) - 2)
    y2 = min(h, int(np.max(poly[:, 1])) + 2)
    if x2 <= x1 or y2 <= y1:
        return canvas

    roi = canvas[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    mask = np.zeros((rh, rw), dtype=np.float32)
    poly_local = poly - np.array([[x1, y1]], dtype=np.int32)
    cv2.fillPoly(mask, [poly_local], 0.58, lineType=cv2.LINE_AA)

    blue_patch = np.empty_like(roi, dtype=np.float32)
    blue_patch[:, :] = (148.0, 52.0, 42.0)
    cy2 = min(rh, int(round(0.065 * pitch_geom.height)))
    if cy2 > 0:
        blue_patch[:cy2, :] = (175.0, 38.0, 28.0)
    alpha = mask[:, :, None]
    canvas[y1:y2, x1:x2] = np.clip(
        roi.astype(np.float32) * (1.0 - alpha) + blue_patch * alpha, 0, 255
    ).astype(np.uint8)
    return canvas


def render_broadcast_pitch_heatmap(
    deliveries: list,
    width: int = 680,
    height: int = 640,
    highlight_filter: Optional[str] = None,
    subtitle_badge: Optional[str] = None,
) -> np.ndarray:
    """Render broadcast-perspective 2D KDE pitching heatmap over textured pitch surface."""
    rng = np.random.default_rng(42)

    yy = np.arange(height, dtype=np.float32)
    xx = np.arange(width, dtype=np.float32)
    cx_img, cy_img = width * 0.44, height * 0.48
    dist_norm = np.sqrt(
        ((xx[None, :] - cx_img) / (width * 0.65)) ** 2
        + ((yy[:, None] - cy_img) / (height * 0.65)) ** 2
    )
    vignette = np.clip(1.08 - 0.32 * dist_norm, 0.62, 1.05)

    grass_noise = cv2.resize(
        rng.normal(0.0, 5.5, size=(max(1, height // 8), max(1, width // 8))).astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    grass_noise = cv2.GaussianBlur(grass_noise, (3, 3), 0.8)

    canvas_f = np.empty((height, width, 3), dtype=np.float32)
    canvas_f[:, :, 0] = (42.0 + grass_noise * 0.6) * vignette
    canvas_f[:, :, 1] = (128.0 + grass_noise * 1.1) * vignette
    canvas_f[:, :, 2] = (54.0 + grass_noise * 0.7) * vignette
    canvas = np.clip(canvas_f, 0, 255).astype(np.uint8)

    top_y, bot_y = 64.0, 625.0
    pitch_h = bot_y - top_y
    cx_p, top_w, bot_w = 250.0, 264.0, 486.0

    geom = PitchGeometry(
        bbox=(cx_p - bot_w / 2, top_y, cx_p + bot_w / 2, bot_y),
        raw_py1=top_y,
        top_y=top_y,
        bottom_y=bot_y,
        top_left_x=cx_p - top_w / 2,
        top_right_x=cx_p + top_w / 2,
        bottom_left_x=cx_p - bot_w / 2,
        bottom_right_x=cx_p + bot_w / 2,
        stumps_center_top_x=cx_p,
        stumps_center_bottom_x=cx_p,
        inline_half_width_top=(STUMPS_HALF_WIDTH_M / PITCH_WIDTH_M) * top_w,
        inline_half_width_bottom=(STUMPS_HALF_WIDTH_M / PITCH_WIDTH_M) * bot_w,
        visible_length_m=PITCH_LENGTH_M,
    )

    outer_poly = np.array(
        [
            [int(round(geom.top_left_x - 6)), int(round(geom.top_y - 24))],
            [int(round(geom.top_right_x + 6)), int(round(geom.top_y - 24))],
            [int(round(geom.bottom_right_x + 8)), int(round(geom.bottom_y + 10))],
            [int(round(geom.bottom_left_x - 8)), int(round(geom.bottom_y + 10))],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [outer_poly], (72, 92, 98), lineType=cv2.LINE_AA)

    pitch_poly = np.array(
        [
            [int(round(geom.top_left_x)), int(round(geom.top_y - 18))],
            [int(round(geom.top_right_x)), int(round(geom.top_y - 18))],
            [int(round(geom.bottom_right_x)), int(round(geom.bottom_y + 10))],
            [int(round(geom.bottom_left_x)), int(round(geom.bottom_y + 10))],
        ],
        dtype=np.int32,
    )
    pitch_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(pitch_mask, [pitch_poly], 255)

    soil_fine = cv2.resize(
        rng.normal(0.0, 9.5, size=(max(1, height // 4), max(1, width // 4))).astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    soil_fine = cv2.GaussianBlur(soil_fine, (3, 3), 0.7)
    soil_coarse = cv2.resize(
        rng.normal(0.0, 6.0, size=(max(1, height // 4), max(1, width // 4))).astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    y_grad = np.clip(1.06 - 0.14 * ((yy[:, None] - top_y) / pitch_h), 0.88, 1.08)

    soil_bgr = np.empty((height, width, 3), dtype=np.float32)
    for channel, base, fine_scale, coarse_scale in (
        (0, 126.0, 0.85, 0.7),
        (1, 158.0, 0.95, 0.8),
        (2, 178.0, 1.00, 0.9),
    ):
        soil_bgr[:, :, channel] = (soil_fine * fine_scale + soil_coarse * coarse_scale + base) * y_grad
    soil_bgr = np.clip(soil_bgr, 0, 255).astype(np.uint8)

    pm_bool = pitch_mask > 0
    canvas[pm_bool] = soil_bgr[pm_bool]
    cv2.polylines(canvas, [pitch_poly], True, (88, 112, 126), 3, cv2.LINE_AA)

    inner_poly = np.array(
        [
            [int(round(geom.top_left_x + 4)), int(round(geom.top_y - 14))],
            [int(round(geom.top_right_x - 4)), int(round(geom.top_y - 14))],
            [int(round(geom.bottom_right_x - 5)), int(round(geom.bottom_y + 10))],
            [int(round(geom.bottom_left_x + 5)), int(round(geom.bottom_y + 10))],
        ],
        dtype=np.int32,
    )
    cv2.polylines(canvas, [inner_poly], False, (105, 130, 145), 1, cv2.LINE_AA)

    strip_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(strip_mask, [geom.inline_strip_polygon()], 255)
    sm_bool = (strip_mask > 0) & pm_bool
    canvas[sm_bool] = np.clip(canvas[sm_bool].astype(np.float32) * 0.78, 0, 255).astype(np.uint8)

    y_stumps = int(round(geom.top_y))
    lx_st, rx_st = geom.pitch_x_bounds_at_y(y_stumps)
    draw_dashed_line(
        canvas, (int(lx_st - 28), y_stumps), (int(rx_st + 35), y_stumps), (218, 222, 220), 1, 6, 5
    )

    y_pop = int(round(geom.y_at_distance_m(POPPING_CREASE_M)))
    lx_p, rx_p = geom.pitch_x_bounds_at_y(y_pop)
    cv2.line(canvas, (int(lx_p), y_pop), (int(rx_p), y_pop), (238, 240, 238), 2, cv2.LINE_AA)
    for side in (-1.0, 1.0):
        return_start = geom.pitch_to_image(side * RETURN_CREASE_HALF_WIDTH_M, 0.0)
        return_end = geom.pitch_to_image(side * RETURN_CREASE_HALF_WIDTH_M, POPPING_CREASE_M)
        cv2.line(
            canvas,
            tuple(np.rint(return_start).astype(int)),
            tuple(np.rint(return_end).astype(int)),
            (215, 220, 218),
            1,
            cv2.LINE_AA,
        )

    active_modes = {item["traj"].bowler_type.lower() for item in deliveries}
    zone_mode = next(iter(active_modes)) if len(active_modes) == 1 else "pace"
    zone_ranges = length_zones(zone_mode)
    for _name, _lower, boundary_m in zone_ranges[:-1]:
        if boundary_m <= POPPING_CREASE_M:
            continue
        y_boundary = int(round(geom.y_at_distance_m(boundary_m)))
        lx_b, rx_b = geom.pitch_x_bounds_at_y(y_boundary)
        draw_dashed_line(
            canvas, (int(lx_b - 26), y_boundary), (int(rx_b + 75), y_boundary), (230, 235, 230), 1, 6, 5
        )

    y_half = int(round(geom.y_at_distance_m(HALFWAY_M)))
    lx_h, rx_h = geom.pitch_x_bounds_at_y(y_half)
    cv2.line(canvas, (int(lx_h - 14), y_half), (int(rx_h + 4), y_half), (242, 244, 242), 2, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_DUPLEX
    zone_labels = [
        (name.upper(), (lower + upper) / 2.0, name == highlight_filter)
        for name, lower, upper in zone_ranges
        if name != "Full Toss"
    ]
    zone_labels.append(("HALF", HALFWAY_M, False))
    for z_txt, d_lbl, is_hi in zone_labels:
        yl = int(round(geom.y_at_distance_m(d_lbl)))
        _, rxl = geom.pitch_x_bounds_at_y(yl)
        tx = int(round(rxl + 16))
        col_txt = (90, 250, 255) if is_hi else (238, 244, 240)
        cv2.putText(canvas, z_txt, (tx + 1, yl + 7), font, 0.78, (22, 45, 25), 3, cv2.LINE_AA)
        cv2.putText(canvas, z_txt, (tx, yl + 6), font, 0.78, col_txt, 2, cv2.LINE_AA)

    kde_main = np.zeros((height, width), dtype=np.float32)
    kde_aura = np.zeros((height, width), dtype=np.float32)

    active_deliveries = []
    bg_deliveries = []
    for item in deliveries:
        t = item["traj"]
        if highlight_filter == "G-Stumps":
            is_act = t.matrix_18_cell == "G-Stumps"
        elif highlight_filter == "Corridor":
            is_act = bool(t.corridor_of_uncertainty)
        elif highlight_filter == "OutsideOff":
            is_act = t.pitching_line == "OUTSIDE OFF"
        elif highlight_filter == "GoodLength":
            is_act = t.pitching_length_zone == "Good"
        else:
            is_act = True
        (active_deliveries if is_act else bg_deliveries).append(item)

    for item in active_deliveries:
        t = item["traj"]
        xm, ym = geom.pitch_to_image(t.lateral_offset_m, t.pitching_distance_m)
        _add_separable_gaussian(kde_main, xx, yy, xm, ym, 16.5, 21.0, 1.15)
        _add_separable_gaussian(kde_main, xx, yy, xm, ym, 26.0, 34.0, 0.45)

    for item in (bg_deliveries if highlight_filter is not None else deliveries):
        t = item["traj"]
        xm, ym = geom.pitch_to_image(t.lateral_offset_m, t.pitching_distance_m)
        _add_separable_gaussian(kde_aura, xx, yy, xm, ym, 15.0, 18.0, 0.22)

    if kde_main.max() > 0:
        kde_norm = np.power(np.clip(kde_main / kde_main.max(), 0.0, 1.0), 0.78)
        kde_total = np.clip(np.maximum(kde_norm, kde_aura), 0.0, 1.0) * pm_bool.astype(np.float32)
        idx_lut = np.clip((kde_total * 255.0).astype(np.int32), 0, 255)
        heat_bgr = BGR_LUT[idx_lut]
        heat_alpha_s = cv2.GaussianBlur(ALPHA_LUT[idx_lut], (7, 7), 2.0)[:, :, None]
        canvas = np.clip(
            canvas.astype(np.float32) * (1.0 - heat_alpha_s) + heat_bgr.astype(np.float32) * heat_alpha_s,
            0,
            255,
        ).astype(np.uint8)

    st_x = int(round(geom.stumps_center_top_x))
    st_y = int(round(geom.top_y))
    st_h = max(3, int(round(geom.height / PITCH_LENGTH_M * STUMPS_HEIGHT_M)))
    for dx_s in (-9, 0, 9):
        cv2.line(canvas, (st_x + dx_s, st_y), (st_x + dx_s + 22, st_y - 16), (85, 102, 110), 3, cv2.LINE_AA)
    for dx_s in (-9, 0, 9):
        cv2.line(canvas, (st_x + dx_s, st_y), (st_x + dx_s, st_y - st_h), (195, 200, 198), 5, cv2.LINE_AA)
        cv2.line(canvas, (st_x + dx_s, st_y), (st_x + dx_s, st_y - st_h), (250, 252, 250), 3, cv2.LINE_AA)
    cv2.line(canvas, (st_x - 10, st_y - st_h), (st_x + 10, st_y - st_h), (250, 252, 250), 3, cv2.LINE_AA)

    box_y1, box_y2 = height - 68, height - 16
    box_specs = [
        ("OFF", 30, 165, highlight_filter in ("Corridor", "OutsideOff")),
        ("MID", 180, 315, highlight_filter == "G-Stumps"),
        ("LEG", 330, 465, False),
    ]
    for b_lbl, bx1, bx2, b_hi in box_specs:
        fill_c = (28, 42, 48) if b_hi else (38, 42, 40)
        _blend_rect(canvas, bx1, box_y1, bx2, box_y2, fill_c, 0.68)
        if b_hi:
            cv2.rectangle(canvas, (bx1, box_y1), (bx2, box_y2), (80, 235, 255), 2, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(b_lbl, font, 0.82, 2)
        tx = bx1 + (bx2 - bx1 - tw) // 2
        ty = box_y1 + (box_y2 - box_y1 + th) // 2
        txt_c = (95, 245, 255) if b_hi else (242, 245, 242)
        cv2.putText(canvas, b_lbl, (tx + 1, ty + 1), font, 0.82, (15, 18, 15), 3, cv2.LINE_AA)
        cv2.putText(canvas, b_lbl, (tx, ty), font, 0.82, txt_c, 2, cv2.LINE_AA)

    if subtitle_badge:
        (bw, _bh), _ = cv2.getTextSize(subtitle_badge, font, 0.43, 1)
        bx1, by1 = max(276, width - bw - 24), 14
        bx2, by2 = width - 8, 42
        _blend_rect(canvas, bx1, by1, bx2, by2, (20, 28, 22), 0.84)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (90, 235, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, subtitle_badge, (bx1 + 8, by1 + 19), font, 0.43, (245, 250, 245), 1, cv2.LINE_AA)

    return canvas


def render_topdown_pitch_length_map(
    deliveries: list,
    width: int = 560,
    height: int = 960,
    show_wicket_labels: bool = True,
    bowler_type: Optional[str] = None,
) -> np.ndarray:
    """Render the 2D bird's-eye full-pitch pitching-point and length map."""
    del show_wicket_labels
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    tile_h = height // 6
    col_cols = [0, int(width * 0.08), int(width * 0.36), int(width * 0.64), int(width * 0.92), width]
    for r_i in range(7):
        y0, y1 = r_i * tile_h, min(height, (r_i + 1) * tile_h)
        for c_i in range(len(col_cols) - 1):
            x0, x1 = col_cols[c_i], col_cols[c_i + 1]
            canvas[y0:y1, x0:x1] = (82, 202, 75) if (r_i + c_i) % 2 == 0 else (68, 178, 58)

    cv2.rectangle(canvas, (68, 36), (476, 924), (148, 242, 158), -1)
    p_x1, p_y1, p_x2, p_y2 = 100, 56, 444, 904
    cv2.rectangle(canvas, (p_x1, p_y1), (p_x2, p_y2), (168, 204, 218), -1)
    cv2.rectangle(canvas, (p_x1, p_y1), (p_x2, p_y2), (125, 162, 145), 2)

    cx_p = (p_x1 + p_x2) // 2
    px_per_m_x = (p_x2 - p_x1) / PITCH_WIDTH_M
    st_hw = int(round(STUMPS_HALF_WIDTH_M * px_per_m_x))
    y_top_stumps, y_bot_stumps = 102, 858
    cv2.rectangle(canvas, (cx_p - st_hw, y_top_stumps), (cx_p + st_hw, y_bot_stumps), (132, 168, 186), -1)

    px_per_m = (y_bot_stumps - y_top_stumps) / PITCH_LENGTH_M

    def y_at_m(m_val: float) -> int:
        return int(round(y_top_stumps + m_val * px_per_m))

    ret_lx = int(round(cx_p - RETURN_CREASE_HALF_WIDTH_M * px_per_m_x))
    ret_rx = int(round(cx_p + RETURN_CREASE_HALF_WIDTH_M * px_per_m_x))
    wide_lx = int(round(cx_p - WIDE_GUIDELINE_HALF_WIDTH_M * px_per_m_x))
    wide_rx = int(round(cx_p + WIDE_GUIDELINE_HALF_WIDTH_M * px_per_m_x))

    for y_stump_line, y_pop_line in (
        (y_top_stumps, y_at_m(POPPING_CREASE_M)),
        (y_bot_stumps, y_at_m(PITCH_LENGTH_M - POPPING_CREASE_M)),
    ):
        cv2.line(canvas, (ret_lx, y_stump_line), (ret_rx, y_stump_line), (245, 245, 245), 2, cv2.LINE_AA)
        cv2.line(canvas, (p_x1 - 2, y_pop_line), (p_x2 + 2, y_pop_line), (250, 250, 250), 4, cv2.LINE_AA)
        cv2.line(canvas, (ret_lx, y_stump_line), (ret_lx, y_pop_line), (245, 245, 245), 2, cv2.LINE_AA)
        cv2.line(canvas, (ret_rx, y_stump_line), (ret_rx, y_pop_line), (245, 245, 245), 2, cv2.LINE_AA)
        cv2.line(canvas, (wide_lx, y_stump_line), (wide_lx, y_pop_line), (165, 55, 45), 2, cv2.LINE_AA)
        cv2.line(canvas, (wide_rx, y_stump_line), (wide_rx, y_pop_line), (165, 55, 45), 2, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    for dm in (2.0, 4.0, 6.0, 8.0, HALFWAY_M):
        ym = y_at_m(dm)
        draw_dashed_line(canvas, (48, ym), (496, ym), (45, 52, 45), 1, 4, 4)
        d_txt = "HALF" if dm == HALFWAY_M else f"{int(dm)}m"
        cv2.putText(canvas, d_txt, (16, ym - 3), font, 0.54, (240, 248, 240), 1, cv2.LINE_AA)

    modes = {item["traj"].bowler_type.lower() for item in deliveries}
    zone_mode = bowler_type.lower() if bowler_type else (next(iter(modes)) if len(modes) == 1 else "pace")
    for name, lower, upper in length_zones(zone_mode):
        if name == "Full Toss":
            continue
        label_y = y_at_m((lower + min(upper, HALFWAY_M)) / 2.0)
        cv2.putText(canvas, name, (16, label_y), font, 0.42, (25, 35, 25), 1, cv2.LINE_AA)

    for item in deliveries:
        t = item["traj"]
        by = y_at_m(t.pitching_distance_m)
        bx = int(round(cx_p + t.lateral_offset_m * px_per_m_x))
        if t.pitching_length_zone == "Full":
            dot_bgr = (35, 235, 45)
        elif t.corridor_of_uncertainty or t.pitching_line == "OUTSIDE OFF":
            dot_bgr = (225, 135, 30)
        elif t.bowler_type == "spin":
            dot_bgr = (215, 115, 220)
        else:
            dot_bgr = (25, 25, 235)

        cv2.circle(canvas, (bx, by), 7, (250, 250, 250), -1, cv2.LINE_AA)
        cv2.circle(canvas, (bx, by), 6, dot_bgr, -1, cv2.LINE_AA)

    return canvas


class PitchingDetailsRenderer:
    """Renders per-delivery pitching-point maps and aggregate coaching analytics."""

    _ZONE_STYLES = LENGTH_ZONE_STYLES

    @classmethod
    def zones_for(
        cls, bowler_type: str
    ) -> List[Tuple[str, float, float, Tuple[int, int, int], Tuple[int, int, int]]]:
        return [
            (name, lower, upper, *cls._ZONE_STYLES[name])
            for name, lower, upper in length_zones(bowler_type)
        ]

    @staticmethod
    def _draw_3d_sphere_marker(
        canvas: np.ndarray,
        center: Tuple[int, int],
        radius: int = 8,
        style: str = "red",
    ) -> None:
        cx, cy = center
        cv2.ellipse(
            canvas, (cx + 1, cy + 3), (radius, max(3, int(radius * 0.55))), 0, 0, 360, (25, 30, 25), -1, cv2.LINE_AA
        )
        palette = {
            "red": ((25, 25, 145), (38, 42, 225), (145, 155, 255)),
            "blue": ((135, 45, 20), (225, 95, 45), (255, 185, 145)),
            "yellow": ((20, 145, 175), (45, 225, 245), (185, 250, 255)),
        }
        edge_c, body_c, hi_c = palette.get(style, ((135, 140, 145), (232, 236, 240), (255, 255, 255)))
        cv2.circle(canvas, (cx, cy), radius, edge_c, -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), max(2, radius - 1), body_c, -1, cv2.LINE_AA)
        cv2.circle(
            canvas,
            (cx - max(1, radius // 3), cy - max(1, radius // 3)),
            max(1, radius // 3),
            hi_c,
            -1,
            cv2.LINE_AA,
        )

    def render_standalone_analytics_board(
        self,
        deliveries: List[Tuple[str, PitchingPointResult]],
        width: int = 1280,
        height: int = 720,
        sample_type: str = "wickets",
    ) -> np.ndarray:
        """Render the Dual-View Broadcast Pitch Map and Length-Zone Analytics Board."""
        sample_prefix = "W" if sample_type == "wickets" else "D"
        heading = (
            "MATCH WICKET DELIVERIES: BALL PITCHING DETAILS & LENGTH-ZONE ANALYTICS"
            if sample_type == "wickets"
            else "DELIVERY PITCHING ANALYSIS: BALL LOCATION & LENGTH-ZONE SUMMARY"
        )
        stripe_mask = ((np.arange(height) // 28) % 2 == 0)[:, None, None]
        board = np.where(
            stripe_mask,
            np.array([84, 144, 104], dtype=np.uint8),
            np.array([76, 136, 96], dtype=np.uint8),
        )
        board = np.broadcast_to(board, (height, width, 3)).copy()

        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.rectangle(board, (0, 0), (width, 54), (20, 26, 22), -1)
        cv2.putText(board, heading, (22, 35), font, 0.70, (245, 248, 245), 1, cv2.LINE_AA)

        lp_geom = PitchGeometry(
            bbox=(75.0, 175.0, 525.0, 675.0),
            raw_py1=175.0,
            top_y=175.0,
            bottom_y=675.0,
            top_left_x=120.0,
            top_right_x=480.0,
            bottom_left_x=70.0,
            bottom_right_x=530.0,
            stumps_center_top_x=300.0,
            stumps_center_bottom_x=300.0,
            inline_half_width_top=(STUMPS_HALF_WIDTH_M / PITCH_WIDTH_M) * 360.0,
            inline_half_width_bottom=(STUMPS_HALF_WIDTH_M / PITCH_WIDTH_M) * 460.0,
            visible_length_m=PITCH_LENGTH_M,
        )
        self._draw_clean_pitch_surface(board, lp_geom, inline_bgr=(72, 82, 145), inline_alpha=0.52)

        cv2.putText(board, "Broadcast Pitch Map", (185, 86), font, 0.60, (250, 250, 250), 1, cv2.LINE_AA)
        leg_x, leg_y, leg_w, leg_h = 465, 66, 170, 108
        _blend_rect(board, leg_x, leg_y, leg_x + leg_w, leg_y + leg_h, (28, 34, 26), 0.84)
        cv2.rectangle(board, (leg_x, leg_y), (leg_x + leg_w, leg_y + leg_h), (140, 150, 135), 1)
        for idx_l, (l_txt, l_col) in enumerate(
            [("Good Length", "red"), ("Full Length", "blue"), ("Yorker", "yellow"), ("Short", "white")]
        ):
            ly = leg_y + 21 + idx_l * 23
            self._draw_3d_sphere_marker(board, (leg_x + 18, ly - 4), radius=6, style=l_col)
            cv2.putText(board, l_txt, (leg_x + 34, ly + 1), font, 0.44, (245, 245, 245), 1, cv2.LINE_AA)

        for dm, dlabel in [(2.0, "2m"), (4.0, "4m"), (6.0, "6m"), (8.0, "8m"), (HALFWAY_M, "HALFWAY")]:
            ym = int(round(lp_geom.y_at_distance_m(dm)))
            _, rx = lp_geom.pitch_x_bounds_at_y(ym)
            cv2.line(board, (int(rx) - 6, ym), (int(rx) + 8, ym), (230, 230, 230), 1, cv2.LINE_AA)
            tx = int(rx) + 12
            cv2.putText(board, dlabel, (tx + 1, ym + 5), font, 0.50, (30, 35, 30), 2, cv2.LINE_AA)
            cv2.putText(board, dlabel, (tx, ym + 4), font, 0.50, (240, 242, 240), 1, cv2.LINE_AA)

        pts_left = []
        for idx_d, (_d_name, t) in enumerate(deliveries):
            xm, ym = lp_geom.pitch_to_image(t.lateral_offset_m, t.pitching_distance_m)
            col = "red" if t.pitching_length_zone == "Good" else ("blue" if t.pitching_length_zone == "Full" else "yellow")
            pts_left.append((idx_d + 1, int(round(xm)), int(round(ym)), t, col))

        for _w_no, bx, by, _t, col in pts_left:
            self._draw_3d_sphere_marker(board, (bx, by), radius=8, style=col)

        placed_y: List[int] = []
        for w_no, bx, by, t, _col in sorted(pts_left, key=lambda item: item[2]):
            ty = by
            for py in placed_y:
                if abs(ty - py) < 20:
                    ty = py + 20
            placed_y.append(ty)
            if t.lateral_offset_norm < -0.02:
                tx = max(14, bx - 168)
                cv2.line(board, (bx - 9, by), (tx + 152, ty - 3), (225, 225, 225), 1, cv2.LINE_AA)
            else:
                tx = bx + 16
                cv2.line(board, (bx + 9, by), (tx - 4, ty - 3), (225, 225, 225), 1, cv2.LINE_AA)
            lbl = f"{sample_prefix}{w_no}: {t.pitching_distance_m:.1f}m ({t.pitching_line})"
            cv2.putText(board, lbl, (tx + 1, ty + 2), font, 0.42, (20, 20, 20), 2, cv2.LINE_AA)
            cv2.putText(board, lbl, (tx, ty + 1), font, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        rp_geom = PitchGeometry(
            bbox=(760.0, 175.0, 1150.0, 675.0),
            raw_py1=175.0,
            top_y=175.0,
            bottom_y=675.0,
            top_left_x=815.0,
            top_right_x=1095.0,
            bottom_left_x=755.0,
            bottom_right_x=1155.0,
            stumps_center_top_x=955.0,
            stumps_center_bottom_x=955.0,
            inline_half_width_top=11.0,
            inline_half_width_bottom=15.0,
            visible_length_m=PITCH_LENGTH_M,
        )
        cv2.putText(board, "Length-Zone Analytics Map", (815, 86), font, 0.60, (250, 250, 250), 1, cv2.LINE_AA)
        self._draw_clean_pitch_surface(board, rp_geom, inline_bgr=(165, 58, 38), inline_alpha=0.0)

        zone_modes = {t.bowler_type.lower() for _, t in deliveries}
        zone_mode = next(iter(zone_modes)) if len(zone_modes) == 1 else "pace"
        zone_specs = self.zones_for(zone_mode)
        zone_counts = {z[0]: 0 for z in zone_specs}
        for _, t in deliveries:
            zone_counts[t.pitching_length_zone] = zone_counts.get(t.pitching_length_zone, 0) + 1
        total_d = max(1, len(deliveries))

        ov_r = board.copy()
        for _z_name, d0, d1, fill_bgr, _ in zone_specs:
            poly = rp_geom.band_polygon(d0, min(d1, rp_geom.visible_length_m))
            cv2.fillPoly(ov_r, [poly], fill_bgr, lineType=cv2.LINE_AA)
        cv2.addWeighted(ov_r, 0.62, board, 0.38, 0, dst=board)

        board = draw_royal_blue_pitch_strip(board, rp_geom)
        self._draw_creases_and_stumps(board, rp_geom, draw_bottom_stumps=True)

        for dm, dlabel in [(0.0, "STUMPS"), (2.0, "2M"), (4.0, "4M"), (6.0, "6M"), (8.0, "8M"), (HALFWAY_M, "HALFWAY")]:
            ym = int(round(rp_geom.y_at_distance_m(dm)))
            _, rx = rp_geom.pitch_x_bounds_at_y(ym)
            cv2.putText(board, dlabel, (int(rx) - 24, ym + 4), font, 0.38, (245, 245, 245), 1, cv2.LINE_AA)

        for z_name, d0, d1, _, label_bgr in zone_specs:
            d_mid = 0.5 * (d0 + min(d1, rp_geom.visible_length_m))
            ym = int(round(rp_geom.y_at_distance_m(d_mid)))
            lx, rx = rp_geom.pitch_x_bounds_at_y(ym)
            pct = int(round(100.0 * zone_counts.get(z_name, 0) / total_d))
            cv2.putText(board, f"{pct}%", (int(lx) - 62, ym + 5), font, 0.56, label_bgr, 2, cv2.LINE_AA)
            if z_name != "Full Toss":
                cv2.putText(board, z_name, (int(rx) + 28, ym + 5), font, 0.56, label_bgr, 2, cv2.LINE_AA)

        pts_right = []
        for idx_d, (_d_name, t) in enumerate(deliveries):
            xm, ym = rp_geom.pitch_to_image(t.lateral_offset_m, t.pitching_distance_m)
            pts_right.append((idx_d + 1, int(round(xm)), int(round(ym)), t))

        for _w_no, bx, by, _t in pts_right:
            self._draw_3d_sphere_marker(board, (bx, by), radius=6, style="white")

        placed_ry: List[int] = []
        for w_no, bx, by, t in sorted(pts_right, key=lambda item: item[2]):
            ty = by
            for py in placed_ry:
                if abs(ty - py) < 17:
                    ty = py + 17
            placed_ry.append(ty)
            tx = bx - 98 if t.lateral_offset_norm < 0.0 else bx + 14
            cv2.putText(board, f"{sample_prefix}{w_no} ({t.pitching_distance_m:.1f}m)", (tx + 1, ty + 4), font, 0.39, (20, 20, 20), 2, cv2.LINE_AA)
            cv2.putText(board, f"{sample_prefix}{w_no} ({t.pitching_distance_m:.1f}m)", (tx, ty + 3), font, 0.39, (255, 255, 255), 1, cv2.LINE_AA)

        return board

    @staticmethod
    def _draw_clean_pitch_surface(
        canvas: np.ndarray,
        geom: PitchGeometry,
        inline_bgr: Tuple[int, int, int] = (72, 82, 145),
        inline_alpha: float = 0.50,
    ) -> None:
        pitch_poly = np.array(
            [
                [int(round(geom.top_left_x)), int(round(geom.top_y - 12))],
                [int(round(geom.top_right_x)), int(round(geom.top_y - 12))],
                [int(round(geom.bottom_right_x)), int(round(geom.bottom_y))],
                [int(round(geom.bottom_left_x)), int(round(geom.bottom_y))],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [pitch_poly], (132, 154, 162), lineType=cv2.LINE_AA)

        if inline_alpha > 0:
            ov = canvas.copy()
            cv2.fillPoly(ov, [geom.inline_strip_polygon()], inline_bgr, lineType=cv2.LINE_AA)
            cv2.addWeighted(ov, inline_alpha, canvas, 1.0 - inline_alpha, 0, dst=canvas)

        PitchingDetailsRenderer._draw_creases_and_stumps(canvas, geom, draw_bottom_stumps=False)

    @staticmethod
    def _draw_creases_and_stumps(
        canvas: np.ndarray, geom: PitchGeometry, draw_bottom_stumps: bool = False
    ) -> None:
        def _pt(x_m: float, y_m: float) -> Tuple[int, int]:
            px, py = geom.pitch_to_image(x_m, y_m)
            return int(round(px)), int(round(py))

        y_top = int(round(geom.top_y))
        y_pop = int(round(geom.y_at_distance_m(POPPING_CREASE_M)))
        lx_p, rx_p = geom.pitch_x_bounds_at_y(y_pop)
        crease_lt, crease_rt = _pt(-RETURN_CREASE_HALF_WIDTH_M, 0.0), _pt(RETURN_CREASE_HALF_WIDTH_M, 0.0)
        crease_lp, crease_rp = _pt(-RETURN_CREASE_HALF_WIDTH_M, POPPING_CREASE_M), _pt(RETURN_CREASE_HALF_WIDTH_M, POPPING_CREASE_M)

        cv2.line(canvas, crease_lt, crease_rt, (235, 235, 235), 2, cv2.LINE_AA)
        cv2.line(canvas, (int(round(lx_p)), y_pop), (int(round(rx_p)), y_pop), (242, 242, 242), 2, cv2.LINE_AA)
        cv2.line(canvas, crease_lt, crease_lp, (242, 242, 242), 2, cv2.LINE_AA)
        cv2.line(canvas, crease_rt, crease_rp, (242, 242, 242), 2, cv2.LINE_AA)
        for side in (-1.0, 1.0):
            cv2.line(
                canvas,
                _pt(side * WIDE_GUIDELINE_HALF_WIDTH_M, 0.0),
                _pt(side * WIDE_GUIDELINE_HALF_WIDTH_M, POPPING_CREASE_M),
                (165, 55, 45),
                1,
                cv2.LINE_AA,
            )

        stump_offsets = (-STUMPS_HALF_WIDTH_M, 0.0, STUMPS_HALF_WIDTH_M)
        stump_height_px = max(3, int(round(geom.height / PITCH_LENGTH_M * STUMPS_HEIGHT_M)))
        for offset in stump_offsets:
            stump_x = int(round(geom.pitch_to_image(offset, 0.0)[0]))
            cv2.line(canvas, (stump_x, y_top), (stump_x, y_top - stump_height_px), (165, 205, 225), 2, cv2.LINE_AA)

        if draw_bottom_stumps:
            y_bot = int(round(geom.y_at_distance_m(PITCH_LENGTH_M)))
            ret_l, ret_r = _pt(-RETURN_CREASE_HALF_WIDTH_M, PITCH_LENGTH_M), _pt(RETURN_CREASE_HALF_WIDTH_M, PITCH_LENGTH_M)
            ret_lp, ret_rp = (
                _pt(-RETURN_CREASE_HALF_WIDTH_M, PITCH_LENGTH_M - POPPING_CREASE_M),
                _pt(RETURN_CREASE_HALF_WIDTH_M, PITCH_LENGTH_M - POPPING_CREASE_M),
            )
            cv2.line(canvas, ret_l, ret_r, (242, 242, 242), 2, cv2.LINE_AA)
            cv2.line(
                canvas,
                _pt(-PITCH_HALF_WIDTH_M, PITCH_LENGTH_M - POPPING_CREASE_M),
                _pt(PITCH_HALF_WIDTH_M, PITCH_LENGTH_M - POPPING_CREASE_M),
                (242, 242, 242),
                2,
                cv2.LINE_AA,
            )
            cv2.line(canvas, ret_l, ret_lp, (242, 242, 242), 2, cv2.LINE_AA)
            cv2.line(canvas, ret_r, ret_rp, (242, 242, 242), 2, cv2.LINE_AA)
            for side in (-1.0, 1.0):
                cv2.line(
                    canvas,
                    _pt(side * WIDE_GUIDELINE_HALF_WIDTH_M, PITCH_LENGTH_M),
                    _pt(side * WIDE_GUIDELINE_HALF_WIDTH_M, PITCH_LENGTH_M - POPPING_CREASE_M),
                    (165, 55, 45),
                    1,
                    cv2.LINE_AA,
                )
            for offset in stump_offsets:
                stump_x = int(round(geom.pitch_to_image(offset, PITCH_LENGTH_M)[0]))
                cv2.line(canvas, (stump_x, y_bot), (stump_x, y_bot - stump_height_px), (145, 185, 210), 2, cv2.LINE_AA)

    def render_heatmap_analytics_dashboard(
        self,
        deliveries: List[Tuple[str, PitchingPointResult]],
        output_dir: str,
        sample_type: str = "wickets",
    ) -> Dict[str, str]:
        """Generate the 4 approved pitch/heatmap PNG artifacts and interactive HTML report."""
        gc.collect()
        os.makedirs(output_dir, exist_ok=True)
        total_w = max(1, len(deliveries))
        sample_prefix = "W" if sample_type == "wickets" else "D"
        sample_name = "Wicket" if sample_type == "wickets" else "Delivery"
        sample_name_plural = "Wickets" if sample_type == "wickets" else "Deliveries"
        sample_count_name = sample_name if total_w == 1 else sample_name_plural
        hm_items = [
            {"w_id": f"{sample_prefix}{i + 1}", "clip_id": stem_name, "traj": result}
            for i, (stem_name, result) in enumerate(deliveries)
        ]

        p1_path = os.path.join(output_dir, "pitch_kde_heatmap_12_wickets.png")
        cv2.imwrite(p1_path, render_broadcast_pitch_heatmap(hm_items, width=680, height=640))

        g2_img = render_topdown_pitch_length_map(hm_items, width=560, height=960)
        p2_path = os.path.join(output_dir, "output_2_topdown_pitch_length_map.png")
        cv2.imwrite(p2_path, g2_img)

        g3_img = self.render_standalone_analytics_board(deliveries, sample_type=sample_type)
        p3_path = os.path.join(output_dir, "output_3_broadcast_and_length_zone_pitch_map.png")
        cv2.imwrite(p3_path, g3_img)

        matrix_png = render_line_length_matrix(
            hm_items, output_dir, total_w, sample_count_name, sample_name_plural
        )

        html_report_path = os.path.join(output_dir, "coach_wicket_zone_heatmap_report.html")
        if sample_type == "deliveries":
            html_doc = build_deliveries_report_html(hm_items, total_w, g3_img, g2_img, matrix_png)
        else:
            stump_good = sum(1 for d in hm_items if d["traj"].matrix_18_cell == "G-Stumps")
            corridor_all = sum(1 for d in hm_items if d["traj"].corridor_of_uncertainty)
            outside_off = sum(1 for d in hm_items if d["traj"].pitching_line == "OUTSIDE OFF")
            good_all = sum(1 for d in hm_items if d["traj"].pitching_length_zone == "Good")

            z1_bcast = render_broadcast_pitch_heatmap(
                hm_items,
                highlight_filter="G-Stumps",
                subtitle_badge=f"GOOD + MID (STUMPS): {100.0 * stump_good / total_w:.1f}% ({stump_good}/{total_w} {sample_count_name.upper()})",
            )
            z2_bcast = render_broadcast_pitch_heatmap(
                hm_items,
                highlight_filter="OutsideOff",
                subtitle_badge=f"OFF CORRIDOR: {100.0 * outside_off / total_w:.1f}% ({outside_off}/{total_w} {sample_count_name.upper()}; {100.0 * corridor_all / total_w:.1f}% IN 30CM)",
            )
            z3_bcast = render_broadcast_pitch_heatmap(
                hm_items,
                highlight_filter="GoodLength",
                subtitle_badge=f"GOOD LENGTH ZONE: {100.0 * good_all / total_w:.1f}% ({good_all}/{total_w} {sample_count_name.upper()})",
            )
            html_doc = build_wickets_report_html(
                hm_items, total_w, sample_count_name, g3_img, z1_bcast, z2_bcast, z3_bcast
            )

        with open(html_report_path, "w", encoding="utf-8") as hf:
            hf.write(html_doc)

        gc.collect()
        return {
            "pitch_kde_heatmap_12_wickets": p1_path,
            "output_2_topdown_pitch_length_map": p2_path,
            "output_3_broadcast_and_length_zone_pitch_map": p3_path,
            "line_length_matrix_heatmap": matrix_png,
            "coach_wicket_zone_heatmap_report_html": html_report_path,
        }
