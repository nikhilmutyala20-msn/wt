"""Line x length matrix plot and HTML coaching report builders."""

from __future__ import annotations

import base64
import html
import os
from typing import List

import cv2
import numpy as np

from backend.config import POPPING_CREASE_M

LENGTH_ORDER = [
    f"Full Toss (<{POPPING_CREASE_M:.2f}m)",
    "Yorker (1.22-2.20m)",
    "Full (2.20-5.00m Pace / 2.20-3.00m Spin)",
    "Good (5.00-8.00m Pace / 3.00-5.20m Spin)",
    "Short (>8.00m Pace / >5.20m Spin)",
]
LENGTH_KEYS = ["Full Toss", "Yorker", "Full", "Good", "Short"]
LINE_ORDER = [
    "Wide Outside Off\n(>30cm Off)",
    "Corridor of Uncertainty\n(0-30cm Off)",
    "In-Line\n(Stump-to-Stump)",
    "Outside Leg\n(Pads)",
]
LINE_KEYS = ["WideOff", "CorridorOff", "Stumps", "OutsideLeg"]


def encode_png_data_uri(image: np.ndarray) -> str:
    encoded_ok, encoded_image = cv2.imencode(".png", image)
    if not encoded_ok:
        raise RuntimeError("Could not encode an image for the coaching HTML report.")
    return "data:image/png;base64," + base64.b64encode(encoded_image).decode("ascii")


def render_line_length_matrix(
    hm_items: List[dict],
    output_dir: str,
    total_w: int,
    sample_count_name: str,
    sample_name_plural: str,
) -> str:
    """Render and save the 2D Line x Length percentage matrix PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    mat_counts = np.zeros((5, 4), dtype=int)
    mat_wickets = [[[] for _ in range(4)] for _ in range(5)]
    for item in hm_items:
        t = item["traj"]
        r_i = LENGTH_KEYS.index(t.pitching_length_zone) if t.pitching_length_zone in LENGTH_KEYS else 3
        cell = t.matrix_18_cell if isinstance(t.matrix_18_cell, str) else ""
        l_code = cell.split("-")[1] if "-" in cell else "Stumps"
        c_i = LINE_KEYS.index(l_code) if l_code in LINE_KEYS else 2
        mat_counts[r_i, c_i] += 1
        mat_wickets[r_i][c_i].append(item["w_id"])

    mat_pct = (mat_counts / float(total_w)) * 100.0
    fig, ax = plt.subplots(figsize=(8.2, 6.2), dpi=150)
    fig.patch.set_facecolor("#141a16")
    ax.set_facecolor("#141a16")
    cmap = LinearSegmentedColormap.from_list("wicket_heat", ["#1e2923", "#1f5f5b", "#d97724", "#e63946"])
    im = ax.imshow(mat_pct, cmap=cmap, aspect="auto", vmin=0, vmax=max(55.0, float(mat_pct.max())))
    ax.set_xticks(np.arange(4))
    ax.set_yticks(np.arange(5))
    ax.set_xticklabels(LINE_ORDER, color="#f0f4f1", fontsize=8.5, fontweight="bold")
    ax.set_yticklabels(LENGTH_ORDER, color="#f0f4f1", fontsize=8.5, fontweight="bold")
    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False, colors="#f0f4f1")

    for i in range(5):
        for j in range(4):
            cnt = mat_counts[i, j]
            pct = mat_pct[i, j]
            w_items = mat_wickets[i][j]
            w_list = (
                ", ".join(w_items[:3]) + ",\n" + ", ".join(w_items[3:])
                if len(w_items) > 3
                else ", ".join(w_items)
            )
            txt_col = "#ffffff" if pct >= 15 else ("#e2ece9" if cnt > 0 else "#6c7d74")
            main_txt = f"{pct:.1f}%\n({cnt}/{total_w} {sample_count_name})" + (
                f"\n[{w_list}]" if w_list else ""
            )
            ax.text(
                j,
                i,
                main_txt,
                ha="center",
                va="center",
                color=txt_col,
                fontsize=8.8 if w_list else 8.2,
                fontweight="bold" if cnt > 0 else "normal",
            )

    for spine in ax.spines.values():
        spine.set_edgecolor("#4a5d52")
        spine.set_linewidth(1.2)
    ax.set_xticks(np.arange(5) - 0.5, minor=True)
    ax.set_yticks(np.arange(6) - 0.5, minor=True)
    ax.grid(which="minor", color="#3a4a40", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_title(
        f"2D LINE x LENGTH {sample_name_plural.upper()} MATRIX (% OF {total_w} {sample_count_name.upper()})",
        color="#f5faf7",
        fontsize=11.5,
        fontweight="bold",
        pad=16,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#f0f4f1")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#f0f4f1", fontsize=8.5)
    cbar.set_label(f"% of Total {sample_name_plural}", color="#f0f4f1", fontsize=9.0)
    plt.tight_layout()

    matrix_png = os.path.join(output_dir, "line_length_matrix_heatmap.png")
    plt.savefig(matrix_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return matrix_png


def _build_delivery_rows_html(hm_items: List[dict]) -> str:
    rows = []
    for d in hm_items:
        t = d["traj"]
        safe_clip = html.escape(str(d["clip_id"]))
        corr_str = (
            "<strong>YES</strong>"
            if t.corridor_of_uncertainty
            else ("No (Wide Off)" if t.pitching_line == "OUTSIDE OFF" else "No")
        )
        rows.append(
            f"<tr><td><strong>{html.escape(d['w_id'])}</strong></td><td><code>{safe_clip}</code></td>"
            f"<td>{html.escape(t.bowler_type.upper())} / {html.escape(t.batter_hand)}</td>"
            f"<td>{t.pitching_distance_m:.2f} m</td>"
            f"<td>{html.escape(t.pitching_length_zone)}</td><td>{html.escape(t.pitching_line)}</td>"
            f"<td>{corr_str}</td>"
            f"<td><code>{html.escape(t.matrix_18_cell)}</code></td><td>{t.lateral_offset_m:+.2f} m</td></tr>"
        )
    return "".join(rows)


def build_deliveries_report_html(
    hm_items: List[dict],
    total_w: int,
    g3_img: np.ndarray,
    g2_img: np.ndarray,
    matrix_png: str,
) -> str:
    matrix_img = cv2.imread(matrix_png)
    if matrix_img is None:
        raise RuntimeError("Could not read the generated delivery matrix image.")
    sample_caption = "delivery" if total_w == 1 else "deliveries"
    rows_html = _build_delivery_rows_html(hm_items)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Delivery Pitching Analysis</title>
  <style>
    body {{ max-width: 1000px; margin: 0 auto; padding: 28px; color: #17211b; font: 16px/1.55 Arial, sans-serif; }}
    header {{ padding: 22px; background: #12402b; color: white; }}
    h1, h2 {{ margin-top: 0; }}
    section {{ margin: 24px 0; }}
    .note {{ padding: 14px; background: #fff7df; border-left: 4px solid #d59a13; }}
    img {{ display: block; max-width: 100%; height: auto; margin: 16px auto; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ padding: 8px; border-bottom: 1px solid #d5ddd7; text-align: left; }}
    code {{ overflow-wrap: anywhere; }}
  </style>
</head>
<body>
  <header>
    <h1>Delivery Pitching Analysis</h1>
    <p>{total_w} tracked {sample_caption} in this analysis</p>
  </header>
  <section class="note">
    This report summarizes estimated pitching locations from internal ball tracking and bounce detection.
    Individual Clips mode does not verify whether a delivery resulted in a wicket. Percentages describe
    only this uploaded sample and are not match-level statistics.
  </section>
  <section>
    <h2>Pitch map</h2>
    <img src="{encode_png_data_uri(g3_img)}" alt="Delivery pitch location map">
    <img src="{encode_png_data_uri(g2_img)}" alt="Top-down delivery pitching location map">
  </section>
  <section>
    <h2>Line and length distribution</h2>
    <img src="{encode_png_data_uri(matrix_img)}" alt="Line and length delivery matrix">
  </section>
  <section>
    <h2>Pitching-point estimates</h2>
    <table>
      <thead><tr><th>Sample</th><th>Clip</th><th>Bowler / batter</th><th>Distance</th><th>Length</th><th>Line</th><th>Corridor</th><th>Matrix</th><th>Offset</th></tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
  </section>
</body>
</html>"""


def build_wickets_report_html(
    hm_items: List[dict],
    total_w: int,
    sample_count_name: str,
    g3_img: np.ndarray,
    z1_bcast: np.ndarray,
    z2_bcast: np.ndarray,
    z3_bcast: np.ndarray,
) -> str:
    stump_good = [d for d in hm_items if d["traj"].matrix_18_cell == "G-Stumps"]
    corridor_all = [d for d in hm_items if d["traj"].corridor_of_uncertainty]
    outside_off_all = [d for d in hm_items if d["traj"].pitching_line == "OUTSIDE OFF"]
    good_all = [d for d in hm_items if d["traj"].pitching_length_zone == "Good"]
    danger_all = [
        d for d in hm_items
        if d["traj"].pitching_line == "IN-LINE" or d["traj"].corridor_of_uncertainty
    ]
    in_line_all = [d for d in hm_items if d["traj"].pitching_line == "IN-LINE"]

    def _ids(group: List[dict]) -> str:
        return html.escape(", ".join(d["w_id"] for d in group) or "None")

    rows_html = _build_delivery_rows_html(hm_items)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Coach's Wicket-Taking Zone &amp; Pitch Heatmap Analysis Report</title>
  <style>
    :root {{ --primary: #12402b; --accent: #b83b2b; --text: #1c2420; --bg: #fcfdfb; }}
    @page {{ size: A4; margin: 20mm 18mm; background: var(--bg); }}
    *, *::before, *::after {{ box-sizing: border-box; }}
    html, body {{ margin: 0; padding: 0; background: var(--bg); }}
    body {{ font-family: 'Inter', 'Noto Sans', Arial, sans-serif; font-size: 10pt; line-height: 1.58; color: var(--text); max-width: 900px; margin: 0 auto; padding: 32px 40px; }}
    main.document-flow {{ width: 100%; margin: 0; padding: 0; }}
    h1 {{ font-family: 'Noto Serif', Georgia, serif; font-size: 19pt; line-height: 1.25; margin: 0 0 10px 0; color: #ffffff; }}
    h2 {{ font-family: 'Noto Serif', Georgia, serif; font-size: 13pt; line-height: 1.35; margin: 28px 0 12px 0; color: var(--primary); break-after: avoid; }}
    h3 {{ font-family: 'Noto Serif', Georgia, serif; font-size: 11pt; line-height: 1.35; margin: 20px 0 8px 0; color: var(--accent); break-after: avoid; }}
    p {{ margin: 0 0 12px 0; }}
    ul {{ margin: 0 0 14px 0; padding-left: 20px; }}
    li {{ margin-bottom: 6px; }}
    section {{ margin-bottom: 22px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 18px 0; }}
    th, td {{ text-align: left; padding: 8px 10px; font-size: 9.2pt; }}
    th {{ border-bottom: 2px solid var(--primary); font-weight: 600; color: var(--primary); }}
    td {{ border-bottom: 1px solid rgba(0,0,0,0.08); }}
    .full-bleed-header {{ background: var(--primary); color: #ffffff; padding: 22px 26px; margin-bottom: 22px; }}
    img {{ width: 100%; max-width: 100%; height: auto; object-fit: cover; display: block; }}
    figure {{ margin: 20px 0; break-inside: avoid; }}
    figcaption {{ font-size: 8.5pt; color: var(--text); opacity: 0.78; margin-top: 8px; }}
    tr {{ break-inside: avoid; }}
  </style>
</head>
<body>
  <main class="document-flow">
    <div class="full-bleed-header">
      <h1>Coach's Wicket-Taking Zone &amp; Pitch Heatmap Analysis Report</h1>
      <p style="margin: 0; font-size: 9.8pt; color: #e2f0e8;">
        Quantitative Line &amp; Length Pitching Telemetry, 2D Kernel Density Pitch Heatmaps, and Zone-by-Zone Breakdown Across {total_w} Wicket-Taking {sample_count_name}
      </p>
    </div>

    <section>
      <h2>1. Executive Coaching Takeaway: {100.0 * len(danger_all) / total_w:.1f}% of Wickets Fall Within the Stump-to-Corridor Channel</h2>
      <p>
        Across all <strong>{total_w} analyzed wicket-taking {sample_count_name.lower()}</strong>, camera-stabilized pitch homography (<code>pitch_detector.pt</code>) and pitch-corridor internal ball tracking with bounce detection (<code>ball_detector.pt</code>) quantify where deliveries pitched across standard coaching line and length zones:
      </p>
      <ul>
        <li><strong>Good-Length Stump-to-Stump Line (<code>G-Stumps</code> — {100.0 * len(stump_good) / total_w:.1f}%, {len(stump_good)} / {total_w})</strong>: {len(stump_good)} dismissals (<code>{_ids(stump_good)}</code>) pitched directly in-line with the stumps (<code>22.86 cm</code> wide) in the Good Length zone (pace 5.0–8.0 m; spin 3.0–5.2 m).</li>
        <li><strong>Corridor of Uncertainty (<code>0–30 cm</code> Outside Off Stump — {100.0 * len(corridor_all) / total_w:.1f}%, {len(corridor_all)} / {total_w}; {100.0 * len(outside_off_all) / total_w:.1f}% Total Outside Off)</strong>: {len(corridor_all)} wickets (<code>{_ids(corridor_all)}</code>) pitched within 30.5 cm outside off stump, with <strong>{len(outside_off_all)} of {total_w}</strong> pitching outside off stump overall.</li>
        <li><strong>Overall Good Length Band ({100.0 * len(good_all) / total_w:.1f}%, {len(good_all)} / {total_w})</strong>: Accounting for pace vs. spin conventions (<code>5.0–8.0 m</code> pace; <code>3.0–5.2 m</code> spin), <strong>{len(good_all)} of {total_w}</strong> deliveries bounced in the Good Length band.</li>
      </ul>
      <figure>
        <img src="{encode_png_data_uri(g3_img)}" alt="Broadcast Pitch Map and Length-Zone Analytics Map">
        <figcaption>Figure 1: Broadcast Pitch Map and Length-Zone Analytics Map.</figcaption>
      </figure>
    </section>

    <section>
      <h2>2. Wicket Distribution Summary by Pitch Zone (Line × Length Matrix)</h2>
      <table>
        <thead>
          <tr><th>Pitch Zone / Coaching Corridor</th><th>Physical Pitch Boundaries</th><th>Wickets Taken</th><th>% of Total Wickets</th><th>Wicket Delivery IDs in Zone</th></tr>
        </thead>
        <tbody>
          <tr><td><strong>Good-Length Stump Line (<code>G-Stumps</code>)</strong></td><td>In-Line with Stumps (±11.4 cm), Good Length</td><td><strong>{len(stump_good)} / {total_w}</strong></td><td><strong>{100.0 * len(stump_good) / total_w:.1f}%</strong></td><td><code>{_ids(stump_good)}</code></td></tr>
          <tr><td><strong>Corridor of Uncertainty (<code>0–30 cm Off</code>)</strong></td><td>0.00 m – 0.30 m Outside Off Stump</td><td><strong>{len(corridor_all)} / {total_w}</strong></td><td><strong>{100.0 * len(corridor_all) / total_w:.1f}%</strong></td><td><code>{_ids(corridor_all)}</code></td></tr>
          <tr><td><strong>Total Outside Off Stump (<code>Corridor + Wide Off</code>)</strong></td><td>&gt; 11.4 cm Outside Off Stump</td><td><strong>{len(outside_off_all)} / {total_w}</strong></td><td><strong>{100.0 * len(outside_off_all) / total_w:.1f}%</strong></td><td><code>{_ids(outside_off_all)}</code></td></tr>
          <tr><td><strong>Total In-Line with Stumps (<code>All Lengths</code>)</strong></td><td>Wicket-to-Wicket Strip (22.86 cm)</td><td><strong>{len(in_line_all)} / {total_w}</strong></td><td><strong>{100.0 * len(in_line_all) / total_w:.1f}%</strong></td><td><code>{_ids(in_line_all)}</code></td></tr>
          <tr><td><strong>Overall Good Length Band (<code>Pace + Spin</code>)</strong></td><td>Pace 5.0–8.0 m / Spin 3.0–5.2 m from Stumps</td><td><strong>{len(good_all)} / {total_w}</strong></td><td><strong>{100.0 * len(good_all) / total_w:.1f}%</strong></td><td><code>{_ids(good_all)}</code></td></tr>
          <tr><td><strong>Combined Danger Channel (<code>Stumps + Corridor</code>)</strong></td><td>Leg Stump to 30.5 cm Outside Off</td><td><strong>{len(danger_all)} / {total_w}</strong></td><td><strong>{100.0 * len(danger_all) / total_w:.1f}%</strong></td><td><code>{_ids(danger_all)}</code></td></tr>
        </tbody>
      </table>
    </section>

    <section>
      <h2>3. Visual Pitch Zone Spotlights</h2>
      <h3>Spotlight Zone 1: Good-Length Stump Line ({100.0 * len(stump_good) / total_w:.1f}% — {len(stump_good)} / {total_w})</h3>
      <figure>
        <img src="{encode_png_data_uri(z1_bcast)}" alt="Zone 1 Good-Length Stump Line" style="max-height: 250px; object-fit: contain;">
        <figcaption>Figure 2: Good-Length Stump Line (<code>G-Stumps</code>).</figcaption>
      </figure>

      <h3>Spotlight Zone 2: Corridor of Uncertainty ({100.0 * len(corridor_all) / total_w:.1f}% — {len(corridor_all)} / {total_w})</h3>
      <figure>
        <img src="{encode_png_data_uri(z2_bcast)}" alt="Zone 2 Corridor of Uncertainty" style="max-height: 250px; object-fit: contain;">
        <figcaption>Figure 3: Corridor of Uncertainty (<code>0–30 cm</code> Outside Off Stump).</figcaption>
      </figure>

      <h3>Spotlight Zone 3: Overall Good Length Band ({100.0 * len(good_all) / total_w:.1f}% — {len(good_all)} / {total_w})</h3>
      <figure>
        <img src="{encode_png_data_uri(z3_bcast)}" alt="Zone 3 Overall Good Length Band" style="max-height: 250px; object-fit: contain;">
        <figcaption>Figure 4: Overall Good Length Band across pace and spin boundaries.</figcaption>
      </figure>
    </section>

    <section>
      <h2>4. Pitching-Point Telemetry &amp; Line × Length Matrix Log</h2>
      <table>
        <thead>
          <tr><th>ID</th><th>Delivery Clip</th><th>Bowler / Hand</th><th>Pitching Distance</th><th>Length Zone</th><th>Pitching Line</th><th>Corridor (≤30cm)</th><th>Matrix Cell</th><th>Offset (m)</th></tr>
        </thead>
        <tbody>{rows_html}</tbody>
      </table>
    </section>
  </main>
</body>
</html>"""
