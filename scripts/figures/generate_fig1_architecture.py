#!/usr/bin/env python3
"""Generate publication-quality editable SVG, vector PDF, and 300-DPI PNG for Fig. 1 (PA-LoRA-IPTalker Architecture)."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

# Canvas geometry in exact points (183 mm double-column SCI width x 98 mm height)
W_MM = 183.0
H_MM = 98.0
PT_PER_MM = 72.0 / 25.4
W_PT = W_MM * PT_PER_MM   # 518.740 pt
H_PT = H_MM * PT_PER_MM   # 277.795 pt

# Palette (single accent #B91C1C for paper contributions; neutral slate/grey for frozen backbone)
C_INK = "#111827"
C_SUB = "#374151"
C_LINE = "#374151"
C_MUTE = "#6B7280"
C_ACCENT = "#B91C1C"
C_ACCENT_FILL = "#FEF2F2"
C_ACCENT_BAND = "#FEE2E2"
C_APP = "#1D4ED8"
C_APP_FILL = "#EFF6FF"
C_EXIST_FILL = "#F3F4F6"
C_EXIST_BORDER = "#4B5563"
C_CONT_BG = "#F9FAFB"
C_EXT_FILL = "#FFFFFF"
C_EXT_BORDER = "#6B7280"

FONT_SVG = "Arial, Helvetica, DejaVu Sans"


class SchematicBuilder:
    """Dual emitter producing identical SVG (<text> + semantic IDs) and Matplotlib PDF/PNG."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.svg_groups: dict[str, list[str]] = {}
        self.group_order: list[str] = []

        fig_w_in = W_MM / 25.4
        fig_h_in = H_MM / 25.4
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
        plt.rcParams["pdf.fonttype"] = 42
        plt.rcParams["ps.fonttype"] = 42
        self.fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=300)
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0.0, W_PT)
        self.ax.set_ylim(H_PT, 0.0)  # top-left origin matching SVG
        self.ax.axis("off")

    def _add_svg(self, gid: str, elem: str) -> None:
        if gid not in self.svg_groups:
            self.svg_groups[gid] = []
            self.group_order.append(gid)
        self.svg_groups[gid].append(elem)

    def rect(
        self,
        gid: str,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        stroke: str,
        lw: float = 0.75,
        rx: float = 2.5,
        dash: str | None = None,
    ) -> None:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self._add_svg(
            gid,
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'rx="{rx:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{lw:.2f}"{dash_attr}/>',
        )
        ls = "--" if dash else "-"
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={rx}",
            facecolor=fill,
            edgecolor=stroke,
            linewidth=lw,
            linestyle=ls,
            zorder=2,
        )
        self.ax.add_patch(patch)

    def text(
        self,
        gid: str,
        x: float,
        y: float,
        s: str,
        size: float = 5.8,
        weight: str = "normal",
        color: str = C_INK,
        anchor: str = "middle",
        va: str = "baseline",
    ) -> None:
        # SVG baseline vs Matplotlib mapping
        self._add_svg(
            gid,
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="{FONT_SVG}" font-size="{size:.2f}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>',
        )
        ha_map = {"start": "left", "middle": "center", "end": "right"}
        self.ax.text(
            x,
            y,
            s,
            fontsize=size,
            fontweight=weight,
            color=color,
            ha=ha_map[anchor],
            va=va,
            zorder=5,
        )

    def box_lines(
        self,
        gid: str,
        cx: float,
        y_center: float,
        lines: list[tuple[str, float, str, str]],
        line_gap: float = 7.4,
    ) -> None:
        n = len(lines)
        start_y = y_center - 0.5 * (n - 1) * line_gap + 2.0
        for i, (txt, sz, wt, col) in enumerate(lines):
            self.text(gid, cx, start_y + i * line_gap, txt, size=sz, weight=wt, color=col, anchor="middle")

    def polyline(
        self,
        gid: str,
        pts: list[tuple[float, float]],
        color: str = C_LINE,
        lw: float = 0.9,
        dash: str | None = None,
        arrow: bool = True,
        head_len: float = 4.0,
        head_w: float = 2.6,
    ) -> None:
        if len(pts) < 2:
            return
        # Shorten final segment slightly if arrow=True so tip stops cleanly at endpoint
        draw_pts = list(pts)
        x1, y1 = pts[-2]
        x2, y2 = pts[-1]
        dx, dy = x2 - x1, y2 - y1
        seg_len = math.hypot(dx, dy)
        if arrow and seg_len > head_len:
            ux, uy = dx / seg_len, dy / seg_len
            bx, by = x2 - ux * head_len, y2 - uy * head_len
            draw_pts[-1] = (bx, by)
        pts_str = " ".join(f"{px:.2f},{py:.2f}" for px, py in draw_pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self._add_svg(
            gid,
            f'<polyline points="{pts_str}" fill="none" stroke="{color}" stroke-width="{lw:.2f}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash_attr}/>',
        )
        xs = [p[0] for p in draw_pts]
        ys = [p[1] for p in draw_pts]
        ls = "--" if dash == "3,2" else (":" if dash == "1.5,1.5" else "-")
        self.ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=3)

        if arrow and seg_len > 1e-6:
            ux, uy = dx / seg_len, dy / seg_len
            px, py = -uy, ux
            bx, by = x2 - ux * head_len, y2 - uy * head_len
            p1 = (bx + px * (0.5 * head_w), by + py * (0.5 * head_w))
            p2 = (bx - px * (0.5 * head_w), by - py * (0.5 * head_w))
            poly_str = f"{x2:.2f},{y2:.2f} {p1[0]:.2f},{p1[1]:.2f} {p2[0]:.2f},{p2[1]:.2f}"
            self._add_svg(gid, f'<polygon points="{poly_str}" fill="{color}"/>')
            self.ax.add_patch(Polygon([pts[-1], p1, p2], closed=True, facecolor=color, edgecolor="none", zorder=4))

    def dot(self, gid: str, x: float, y: float, r: float = 1.6, color: str = C_LINE) -> None:
        self._add_svg(gid, f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{color}"/>')
        circ = plt.Circle((x, y), r, facecolor=color, edgecolor="none", zorder=4)
        self.ax.add_patch(circ)

    def step_badge(self, gid: str, x: float, y: float, num: str, accent: bool = False) -> None:
        bg = C_ACCENT if accent else C_INK
        self._add_svg(gid, f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.3" fill="{bg}"/>')
        self.ax.add_patch(plt.Circle((x, y), 4.3, facecolor=bg, edgecolor="none", zorder=6))
        self._add_svg(
            gid,
            f'<text x="{x:.2f}" y="{y + 1.8:.2f}" font-family="{FONT_SVG}" font-size="5.10" '
            f'font-weight="bold" fill="#FFFFFF" text-anchor="middle">{escape(num)}</text>',
        )
        self.ax.text(x, y + 1.8, num, fontsize=5.1, fontweight="bold", color="#FFFFFF", ha="center", va="baseline", zorder=7)

    def curve_smoothstep_inset(self, gid: str, x: float, y: float, w: float, h: float) -> None:
        # Mini axes
        self.rect(gid, x, y, w, h, fill="#FFFFFF", stroke="#D1D5DB", lw=0.5, rx=1.5)
        pad_l, pad_r, pad_t, pad_b = 4.0, 4.0, 3.0, 6.5
        px0, px1 = x + pad_l, x + w - pad_r
        py0, py1 = y + pad_t, y + h - pad_b
        # Axis baseline
        self.polyline(gid, [(px0, py1), (px1, py1)], color="#9CA3AF", lw=0.45, arrow=False)
        self.polyline(gid, [(px0, py0), (px0, py1)], color="#9CA3AF", lw=0.45, arrow=False)
        # Smoothstep points over |yaw| in [0, 55]
        pts = []
        for i in range(28):
            yaw = 55.0 * i / 27.0
            u = max(0.0, min(1.0, (yaw - 12.0) / 28.0))
            g = u * u * (3.0 - 2.0 * u)
            cx = px0 + (yaw / 55.0) * (px1 - px0)
            cy = py1 - g * (py1 - py0)
            pts.append((cx, cy))
        self.polyline(gid, pts, color=C_ACCENT, lw=1.1, arrow=False)
        self.text(gid, px0 + 1.0, py1 + 4.8, "0", size=5.0, color=C_SUB, anchor="start")
        self.text(gid, px0 + (12.0 / 55.0) * (px1 - px0), py1 + 4.8, "12", size=5.0, color=C_ACCENT, anchor="middle")
        self.text(gid, px0 + (40.0 / 55.0) * (px1 - px0), py1 + 4.8, "40", size=5.0, color=C_ACCENT, anchor="middle")
        self.text(gid, px1, py0 + 4.0, "g=1", size=5.0, color=C_ACCENT, anchor="end")

    def export(self, stem: str) -> None:
        # Build SVG
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_MM:.1f}mm" height="{H_MM:.1f}mm" '
            f'viewBox="0 0 {W_PT:.2f} {H_PT:.2f}">',
            f'  <rect x="0" y="0" width="{W_PT:.2f}" height="{H_PT:.2f}" fill="#FFFFFF"/>',
        ]
        for gid in self.group_order:
            lines.append(f'  <g id="{escape(gid)}">')
            for item in self.svg_groups[gid]:
                lines.append(f"    {item}")
            lines.append("  </g>")
        lines.append("</svg>")
        svg_path = self.out_dir / f"{stem}.svg"
        svg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        pdf_path = self.out_dir / f"{stem}.pdf"
        png_path = self.out_dir / f"{stem}.png"
        self.fig.savefig(pdf_path, dpi=300)
        self.fig.savefig(png_path, dpi=300)
        plt.close(self.fig)


def build_fig1(out_dir: Path) -> None:
    b = SchematicBuilder(out_dir)

    # Top title bar / subtle legend strip
    b.text("c:header", 8.0, 11.2, "PA-LoRA-IPTalker Architecture", size=6.9, weight="bold", color=C_INK, anchor="start")
    # Compact legend on top-right
    b.rect("c:legend", 185.0, 3.8, 8.0, 6.2, fill=C_ACCENT_FILL, stroke=C_ACCENT, lw=0.85, rx=1.2)
    b.text("c:legend", 195.5, 8.8, "Pose-gated (r=8, 133L)", size=5.05, color=C_INK, anchor="start")
    b.rect("c:legend", 287.0, 3.8, 8.0, 6.2, fill=C_APP_FILL, stroke=C_APP, lw=0.85, rx=1.2)
    b.text("c:legend", 297.5, 8.8, "Soft-App (r=4, 27L+M4)", size=5.05, color=C_INK, anchor="start")
    b.rect("c:legend", 398.0, 3.8, 8.0, 6.2, fill=C_EXT_FILL, stroke=C_EXIST_BORDER, lw=0.7, rx=1.2)
    b.text("c:legend", 408.5, 8.8, "Frozen (audio + 48 BN)", size=5.05, color=C_INK, anchor="start")

    # =========================================================================
    # ZONE 1: Inputs & Dual Smoothstep Gate (x: 6 .. 110)
    # =========================================================================
    b.rect("c:inputs", 6.0, 15.0, 104.0, 198.0, fill=C_CONT_BG, stroke=C_EXT_BORDER, lw=0.7, rx=3.0)
    b.text("c:inputs", 58.0, 24.5, "Inputs & Dual Gate", size=6.6, weight="bold", color=C_INK, anchor="middle")

    # Source video & landmarks
    b.rect("n:src", 11.0, 31.0, 94.0, 28.0, fill=C_EXT_FILL, stroke=C_EXT_BORDER, lw=0.65, dash="3,2")
    b.box_lines("n:src", 58.0, 45.0, [
        ("Source Frame + Mesh", 5.9, "normal", C_INK),
        ("0.35x Reflect Pad -> 320x416", 5.2, "normal", C_SUB),
        ("468-pt MediaPipe + Cheek L_t", 5.1, "normal", C_SUB),
    ], line_gap=7.0)

    # Rigid 7-pt PnP + Dual Gate (accent)
    b.rect("n:gate", 11.0, 67.0, 94.0, 62.0, fill=C_ACCENT_FILL, stroke=C_ACCENT, lw=0.95)
    b.text("n:gate", 58.0, 75.5, "7-pt Rigid PnP + Smooth", size=5.85, weight="normal", color=C_ACCENT, anchor="middle")
    b.text("n:gate", 58.0, 83.2, "g_p(|yaw|), g_a=max(g_p,g_dark)", size=5.05, color=C_INK, anchor="middle")
    b.curve_smoothstep_inset("n:gate", 18.0, 88.5, 80.0, 35.5)

    # 5 Dynamic Ref frames
    b.rect("n:ref", 11.0, 137.0, 94.0, 32.0, fill=C_EXT_FILL, stroke=C_EXT_BORDER, lw=0.65, dash="3,2")
    b.box_lines("n:ref", 58.0, 153.0, [
        ("5 Dynamic Ref Frames", 5.85, "normal", C_INK),
        ("Signed-Yaw + Lab Bank", 5.15, "normal", C_SUB),
        ("Excl. [t-2,t+2], mirror fb", 5.1, "normal", C_SUB),
    ], line_gap=7.0)

    # Audio input
    b.rect("n:aud", 11.0, 177.0, 94.0, 28.0, fill=C_EXT_FILL, stroke=C_EXT_BORDER, lw=0.65, dash="3,2")
    b.box_lines("n:aud", 58.0, 191.0, [
        ("Driving Audio Feature", 5.9, "normal", C_INK),
        ("DeepSpeech a in R^(29x5)", 5.2, "normal", C_SUB),
        ("Frozen extractor (16 kHz)", 5.2, "normal", C_SUB),
    ], line_gap=7.0)

    b.polyline("e:src_gate", [(58.0, 59.0), (58.0, 67.0)], color=C_LINE, lw=0.9, arrow=True)
    b.step_badge("c:inputs", 15.0, 67.0, "1", accent=True)

    # =========================================================================
    # ZONE 2: Geometry-Coupled Frontend (x: 119 .. 219)
    # =========================================================================
    b.rect("c:frontend", 119.0, 15.0, 100.0, 154.0, fill=C_ACCENT_FILL, stroke=C_ACCENT, lw=0.95, rx=3.0)
    b.text("c:frontend", 169.0, 24.5, "Geometry-Coupled Frontend", size=6.35, weight="bold", color=C_ACCENT, anchor="middle")

    # Lip-Safe CPAM box
    b.rect("n:cpam", 125.0, 31.0, 88.0, 60.0, fill="#FFFFFF", stroke=C_ACCENT, lw=0.85)
    b.box_lines("n:cpam", 169.0, 61.0, [
        ("Lip-Safe CPAM", 6.05, "normal", C_ACCENT),
        ("Roll-aligned SDF + lip union", 5.1, "normal", C_INK),
        ("0.0% lip clip, saves jawline", 5.05, "normal", C_SUB),
        ("+ Explicit binary M_t -> M4", 5.05, "normal", C_APP),
        ("Out: I_msk + M_t (4x416x320)", 5.05, "normal", C_INK),
    ], line_gap=8.2)
    b.step_badge("c:frontend", 129.0, 31.0, "2", accent=True)

    # PARA v2 box
    b.rect("n:para", 125.0, 100.0, 88.0, 61.0, fill="#FFFFFF", stroke=C_ACCENT, lw=0.85)
    b.box_lines("n:para", 169.0, 130.5, [
        ("Target-Coupled PARA", 6.0, "normal", C_ACCENT),
        ("w = min(g_p(tgt), g_p(ref))", 5.15, "normal", C_INK),
        ("256-px REFLECT_101 border", 5.1, "normal", C_SUB),
        ("Zero frontal ref leakage", 5.1, "normal", C_SUB),
        ("Out: I_rm (5x3x256x256)", 5.15, "normal", C_INK),
    ], line_gap=8.2)
    b.step_badge("c:frontend", 129.0, 100.0, "3", accent=True)

    # Connections Zone 1 -> Zone 2
    b.polyline("e:src_cpam", [(105.0, 45.0), (125.0, 45.0)], color=C_INK, lw=1.05, arrow=True)
    b.polyline("e:ref_para", [(105.0, 146.0), (125.0, 146.0)], color=C_INK, lw=1.05, arrow=True)

    # Gate bus line (accent dashed control bus) between Zone 1 and Zone 2/3
    b.polyline("e:gate_bus", [(105.0, 86.0), (114.5, 86.0)], color=C_ACCENT, lw=0.85, dash="3,2", arrow=False)
    b.dot("e:gate_bus", 114.5, 86.0, r=1.5, color=C_ACCENT)
    b.polyline("e:gate_cpam", [(114.5, 86.0), (114.5, 76.0), (125.0, 76.0)], color=C_ACCENT, lw=0.85, dash="3,2", arrow=True)
    b.polyline("e:gate_para", [(114.5, 86.0), (114.5, 118.0), (125.0, 118.0)], color=C_ACCENT, lw=0.85, dash="3,2", arrow=True)
    b.dot("e:gate_bus2", 114.5, 118.0, r=1.5, color=C_ACCENT)
    b.polyline("e:gate_to_lora", [(114.5, 118.0), (114.5, 184.5), (235.0, 184.5)], color=C_ACCENT, lw=0.85, dash="3,2", arrow=True)
    b.text("e:gate_to_lora", 171.0, 192.5, "(g_p, g_a) -> 160 LoRA + M4", size=5.1, color=C_ACCENT, anchor="middle")

    # =========================================================================
    # ZONE 3: Frozen IPTalker Backbone + Dual-Branch LoRA (x: 228 .. 512.7)
    # =========================================================================
    b.rect("c:backbone", 228.0, 15.0, 284.7, 198.0, fill=C_CONT_BG, stroke=C_EXIST_BORDER, lw=0.85, rx=3.0)
    b.text("c:backbone", 370.0, 24.5, "IPTalker Backbone (Frozen, 48 SyncBN) + Dual-Branch LoRA (160L, 5.10%)", size=6.55, weight="bold", color=C_INK, anchor="middle")

    # Row 1: Encoders (y=32 .. 66) — source_in & ref_in are Soft-App (blue), ref_mouth is Pose (red), audio is FROZEN (grey)
    enc_specs = [
        ("n:enc_src", 236.0, "source_in + M4", "(3,r=4) App+Mask", C_APP_FILL, C_APP),
        ("n:enc_ref", 305.0, "ref_in_conv", "(3,r=4) Soft-App", C_APP_FILL, C_APP),
        ("n:enc_rm",  374.0, "ref_mouth_in", "(3,r=8) Pose", C_EXIST_FILL, C_ACCENT),
        ("n:enc_aud", 443.0, "audio_encoder", "FROZEN (0 LoRA)", C_EXT_FILL, C_EXIST_BORDER),
    ]
    for gid, bx, title, sub, bg, brd in enc_specs:
        b.rect(gid, bx, 32.0, 62.0, 32.0, fill=bg, stroke=brd, lw=0.85)
        b.box_lines(gid, bx + 31.0, 48.0, [
            (title, 5.45, "normal", C_INK),
            (sub, 5.05, "normal", C_SUB),
        ], line_gap=8.5)
    b.step_badge("c:backbone", 236.0, 32.0, "4", accent=False)

    # Row 2: Feature Fusion & Audio-Visual Transformer (y=82 .. 114)
    b.rect("n:fusion", 236.0, 82.0, 72.0, 32.0, fill=C_EXIST_FILL, stroke=C_ACCENT, lw=0.85)
    b.box_lines("n:fusion", 272.0, 98.0, [
        ("fusion_conv (7)", 5.6, "normal", C_INK),
        ("Pose r=8: Cat(F_s,F_r)", 5.05, "normal", C_SUB),
    ], line_gap=8.5)

    b.rect("n:app0", 320.0, 82.0, 64.0, 32.0, fill=C_EXIST_FILL, stroke=C_ACCENT, lw=0.85)
    b.box_lines("n:app0", 352.0, 98.0, [
        ("appearance[0] (8)", 5.5, "normal", C_INK),
        ("Pose r=8: F_ref", 5.05, "normal", C_SUB),
    ], line_gap=8.5)

    b.rect("n:trans", 392.0, 82.0, 113.0, 32.0, fill=C_EXIST_FILL, stroke=C_ACCENT, lw=0.85)
    b.box_lines("n:trans", 448.5, 98.0, [
        ("transformer (8) + token_fusion (7)", 5.45, "normal", C_INK),
        ("Pose r=8 cross-modal (out_proj skip)", 5.05, "normal", C_SUB),
    ], line_gap=8.5)

    # Row 3: Warping & SPADE Decoding (y=134 .. 166)
    b.rect("n:adain", 236.0, 134.0, 68.0, 32.0, fill=C_EXIST_FILL, stroke=C_ACCENT, lw=0.85)
    b.box_lines("n:adain", 270.0, 150.0, [
        ("adain_net (42)", 5.6, "normal", C_INK),
        ("Pose r=8: flow", 5.0, "normal", C_SUB),
    ], line_gap=8.5)

    b.rect("n:warp", 320.0, 134.0, 52.0, 32.0, fill="#FFFFFF", stroke=C_EXIST_BORDER, lw=0.7)
    b.box_lines("n:warp", 346.0, 150.0, [
        ("Bilinear Warp", 5.5, "normal", C_INK),
        ("Deform F_ref", 5.05, "normal", C_SUB),
    ], line_gap=8.5)

    b.rect("n:app1", 378.0, 134.0, 60.0, 32.0, fill=C_EXIST_FILL, stroke=C_ACCENT, lw=0.85)
    b.box_lines("n:app1", 408.0, 150.0, [
        ("appearance[1] (8)", 5.4, "normal", C_INK),
        ("Pose r=8 refine", 5.05, "normal", C_SUB),
    ], line_gap=8.5)

    b.rect("n:spade", 446.0, 134.0, 59.0, 32.0, fill=C_APP_FILL, stroke=C_APP, lw=0.85)
    b.box_lines("n:spade", 475.5, 150.0, [
        ("spade_decoder", 5.45, "normal", C_INK),
        ("50 Pose + 21 App", 5.05, "normal", C_SUB),
    ], line_gap=8.5)
    b.step_badge("c:backbone", 446.0, 134.0, "5", accent=False)

    # Output pill inside bottom-right of Zone 3
    b.rect("n:out", 392.0, 178.0, 113.0, 26.0, fill="#FFFFFF", stroke=C_INK, lw=0.85)
    b.box_lines("n:out", 448.5, 191.0, [
        ("Local Jaw/Mouth Paste-Back", 5.55, "normal", C_INK),
        ("g=0 bypass: 26.2 fps (98.8% Orig)", 5.05, "normal", C_SUB),
    ], line_gap=7.6)

    # Incoming edges from Frontend/Inputs -> Encoders
    b.polyline("e:cpam_src", [(213.0, 48.0), (236.0, 48.0)], color=C_INK, lw=1.05, arrow=True)
    b.polyline("e:para_rm", [(213.0, 125.0), (222.5, 125.0), (222.5, 74.5), (405.0, 74.5), (405.0, 64.0)], color=C_INK, lw=0.95, arrow=True)
    # I_ref -> ref_in_conv via open corridor y=172 and vertical gutter x=314.0
    b.polyline("e:ref_enc", [(105.0, 162.0), (110.5, 162.0), (110.5, 171.5), (314.0, 171.5), (314.0, 69.5), (336.0, 69.5), (336.0, 64.0)], color=C_SUB, lw=0.85, arrow=True)
    # Audio -> audio_encoder along clean bottom/right margin
    b.polyline("e:aud_enc", [(105.0, 198.0), (224.0, 198.0), (224.0, 208.5), (509.0, 208.5), (509.0, 48.0), (505.0, 48.0)], color=C_SUB, lw=0.85, arrow=True)

    # Internal Backbone Arrows (Row 1 -> Row 2 -> Row 3 -> Output)
    b.polyline("e:fsrc_fus", [(267.0, 64.0), (267.0, 82.0)], color=C_LINE, lw=0.9, arrow=True)
    b.polyline("e:fref_fus", [(324.0, 64.0), (324.0, 78.0), (288.0, 78.0), (288.0, 82.0)], color=C_LINE, lw=0.9, arrow=True)
    b.polyline("e:fref_app0", [(352.0, 64.0), (352.0, 82.0)], color=C_LINE, lw=0.9, arrow=True)
    b.polyline("e:rm_trans", [(418.0, 64.0), (418.0, 82.0)], color=C_LINE, lw=0.9, arrow=True)
    b.polyline("e:aud_trans", [(474.0, 64.0), (474.0, 82.0)], color=C_LINE, lw=0.9, arrow=True)

    # Row 2 -> Row 3 (Corridor y=114 .. 134)
    b.polyline("e:fus_adain", [(262.0, 114.0), (262.0, 134.0)], color=C_LINE, lw=0.9, arrow=True)
    b.polyline("e:trans_adain", [(448.0, 114.0), (448.0, 124.0), (285.0, 124.0), (285.0, 134.0)], color=C_LINE, lw=0.9, arrow=True)
    b.polyline("e:app0_warp", [(346.0, 114.0), (346.0, 134.0)], color=C_LINE, lw=0.9, arrow=True)

    # Row 3 horizontal
    b.polyline("e:adain_warp", [(304.0, 150.0), (320.0, 150.0)], color=C_LINE, lw=0.9, arrow=True)
    b.polyline("e:warp_app1", [(372.0, 150.0), (378.0, 150.0)], color=C_LINE, lw=0.9, arrow=True)
    b.polyline("e:app1_spade", [(438.0, 150.0), (446.0, 150.0)], color=C_LINE, lw=0.9, arrow=True)

    # Output
    b.polyline("e:spade_out", [(475.5, 166.0), (475.5, 178.0)], color=C_INK, lw=1.05, arrow=True)

    # =========================================================================
    # BOTTOM BAND: Inside Every Wrapped Layer (PoseGatedLoRA Unit) (y: 220 .. 272)
    # =========================================================================
    b.rect("c:lora_band", 6.0, 220.0, 506.7, 52.0, fill=C_ACCENT_FILL, stroke=C_ACCENT, lw=0.9, rx=3.0)
    b.text(
        "c:lora_band",
        12.0,
        229.5,
        "Inside Every Dual-Gated LoRA Layer (133 Pose r=8 + 27 Soft-App r=4 + 3.1K Mask4; audio_encoder & 48 SyncBN Frozen)",
        size=6.0,
        weight="bold",
        color=C_ACCENT,
        anchor="start",
    )

    b.rect("n:lora_x", 14.0, 240.0, 44.0, 22.0, fill="#FFFFFF", stroke=C_INK, lw=0.7)
    b.text("n:lora_x", 36.0, 253.0, "Input x", size=5.7, color=C_INK, anchor="middle")

    # Upper frozen branch
    b.rect("n:lora_f0", 82.0, 235.0, 128.0, 14.5, fill=C_EXIST_FILL, stroke=C_EXIST_BORDER, lw=0.7)
    b.text("n:lora_f0", 146.0, 244.2, "Frozen Base f_0(x)  [W_0, frozen SN/BN]", size=5.35, color=C_INK, anchor="middle")

    # Lower LoRA branch
    b.rect("n:lora_a", 82.0, 253.5, 58.0, 14.5, fill="#FFFFFF", stroke=C_ACCENT, lw=0.8)
    b.text("n:lora_a", 111.0, 262.7, "A (r=8/4, Kaiming)", size=5.0, color=C_INK, anchor="middle")

    b.rect("n:lora_b", 150.0, 253.5, 60.0, 14.5, fill="#FFFFFF", stroke=C_ACCENT, lw=0.8)
    b.text("n:lora_b", 180.0, 262.7, "B (zero init, a/r=2)", size=5.1, color=C_INK, anchor="middle")

    # Multiply by gate g_b
    b.rect("n:lora_mul", 224.0, 253.5, 56.0, 14.5, fill=C_ACCENT_BAND, stroke=C_ACCENT, lw=0.85)
    b.text("n:lora_mul", 252.0, 262.7, "x g_p or g_a", size=5.2, weight="bold", color=C_ACCENT, anchor="middle")

    # Sum node
    b.rect("n:lora_sum", 294.0, 242.5, 34.0, 18.0, fill="#FFFFFF", stroke=C_INK, lw=0.8)
    b.text("n:lora_sum", 311.0, 253.5, "Sum (+)", size=5.4, color=C_INK, anchor="middle")

    # Formula & Frontal Property Box
    b.rect("n:lora_eq", 342.0, 235.0, 163.0, 33.0, fill="#FFFFFF", stroke=C_ACCENT, lw=0.75)
    b.box_lines("n:lora_eq", 423.5, 251.5, [
        ("y = f_0(x) + g_b * (alpha/r) * B(A(x))", 5.4, "normal", C_INK),
        ("|yaw|<=12, L>=75 => g_p=g_a=0 => Identity", 5.05, "normal", C_ACCENT),
        ("Trainable: 1.56M / 30.66M (5.095% of net_g)", 5.05, "normal", C_SUB),
    ], line_gap=8.2)

    # Wiring inside bottom band
    b.polyline("e:lx_f0", [(58.0, 251.0), (69.0, 251.0), (69.0, 242.2), (82.0, 242.2)], color=C_INK, lw=0.85, arrow=True)
    b.polyline("e:lx_a", [(58.0, 251.0), (69.0, 251.0), (69.0, 260.7), (82.0, 260.7)], color=C_ACCENT, lw=0.85, arrow=True)
    b.dot("e:lx_a", 69.0, 251.0, r=1.4, color=C_INK)
    b.polyline("e:la_b", [(140.0, 260.7), (150.0, 260.7)], color=C_ACCENT, lw=0.85, arrow=True)
    b.polyline("e:lb_m", [(210.0, 260.7), (224.0, 260.7)], color=C_ACCENT, lw=0.85, arrow=True)
    b.polyline("e:lf0_s", [(210.0, 242.2), (286.0, 242.2), (286.0, 248.0), (294.0, 248.0)], color=C_INK, lw=0.85, arrow=True)
    b.polyline("e:lm_s", [(280.0, 260.7), (286.0, 260.7), (286.0, 255.0), (294.0, 255.0)], color=C_ACCENT, lw=0.85, arrow=True)
    b.polyline("e:ls_eq", [(328.0, 251.5), (342.0, 251.5)], color=C_INK, lw=0.85, arrow=True)

    b.export("fig1_framework_overview")


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parents[2] / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    build_fig1(out_dir)
    print("Generated Fig 1 files in", out_dir)
