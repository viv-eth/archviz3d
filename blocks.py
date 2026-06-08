#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

BLOCK_TYPE_COLORS: dict[str, str] = {
    "conv": "#6fa9de",
    "maxpool": "#e6b4b4",
    "token_pos": "#e6d89a",
    "mhsa": "#b8a6d7",
    "mlp": "#9fb4d0",
    "norm_pool": "#a9cdb9",
    "linear": "#9dc1d3",
    "embedding": "#e6d89a",
    "norm": "#a9cdb9",
    "lm_head": "#e6b6cd",
    "argmax": "#c8bbe2",
    "kv_cache_k": "#b9cee6",
    "kv_cache_v": "#b7dedd",
}

BLOCK_TYPE_LABELS: dict[str, str] = {
    "conv": "Conv",
    "maxpool": "MaxPool",
    "token_pos": "Token/Pos",
    "mhsa": "MHSA",
    "mlp": "MLP",
    "norm_pool": "Norm/Pool",
    "linear": "Linear",
    "embedding": "Embedding",
    "norm": "Norm",
    "lm_head": "LM Head",
    "argmax": "Argmax",
    "kv_cache_k": "KV Cache (K)",
    "kv_cache_v": "KV Cache (V)",
}


def _parse_size(size: tuple[int, int] | str) -> tuple[int, int]:
    if isinstance(size, tuple) and len(size) == 2:
        h, w = int(size[0]), int(size[1])
        if h <= 0 or w <= 0:
            raise ValueError("size values must be > 0")
        return h, w
    if isinstance(size, str):
        s = size.lower().replace(" ", "").replace("*", "x")
        parts = s.split("x")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            h, w = int(parts[0]), int(parts[1])
            if h <= 0 or w <= 0:
                raise ValueError("size values must be > 0")
            return h, w
    raise ValueError("size must be a tuple (H, W) or string like '32x32'")


def _as_pair(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("tuple params must have length 2")
        return int(value[0]), int(value[1])
    return int(value), int(value)


def _hex_to_rgb(color: str) -> tuple[float, float, float]:
    c = color.lstrip("#")
    return (int(c[0:2], 16) / 255.0, int(c[2:4], 16) / 255.0, int(c[4:6], 16) / 255.0)


def _rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    r = max(0.0, min(1.0, rgb[0]))
    g = max(0.0, min(1.0, rgb[1]))
    b = max(0.0, min(1.0, rgb[2]))
    return "#{:02x}{:02x}{:02x}".format(int(round(r * 255.0)), int(round(g * 255.0)), int(round(b * 255.0)))


def _shade(color: str, factor: float) -> str:
    r, g, b = _hex_to_rgb(color)
    return _rgb_to_hex((r * factor, g * factor, b * factor))


def _face_palette(base_color: str, shade_strength: float = 0.12) -> list[str]:
    ss = max(0.0, min(0.9, float(shade_strength)))
    # Face order: bottom, top, front, back, right, left
    return [
        _shade(base_color, 1.0 - 0.95 * ss),
        _shade(base_color, 1.0 + 0.65 * ss),
        _shade(base_color, 1.0),
        _shade(base_color, 1.0 - 0.55 * ss),
        _shade(base_color, 1.0 - 0.75 * ss),
        _shade(base_color, 1.0 - 0.35 * ss),
    ]


def _box_faces(
    origin: tuple[float, float, float],
    x_len: float,
    y_len: float,
    z_len: float,
) -> list[list[tuple[float, float, float]]]:
    ox, oy, oz = origin
    v = [
        (ox + 0, oy + 0, oz + 0),
        (ox + x_len, oy + 0, oz + 0),
        (ox + x_len, oy + y_len, oz + 0),
        (ox + 0, oy + y_len, oz + 0),
        (ox + 0, oy + 0, oz + z_len),
        (ox + x_len, oy + 0, oz + z_len),
        (ox + x_len, oy + y_len, oz + z_len),
        (ox + 0, oy + y_len, oz + z_len),
    ]
    return [
        [v[0], v[1], v[2], v[3]],  # bottom
        [v[4], v[5], v[6], v[7]],  # top
        [v[0], v[1], v[5], v[4]],  # front  (y = oy)
        [v[2], v[3], v[7], v[6]],  # back   (y = oy + y_len)
        [v[1], v[2], v[6], v[5]],  # right  (x = ox + x_len)
        [v[0], v[3], v[7], v[4]],  # left   (x = ox)
    ]


def _frustum_faces(
    x0: float,
    x_len: float,
    y_back: float,
    z_back: float,
    y_front: float,
    z_front: float,
    center_y: float,
    center_z: float,
) -> list[list[tuple[float, float, float]]]:
    """
    Truncated prism along x where the left face (x=x0) has (y_back, z_back)
    and the right face (x=x0+x_len) has (y_front, z_front).
    """
    x1 = x0 + x_len

    y0b = center_y - 0.5 * y_back
    y1b = center_y + 0.5 * y_back
    z0b = center_z - 0.5 * z_back
    z1b = center_z + 0.5 * z_back

    y0f = center_y - 0.5 * y_front
    y1f = center_y + 0.5 * y_front
    z0f = center_z - 0.5 * z_front
    z1f = center_z + 0.5 * z_front

    v0 = (x0, y0b, z0b)
    v1 = (x1, y0f, z0f)
    v2 = (x1, y1f, z0f)
    v3 = (x0, y1b, z0b)
    v4 = (x0, y0b, z1b)
    v5 = (x1, y0f, z1f)
    v6 = (x1, y1f, z1f)
    v7 = (x0, y1b, z1b)

    return [
        [v0, v1, v2, v3],  # bottom
        [v4, v5, v6, v7],  # top
        [v0, v1, v5, v4],  # front (low y)
        [v3, v2, v6, v7],  # back  (high y)
        [v1, v2, v6, v5],  # right (x1, output side)
        [v0, v3, v7, v4],  # left  (x0, input side)
    ]


def _proj_3d_to_2d(ax, x3d: float, y3d: float, z3d: float):
    """
    Project a 3-D world point to 2-D axes (display) coordinates.
    Works with matplotlib's internal projection pipeline.
    """
    from mpl_toolkits.mplot3d import proj3d
    x2d, y2d, _ = proj3d.proj_transform(x3d, y3d, z3d, ax.get_proj())
    return ax.transData.transform((x2d, y2d))


@dataclass
class InputBlock:
    size: tuple[int, int] | str
    channels: int
    name: str

    def _channel_colors(self) -> list[str]:
        if self.channels == 1:
            return ["#b7c0cb"]
        if self.channels == 3:
            return ["#d78080", "#79c183", "#7498dd"]
        raise ValueError("Only channels=1 or channels=3 are supported for input blocks")

    def _dims(self, ref_hw: float | None = None) -> tuple[float, float, float]:
        h, w = _parse_size(self.size)
        ref = float(max(h, w) if ref_hw is None else ref_hw)
        y_len = float(w) / ref
        z_len = float(h) / ref
        x_len = 0.10 * max(y_len, z_len)
        return x_len, y_len, z_len

    def plot(
        self,
        out_path: str = "benchmarks/plots/input_only.png",
        shade_strength: float = 0.12,
        channel_gap: float = 0.02,
        elev: float = 8.0,
        azim: float = -65.0,
        rot: float = 10.0,
    ) -> Path:
        h, w = _parse_size(self.size)
        colors = self._channel_colors()
        x_len, y_len, z_len = self._dims()

        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor("#f3f3f3")
        ax.set_proj_type("ortho")
        ax.view_init(elev=elev, azim=azim, roll=0)

        theta = math.radians(float(rot))
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        def _rotate_xy(point: tuple[float, float, float]) -> tuple[float, float, float]:
            px, py, pz = point
            return (cos_t * px - sin_t * py, sin_t * px + cos_t * py, pz)

        gap = float(channel_gap) * max(y_len, z_len)
        x_cursor = 0.0
        all_points: list[tuple[float, float, float]] = []
        for base in colors:
            raw_faces = _box_faces((x_cursor, 0.0, 0.0), x_len=x_len, y_len=y_len, z_len=z_len)
            faces = [[_rotate_xy(p) for p in face] for face in raw_faces]
            for face in faces:
                all_points.extend(face)
            poly = Poly3DCollection(
                faces,
                facecolors=_face_palette(base, shade_strength=shade_strength),
                edgecolors="#4b5563",
                linewidths=1.1,
                alpha=0.95,
            )
            ax.add_collection3d(poly)
            x_cursor += x_len + gap

        x_vals = [p[0] for p in all_points]
        y_vals = [p[1] for p in all_points]
        x_min, x_max = min(x_vals), max(x_vals)
        y_min, y_max = min(y_vals), max(y_vals)
        x_span = max(1e-6, x_max - x_min)
        y_span = max(1e-6, y_max - y_min)
        ref = max(y_len, z_len, 1e-6)
        pad = 0.03 * ref
        z_min = -0.30 * z_len

        ax.set_xlim(x_min - pad, x_max + pad)
        ax.set_ylim(y_min - pad, y_max + pad)
        ax.set_zlim(z_min, z_len)
        ax.set_box_aspect((0.55 * (x_span / ref), y_span / ref, (z_len - z_min) / ref))
        ax.set_axis_off()

        x_ctr = 0.5 * (x_min + x_max)
        y_ctr = 0.5 * (y_min + y_max)
        ax.text(x_ctr, y_ctr, -0.12 * z_len, self.name, ha="center", va="center", fontsize=11, color="#1f2937")
        ax.text(
            x_ctr,
            y_ctr,
            -0.22 * z_len,
            f"{h} x {w} x {self.channels}",
            ha="center",
            va="center",
            fontsize=11,
            color="#1f2937",
        )

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out, dpi=220)
        plt.close(fig)
        return out.resolve()


@dataclass
class ConvBlock:
    size: tuple[int, int] | str
    channels: int
    name: str
    filter_size: tuple[int, int] = (3, 3)
    stride: int | tuple[int, int] = 1
    padding: int | tuple[int, int] = 1
    color: str = "#6fa9de"

    def params_text(self) -> str:
        kx, ky = self.filter_size
        sx, _ = _as_pair(self.stride)
        px, _ = _as_pair(self.padding)
        return f"k{kx}x{ky} s{sx} p{px}"

    def _dims(self, ref_hw: float, channel_scale: float = 0.006, min_depth: float = 0.12) -> tuple[float, float, float]:
        h, w = _parse_size(self.size)
        y_len = float(w) / ref_hw
        z_len = float(h) / ref_hw
        x_len = max(float(min_depth), float(channel_scale) * float(self.channels))
        return x_len, y_len, z_len


@dataclass
class MaxPoolBlock:
    size: tuple[int, int] | str
    channels: int
    name: str
    window_size: tuple[int, int] = (3, 3)
    stride: int | tuple[int, int] = 2
    padding: int | tuple[int, int] = 1
    color: str = "#e6b4b4"

    def params_text(self) -> str:
        kx, ky = self.window_size
        sx, _ = _as_pair(self.stride)
        px, _ = _as_pair(self.padding)
        return f"max k{kx}x{ky} s{sx} p{px}"

    def _dims(self, ref_hw: float, channel_scale: float = 0.006, min_depth: float = 0.12) -> tuple[float, float, float]:
        h, w = _parse_size(self.size)
        y_len = float(w) / ref_hw
        z_len = float(h) / ref_hw
        x_len = max(float(min_depth), float(channel_scale) * float(self.channels))
        return x_len, y_len, z_len


@dataclass
class ComputeBlock:
    size: tuple[int, int] | str
    channels: int
    kind: str
    size_label: str | None = None
    color: str | None = None

    def legend_label(self) -> str:
        return BLOCK_TYPE_LABELS.get(self.kind.lower(), self.kind)

    def resolved_color(self) -> str:
        if self.color is not None:
            return self.color
        return BLOCK_TYPE_COLORS.get(self.kind.lower(), "#9ca3af")

    def _dims(self, ref_hw: float, channel_scale: float = 0.006, min_depth: float = 0.12) -> tuple[float, float, float]:
        h, w = _parse_size(self.size)
        y_len = float(w) / ref_hw
        z_len = float(h) / ref_hw
        x_len = max(float(min_depth), float(channel_scale) * float(self.channels))
        return x_len, y_len, z_len


@dataclass
class ArrowConnector:
    color: str = "#147a88"
    width: float = 2.0
    pad: float = 0.01
    arrow_length_ratio: float = 0.18
    elev: float = 8.0
    azim: float = -65.0
    rot: float = 10.0
    shade_strength: float = 0.12
    spacing: float = 0.45
    channel_scale: float = 0.006
    min_conv_depth: float = 0.12
    channel_gap: float = 0.02
    forward_bias: float = 0.12
    show_kernel_overlay: bool = True
    label_fontsize: float = 6.2
    label_rotation: float = 68.0
    name_fontsize: float = 6.8
    legend_fontsize: float = 8.5
    overview_zoom: float = 1.20
    overview_aspect_cap: float = 5.2
    overview_channel_scale: float = 0.0021
    overview_min_depth: float = 0.11
    overview_spacing_scale: float = 1.22
    overview_spatial_gamma: float = 0.62
    overview_min_face: float = 0.40
    overview_width_scale: float = 1.45
    overview_height_scale: float = 1.95
    overview_y_aspect_scale: float = 1.35
    overview_y_pad_scale: float = 0.08
    overview_x_pad_left_scale: float = 0.15
    overview_x_pad_right_scale: float = 0.18
    input_name_dx_fig: float = -0.012
    size_label_dy_fig: float = -0.012

    def _project_bbox_fig(
        self,
        fig,
        ax,
        points3d: list[tuple[float, float, float]],
    ) -> tuple[float, float, float, float] | None:
        if not points3d:
            return None
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        xs: list[float] = []
        ys: list[float] = []
        for px, py, pz in points3d:
            x_disp, y_disp = _proj_3d_to_2d(ax, px, py, pz)
            x_fig, y_fig = inv.transform((x_disp, y_disp))
            xs.append(float(x_fig))
            ys.append(float(y_fig))
        return min(xs), max(xs), min(ys), max(ys)

    def _set_box_aspect_with_zoom(
        self,
        ax,
        aspect: tuple[float, float, float],
        zoom: float,
    ) -> None:
        try:
            ax.set_box_aspect(aspect, zoom=zoom)
        except TypeError:
            ax.set_box_aspect(aspect)
            if hasattr(ax, "dist"):
                ax.dist = max(4.2, 10.0 / max(1e-6, zoom))

    def _autofit_zoom_to_bbox(
        self,
        fig,
        ax,
        aspect: tuple[float, float, float],
        content_points: list[tuple[float, float, float]],
        *,
        initial_zoom: float,
        target_bbox: tuple[float, float, float, float],
        max_iters: int = 4,
    ) -> float:
        left_t, right_t, bottom_t, top_t = target_bbox
        target_w = max(1e-6, right_t - left_t)
        target_h = max(1e-6, top_t - bottom_t)
        zoom = float(initial_zoom)

        for _ in range(max_iters):
            self._set_box_aspect_with_zoom(ax, aspect, zoom)
            bbox = self._project_bbox_fig(fig, ax, content_points)
            if bbox is None:
                break
            left, right, bottom, top = bbox
            curr_w = max(1e-6, right - left)
            curr_h = max(1e-6, top - bottom)
            scale = min(target_w / curr_w, target_h / curr_h) * 0.965
            if 0.95 <= scale <= 1.05:
                break
            # Very high zoom values can cause 3D near/far clipping artifacts
            # where cubes disappear while 2D overlay labels/arrows remain.
            zoom = max(0.35, min(2.25, zoom * scale))

        self._set_box_aspect_with_zoom(ax, aspect, zoom)
        return zoom

    def _draw_arrow_2d(
        self,
        fig,
        ax,
        start_3d: tuple[float, float, float],
        end_3d: tuple[float, float, float],
    ) -> None:
        """
        Draw the arrow as a 2-D figure-space annotation so it is always
        rendered on top of all 3-D polygons (no z-order fighting).
        """
        # We need the axes to be fully laid out before projecting, so we
        # force a draw first.
        fig.canvas.draw()

        xs, ys = _proj_3d_to_2d(ax, *start_3d)
        xe, ye = _proj_3d_to_2d(ax, *end_3d)

        # Convert display coords → figure fraction
        inv = fig.transFigure.inverted()
        xs_f, ys_f = inv.transform((xs, ys))
        xe_f, ye_f = inv.transform((xe, ye))

        # Keep directional flow left -> right in screen space for sequence plots.
        if xe_f < xs_f:
            xs_f, ys_f, xe_f, ye_f = xe_f, ye_f, xs_f, ys_f

        dx = xe_f - xs_f
        dy = ye_f - ys_f
        length = math.sqrt(dx * dx + dy * dy)
        if length < 1e-9:
            return

        # Shrink both ends by a small amount so arrow doesn't overlap faces.
        pad_f = min(0.010, 0.16 * length)
        ux, uy = dx / length, dy / length
        xs_f += ux * pad_f
        ys_f += uy * pad_f
        xe_f -= ux * pad_f
        ye_f -= uy * pad_f

        arrow = mpatches.FancyArrowPatch(
            posA=(xs_f, ys_f),
            posB=(xe_f, ye_f),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=10.5,
            color=self.color,
            linewidth=max(1.35, self.width),
            zorder=999,           # always on top
            clip_on=False,
        )
        fig.add_artist(arrow)

    def _draw_quads_2d(self, fig, ax, quads: list[dict]) -> None:
        """
        Draw projected quads in figure space so they are always visible on top
        of the 3-D blocks (used for kernel/padding/stride overlays).
        """
        if not quads:
            return
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        for q in quads:
            pts_disp = [_proj_3d_to_2d(ax, *p) for p in q["pts3d"]]
            pts_fig = [tuple(inv.transform(p)) for p in pts_disp]
            poly = mpatches.Polygon(
                pts_fig,
                closed=True,
                transform=fig.transFigure,
                facecolor=q["fill"] if q["fill"] is not None else "none",
                edgecolor=q["edge"],
                linewidth=q["lw"],
                linestyle=q["ls"],
                alpha=q["alpha"],
                zorder=998,
                clip_on=False,
            )
            fig.add_artist(poly)

    def _draw_paths_2d(self, fig, ax, paths: list[dict]) -> None:
        """
        Draw projected polyline overlays in figure space. Optionally add an
        arrowhead at the last segment to show flow direction.
        """
        if not paths:
            return
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        for item in paths:
            if item.get("kind") == "plus_marker":
                anchor3d = item.get("anchor3d")
                if anchor3d is None:
                    continue
                ax_disp = _proj_3d_to_2d(ax, *anchor3d)
                anchor_fig = tuple(inv.transform(ax_disp))
                dx, dy = item.get("offset_fig", (0.0, 0.0))
                cx = anchor_fig[0] + float(dx)
                cy = anchor_fig[1] + float(dy)
                rx = float(item.get("rx", 0.0052))
                ry = float(item.get("ry", 0.0086))
                edge = item.get("edge", item.get("color", "#334155"))
                fill = item.get("fill", "#8fcca7")
                lw = float(item.get("lw", 1.0))
                alpha = float(item.get("alpha", 0.95))
                zorder = item.get("zorder", 999)
                ell = mpatches.Ellipse(
                    (cx, cy),
                    width=2.0 * rx,
                    height=2.0 * ry,
                    transform=fig.transFigure,
                    facecolor=fill,
                    edgecolor=edge,
                    linewidth=lw,
                    alpha=alpha,
                    zorder=zorder,
                    clip_on=False,
                )
                fig.add_artist(ell)
                plus_color = item.get("plus_color", edge)
                h_scale = float(item.get("plus_h_scale", 0.38))
                v_scale = float(item.get("plus_v_scale", 0.56))
                h = plt.Line2D(
                    [cx - h_scale * rx, cx + h_scale * rx],
                    [cy, cy],
                    transform=fig.transFigure,
                    color=plus_color,
                    linewidth=max(0.85, 0.95 * lw),
                    alpha=alpha,
                    zorder=zorder + 1,
                    clip_on=False,
                )
                v = plt.Line2D(
                    [cx, cx],
                    [cy - v_scale * ry, cy + v_scale * ry],
                    transform=fig.transFigure,
                    color=plus_color,
                    linewidth=max(0.85, 0.95 * lw),
                    alpha=alpha,
                    zorder=zorder + 1,
                    clip_on=False,
                )
                fig.add_artist(h)
                fig.add_artist(v)
                continue

            pts_fig = item.get("pts_fig")
            if pts_fig is None:
                anchor3d = item.get("anchor3d")
                offsets_fig = item.get("offsets_fig")
                if anchor3d is not None and offsets_fig is not None:
                    ax_disp = _proj_3d_to_2d(ax, *anchor3d)
                    anchor_fig = tuple(inv.transform(ax_disp))
                    pts_fig = [
                        (anchor_fig[0] + float(dx), anchor_fig[1] + float(dy))
                        for dx, dy in offsets_fig
                    ]
                else:
                    pts3d = item.get("pts3d", [])
                    if len(pts3d) < 2:
                        continue
                    pts_disp = [_proj_3d_to_2d(ax, *p) for p in pts3d]
                    pts_fig = [tuple(inv.transform(p)) for p in pts_disp]
            if len(pts_fig) < 2:
                continue
            line = plt.Line2D(
                [p[0] for p in pts_fig],
                [p[1] for p in pts_fig],
                transform=fig.transFigure,
                color=item.get("color", "#334155"),
                linewidth=item.get("lw", 1.1),
                alpha=item.get("alpha", 0.9),
                zorder=item.get("zorder", 997),
                clip_on=False,
            )
            fig.add_artist(line)

            if item.get("arrow_end", False):
                a0 = pts_fig[-2]
                a1 = pts_fig[-1]
                arr = mpatches.FancyArrowPatch(
                    posA=a0,
                    posB=a1,
                    transform=fig.transFigure,
                    arrowstyle="-|>",
                    mutation_scale=item.get("arrow_scale", 8.0),
                    color=item.get("color", "#334155"),
                    linewidth=max(0.8, float(item.get("lw", 1.1)) * 0.95),
                    alpha=item.get("alpha", 0.9),
                    zorder=item.get("zorder", 997) + 1,
                    clip_on=False,
                )
                fig.add_artist(arr)

    def _draw_texts_2d(self, fig, ax, labels: list[dict]) -> None:
        """
        Draw projected 3-D anchor labels in 2-D figure space so text rotation
        is honored consistently (Axes3D text rotation is unreliable).
        """
        if not labels:
            return
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        for item in labels:
            pt = item["pt3d"]
            text = item["text"]
            fontsize = item.get("fontsize", self.label_fontsize)
            rotation = item.get("rotation", self.label_rotation)
            ha = item.get("ha", "center")
            va = item.get("va", "center")
            color = item.get("color", "#1f2937")
            zorder = item.get("zorder", 1000)
            x_disp, y_disp = _proj_3d_to_2d(ax, pt[0], pt[1], pt[2])
            x_fig, y_fig = inv.transform((x_disp, y_disp))
            x_fig += item.get("dx_fig", 0.0)
            y_fig += item.get("dy_fig", 0.0)
            fig.text(
                x_fig,
                y_fig,
                text,
                transform=fig.transFigure,
                ha=ha,
                va=va,
                fontsize=fontsize,
                rotation=rotation,
                color=color,
                zorder=zorder,
            )

    def _draw_cubes_2d(
        self,
        fig,
        ax,
        cubes: list[dict],
    ) -> None:
        """
        Draw cube faces as projected 2-D polygons. This avoids Axes3D painter
        artifacts where some distant cubes may disappear in dense scenes.
        """
        if not cubes:
            return
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        for cube_idx, cube in enumerate(cubes):
            faces = cube["faces"]
            palette = cube["palette"]
            # Default visible faces for our fixed camera: top, right, front.
            visible_face_indices = cube.get("visible_face_indices", (1, 4, 2))
            for local_idx, face_idx in enumerate(visible_face_indices):
                face = faces[face_idx]
                pts_disp = [_proj_3d_to_2d(ax, p[0], p[1], p[2]) for p in face]
                pts_fig = [tuple(inv.transform(p)) for p in pts_disp]
                poly = mpatches.Polygon(
                    pts_fig,
                    closed=True,
                    transform=fig.transFigure,
                    facecolor=palette[face_idx],
                    edgecolor="#4b5563",
                    linewidth=1.1,
                    alpha=0.95,
                    zorder=600 + (6 * cube_idx) + local_idx,
                    clip_on=False,
                )
                fig.add_artist(poly)
            outline_segments = cube.get("outline_segments", ())
            for local_idx, seg in enumerate(outline_segments):
                p0, p1 = seg
                d0 = _proj_3d_to_2d(ax, p0[0], p0[1], p0[2])
                d1 = _proj_3d_to_2d(ax, p1[0], p1[1], p1[2])
                f0 = inv.transform(d0)
                f1 = inv.transform(d1)
                line = plt.Line2D(
                    [f0[0], f1[0]],
                    [f0[1], f1[1]],
                    transform=fig.transFigure,
                    color="#4b5563",
                    linewidth=1.1,
                    alpha=0.95,
                    zorder=650 + (6 * cube_idx) + local_idx,
                    clip_on=False,
                )
                fig.add_artist(line)

    def plot(
        self,
        input_block: InputBlock,
        conv_block: ConvBlock,
        pool_block: MaxPoolBlock | None = None,
        out_path: str = "benchmarks/plots/input_conv.png",
    ) -> Path:
        in_h, in_w = _parse_size(input_block.size)
        cv_h, cv_w = _parse_size(conv_block.size)
        if pool_block is None:
            ref_hw = float(max(in_h, in_w, cv_h, cv_w))
        else:
            mp_h, mp_w = _parse_size(pool_block.size)
            ref_hw = float(max(in_h, in_w, cv_h, cv_w, mp_h, mp_w))

        in_x, in_y, in_z = input_block._dims(ref_hw=ref_hw)
        cv_x, cv_y, cv_z = conv_block._dims(
            ref_hw=ref_hw,
            channel_scale=self.channel_scale,
            min_depth=self.min_conv_depth,
        )
        if pool_block is None:
            mp_x = mp_y = mp_z = 0.0
            mp_h = mp_w = 0
        else:
            mp_h, mp_w = _parse_size(pool_block.size)
            mp_x, mp_y, mp_z = pool_block._dims(
                ref_hw=ref_hw,
                channel_scale=self.channel_scale,
                min_depth=self.min_conv_depth,
            )

        theta = math.radians(float(self.rot))
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        def _rotate_xy(point: tuple[float, float, float]) -> tuple[float, float, float]:
            px, py, pz = point
            return (cos_t * px - sin_t * py, sin_t * px + cos_t * py, pz)

        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor("#f3f3f3")
        ax.set_proj_type("ortho")
        ax.view_init(elev=self.elev, azim=self.azim, roll=0)
        try:
            ax.computed_zorder = False
        except Exception:
            pass

        all_points: list[tuple[float, float, float]] = []
        kernel_quads: list[dict] = []
        draw_order = 10

        def _draw_faces(origin: tuple[float, float, float], x_len: float, y_len: float, z_len: float, color: str) -> None:
            nonlocal draw_order
            raw_faces = _box_faces(origin, x_len, y_len, z_len)
            rotated = [[_rotate_xy(p) for p in face] for face in raw_faces]
            for face in rotated:
                all_points.extend(face)
            poly = Poly3DCollection(
                rotated,
                facecolors=_face_palette(color, shade_strength=self.shade_strength),
                edgecolors="#4b5563",
                linewidths=1.1,
                alpha=0.95,
                zorder=draw_order,
            )
            ax.add_collection3d(poly)
            draw_order += 1

        def _draw_rect_on_x_plane(
            x_plane: float,
            y0: float,
            y1: float,
            z0: float,
            z1: float,
            *,
            edge: str,
            fill: str | None = None,
            alpha: float = 1.0,
            lw: float = 1.2,
            ls: str = "-",
        ) -> None:
            pts_raw = [
                (x_plane, y0, z0),
                (x_plane, y1, z0),
                (x_plane, y1, z1),
                (x_plane, y0, z1),
            ]
            pts = [_rotate_xy(p) for p in pts_raw]
            all_points.extend(pts)
            kernel_quads.append(
                {
                    "pts3d": pts,
                    "edge": edge,
                    "fill": fill,
                    "alpha": alpha,
                    "lw": lw,
                    "ls": ls,
                }
            )

        # Center-align blocks in Y/Z so links can be horizontal between block centers.
        center_y = 0.5 * max(in_y, cv_y, mp_y if pool_block is not None else 0.0)
        center_z = 0.5 * max(in_z, cv_z, mp_z if pool_block is not None else 0.0)
        in_y0 = center_y - 0.5 * in_y
        in_z0 = center_z - 0.5 * in_z
        cv_y0 = center_y - 0.5 * cv_y
        cv_z0 = center_z - 0.5 * cv_z
        if pool_block is None:
            mp_y0 = mp_z0 = 0.0
        else:
            mp_y0 = center_y - 0.5 * mp_y
            mp_z0 = center_z - 0.5 * mp_z

        # Input RGB/gray slices
        in_slice_gap = float(self.channel_gap) * max(in_y, in_z)
        x_cursor = 0.0
        input_colors = input_block._channel_colors()
        for base in input_colors:
            _draw_faces((x_cursor, in_y0, in_z0), in_x, in_y, in_z, base)
            x_cursor += in_x + in_slice_gap
        in_total_x = (len(input_colors) * in_x) + (max(len(input_colors) - 1, 0) * in_slice_gap)

        # Conv block
        conv_x0 = in_total_x + float(self.spacing)
        _draw_faces((conv_x0, cv_y0, cv_z0), cv_x, cv_y, cv_z, conv_block.color)
        if pool_block is not None:
            pool_x0 = conv_x0 + cv_x + float(self.spacing)
            _draw_faces((pool_x0, mp_y0, mp_z0), mp_x, mp_y, mp_z, pool_block.color)
        else:
            pool_x0 = 0.0

        if self.show_kernel_overlay:
            # Visual encoding of conv params on input surface:
            # dashed padding window + two kernel footprints shifted by stride.
            kh, kw = int(conv_block.filter_size[0]), int(conv_block.filter_size[1])
            sh, sw = _as_pair(conv_block.stride)
            ph, pw = _as_pair(conv_block.padding)

            k_h = max(0.01, (float(kh) / float(in_h)) * in_z)
            k_w = max(0.01, (float(kw) / float(in_w)) * in_y)
            s_w = max(0.0, (float(sw) / float(in_w)) * in_y)
            p_h = max(0.0, (float(ph) / float(in_h)) * in_z)
            p_w = max(0.0, (float(pw) / float(in_w)) * in_y)

            last_slice_x0 = in_total_x - in_x
            # Place overlay slightly outside the face toward the gap side.
            x_plane = last_slice_x0 + in_x + 0.02 * in_x

            # First kernel anchor on the visible input plane
            k1_y0 = in_y0 + 0.20 * in_y
            k1_z0 = in_z0 + 0.42 * in_z
            k1_y1 = k1_y0 + k_w
            k1_z1 = k1_z0 + k_h

            # Second kernel shifted by stride (Y-axis for clarity)
            k2_y0 = k1_y0 + s_w
            k2_z0 = k1_z0
            k2_y1 = k2_y0 + k_w
            k2_z1 = k2_z0 + k_h

            # Dashed padding window around first kernel
            _draw_rect_on_x_plane(
                x_plane,
                k1_y0 - p_w,
                k1_y1 + p_w,
                k1_z0 - p_h,
                k1_z1 + p_h,
                edge="#1f2937",
                fill=None,
                lw=1.1,
                ls="--",
            )

            # Stride shading between first and second sample positions
            if s_w > 0.0:
                _draw_rect_on_x_plane(
                    x_plane,
                    k1_y0,
                    k2_y0,
                    k1_z0,
                    k1_z1,
                    edge="#2a9d8f",
                    fill="#2a9d8f",
                    alpha=0.28,
                    lw=1.0,
                )

            # Kernel footprints
            _draw_rect_on_x_plane(
                x_plane,
                k1_y0,
                k1_y1,
                k1_z0,
                k1_z1,
                edge="#b91c1c",
                fill="#ef4444",
                alpha=0.45,
                lw=1.3,
            )
            _draw_rect_on_x_plane(
                x_plane,
                k2_y0,
                k2_y1,
                k2_z0,
                k2_z1,
                edge="#b45309",
                fill="#f59e0b",
                alpha=0.42,
                lw=1.2,
            )

        # ---------------------------------------------------------------
        # Arrows: draw as 2-D overlays to keep them in foreground.
        # ---------------------------------------------------------------
        back_pad = 0.18  # fraction of block Y-depth to pull toward viewer
        y_ref = max(in_y, cv_y, mp_y if pool_block is not None else 0.0)
        arrow_y = center_y - back_pad * y_ref

        last_slice_x0 = in_total_x - in_x
        arrows_3d: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []

        # Input -> Conv
        in_out_3d = _rotate_xy((
            last_slice_x0 + in_x,
            arrow_y,
            center_z,
        ))
        cv_in_3d = _rotate_xy((
            conv_x0,
            arrow_y,
            center_z,
        ))
        arrows_3d.append((in_out_3d, cv_in_3d))

        # Conv -> Pool
        if pool_block is not None:
            cv_out_3d = _rotate_xy((
                conv_x0 + cv_x,
                arrow_y,
                center_z,
            ))
            mp_in_3d = _rotate_xy((
                pool_x0,
                arrow_y,
                center_z,
            ))
            arrows_3d.append((cv_out_3d, mp_in_3d))

        # Labels (projected to 2D so rotation is consistent)
        in_ctr = _rotate_xy((0.5 * in_total_x, center_y, in_z0))
        cv_ctr = _rotate_xy((conv_x0 + 0.5 * cv_x, center_y, cv_z0))
        if pool_block is not None:
            mp_ctr = _rotate_xy((pool_x0 + 0.5 * mp_x, center_y, mp_z0))
        label_ref_z = max(in_z, cv_z, mp_z if pool_block is not None else 0.0)
        name_z = -0.24 * label_ref_z
        shape_z = -0.40 * label_ref_z
        input_name_anchor = _rotate_xy((0.0, in_y0 + 0.5 * in_y, center_z))
        labels_2d: list[dict] = [
            {
                "pt3d": (input_name_anchor[0], input_name_anchor[1], input_name_anchor[2]),
                "text": input_block.name,
                "fontsize": self.name_fontsize,
                "rotation": 0.0,
                "ha": "right",
                "dx_fig": self.input_name_dx_fig,
            },
            {
                "pt3d": (in_ctr[0], in_ctr[1], shape_z),
                "text": f"{in_h} x {in_w} x {input_block.channels}",
                "fontsize": self.label_fontsize,
                "rotation": self.label_rotation,
                "dy_fig": self.size_label_dy_fig,
            },
            {
                "pt3d": (cv_ctr[0], cv_ctr[1], name_z),
                "text": f"{conv_block.name}\n{conv_block.params_text()}",
                "fontsize": self.name_fontsize,
                "rotation": self.label_rotation,
            },
            {
                "pt3d": (cv_ctr[0], cv_ctr[1], shape_z),
                "text": f"{cv_h} x {cv_w} x {conv_block.channels}",
                "fontsize": self.label_fontsize,
                "rotation": self.label_rotation,
                "dy_fig": self.size_label_dy_fig,
            },
        ]
        if pool_block is not None:
            labels_2d.extend(
                [
                    {
                        "pt3d": (mp_ctr[0], mp_ctr[1], name_z),
                        "text": f"{pool_block.name}\n{pool_block.params_text()}",
                        "fontsize": self.name_fontsize,
                        "rotation": self.label_rotation,
                    },
                    {
                        "pt3d": (mp_ctr[0], mp_ctr[1], shape_z),
                        "text": f"{mp_h} x {mp_w} x {pool_block.channels}",
                        "fontsize": self.label_fontsize,
                        "rotation": self.label_rotation,
                        "dy_fig": self.size_label_dy_fig,
                    },
                ]
            )

        arrow_pts = [p for seg in arrows_3d for p in seg]
        x_vals = [p[0] for p in all_points] + [p[0] for p in arrow_pts] + [in_ctr[0], cv_ctr[0]]
        y_vals = [p[1] for p in all_points] + [p[1] for p in arrow_pts] + [in_ctr[1], cv_ctr[1]]
        z_vals = [p[2] for p in all_points] + [p[2] for p in arrow_pts]
        if pool_block is not None:
            x_vals.append(mp_ctr[0])
            y_vals.append(mp_ctr[1])
        x_min, x_max = min(x_vals), max(x_vals)
        y_min, y_max = min(y_vals), max(y_vals)
        z_min, z_max = min(z_vals), max(z_vals)

        ref = max(in_y, in_z, cv_y, cv_z, mp_y if pool_block is not None else 0.0, mp_z if pool_block is not None else 0.0, 1e-6)
        pad = 0.05 * ref
        label_pad = 0.28 * max(in_z, cv_z, mp_z if pool_block is not None else 0.0)
        ax.set_xlim(x_min - pad, x_max + pad)
        ax.set_ylim(y_min - pad, y_max + pad)
        ax.set_zlim(z_min - label_pad, z_max + pad)
        x_span = max(1e-6, (x_max - x_min) + 2.0 * pad)
        y_span = max(1e-6, (y_max - y_min) + 2.0 * pad)
        z_span = max(1e-6, (z_max - z_min) + label_pad + pad)
        ax.set_box_aspect((0.48 * (x_span / ref), y_span / ref, z_span / ref))
        ax.set_axis_off()

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()

        # Draw kernel/padding/stride overlays AFTER layout as 2D projection overlays.
        self._draw_quads_2d(fig, ax, kernel_quads)
        self._draw_texts_2d(fig, ax, labels_2d)

        # Draw arrows AFTER tight_layout so projection is stable.
        for a_start, a_end in arrows_3d:
            self._draw_arrow_2d(fig, ax, a_start, a_end)

        fig.savefig(out, dpi=220)
        plt.close(fig)
        return out.resolve()

    def plot_overview(
        self,
        input_block: InputBlock,
        blocks: list[ConvBlock | MaxPoolBlock | ComputeBlock],
        out_path: str = "benchmarks/plots/cct_overview_3d.png",
        title: str | None = "CCT Architecture (Siracusa Runtime)",
        subtitle: str | None = "Tokenizer + 2 transformer blocks",
        show_non_input_names: bool = False,
        show_sizes: bool = True,
        show_legend: bool = True,
        canvas_size: tuple[float, float] | None = None,
        crop_to_content: bool = False,
        input_size_text: str | None = None,
        show_autoregressive_loop: bool = False,
        autoregressive_label: str | None = None,
        show_kv_cache: bool = False,
        kv_dim: int | None = None,
        kv_runtime_max_tokens: int | None = None,
        linear_stack_max_classes: int = 24,
        residual_mhsa_drop_factor: float = 0.24,
        residual_mlp_drop_factor: float = 0.27,
        residual_label_dy_fig: float = -0.004,
        kv_cache_drop_factor: float = 0.56,
        legend_loc: str = "lower center",
        legend_bbox_to_anchor: tuple[float, float] = (0.5, 0.19),
        legend_ncol: int | None = None,
    ) -> Path:
        if not blocks:
            raise ValueError("blocks must not be empty")

        in_h, in_w = _parse_size(input_block.size)
        hw_vals = [in_h, in_w]
        for b in blocks:
            bh, bw = _parse_size(b.size)
            hw_vals.extend([bh, bw])
        ref_hw = float(max(hw_vals))

        in_x, in_y, in_z = input_block._dims(ref_hw=ref_hw)
        in_y *= self.overview_width_scale
        in_z *= self.overview_height_scale
        dims: list[tuple[float, float, float]] = []
        for b in blocks:
            bx, by, bz = b._dims(
                ref_hw=ref_hw,
                channel_scale=self.overview_channel_scale,
                min_depth=self.overview_min_depth,
            )
            # Nonlinear spatial scaling keeps later (e.g., 8x8) blocks visible.
            by = max(self.overview_min_face, by ** self.overview_spatial_gamma)
            bz = max(self.overview_min_face, bz ** self.overview_spatial_gamma)
            by *= self.overview_width_scale
            bz *= self.overview_height_scale
            dims.append((bx, by, bz))

        theta = math.radians(float(self.rot))
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        def _rotate_xy(point: tuple[float, float, float]) -> tuple[float, float, float]:
            px, py, pz = point
            return (cos_t * px - sin_t * py, sin_t * px + cos_t * py, pz)

        if canvas_size is None:
            fig_w = max(12.0, 0.95 * (len(blocks) + 2))
            fig_h = 6.6
        else:
            fig_w = float(canvas_size[0])
            fig_h = float(canvas_size[1])
        fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#f3f3f3")
        # Use almost the full figure area for the 3-D scene.
        ax = fig.add_axes([0.004, 0.06, 0.992, 0.86], projection="3d")
        ax.set_facecolor("#f3f3f3")
        ax.set_proj_type("ortho")
        ax.view_init(elev=self.elev, azim=self.azim, roll=0)
        try:
            ax.computed_zorder = False
        except Exception:
            pass
        # Prevent 3D panes from clipping/hiding edge blocks.
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            try:
                axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
                axis.pane.set_edgecolor((1.0, 1.0, 1.0, 0.0))
                axis.pane.fill = False
            except Exception:
                pass
            try:
                axis._axinfo["grid"]["linewidth"] = 0.0
            except Exception:
                pass

        all_points: list[tuple[float, float, float]] = []
        overlay_quads: list[dict] = []
        overlay_paths: list[dict] = []
        overview_cubes_2d: list[dict] = []
        mhsa_qkv_labels: list[dict] = []
        residual_labels_2d: list[dict] = []
        residual_specs: list[dict] = []
        extra_labels_2d: list[dict] = []
        mhsa_specs: list[dict] = []

        def _draw_faces(
            origin: tuple[float, float, float],
            x_len: float,
            y_len: float,
            z_len: float,
            color: str,
        ) -> None:
            raw_faces = _box_faces(origin, x_len, y_len, z_len)
            rotated = [[_rotate_xy(p) for p in face] for face in raw_faces]
            for face in rotated:
                all_points.extend(face)
            overview_cubes_2d.append(
                {
                    "faces": rotated,
                    "palette": _face_palette(color, shade_strength=self.shade_strength),
                    "visible_face_indices": (1, 4, 2),
                }
            )

        def _draw_frustum(
            x0: float,
            x_len: float,
            y_back: float,
            z_back: float,
            y_front: float,
            z_front: float,
            color: str,
        ) -> None:
            raw_faces = _frustum_faces(
                x0=x0,
                x_len=x_len,
                y_back=y_back,
                z_back=z_back,
                y_front=y_front,
                z_front=z_front,
                center_y=center_y,
                center_z=center_z,
            )
            rotated = [[_rotate_xy(p) for p in face] for face in raw_faces]
            for face in rotated:
                all_points.extend(face)
            overview_cubes_2d.append(
                {
                    "faces": rotated,
                    "palette": _face_palette(color, shade_strength=self.shade_strength),
                    # Include the bottom face to fill the small visible wedge.
                    "visible_face_indices": (0, 1, 4, 2),
                    # Add only the hidden bottom edges needed to close frustum outline.
                    "outline_segments": (
                        (rotated[0][2], rotated[0][3]),  # v2 -> v3
                        (rotated[0][3], rotated[0][0]),  # v3 -> v0
                    ),
                }
            )

        def _draw_class_cube_stack(
            x0: float,
            *,
            count: int,
            x_hint: float,
            y_hint: float,
            z_hint: float,
            color: str,
        ) -> tuple[float, float, float, float]:
            """
            Draw N vertically stacked cubes centered in Y/Z.
            Returns (y0, z0, edge, total_z) of the stack envelope.
            """
            n = max(1, int(count))
            gap_ratio = 0.18
            edge_from_z = z_hint / max(1e-6, n + (n - 1) * gap_ratio)
            edge = min(x_hint, y_hint, edge_from_z)
            edge = max(1e-6, edge)
            gap = gap_ratio * edge
            total_z = (n * edge) + ((n - 1) * gap)
            y0 = center_y - 0.5 * edge
            z0 = center_z - 0.5 * total_z
            for cube_idx in range(n):
                cz0 = z0 + cube_idx * (edge + gap)
                _draw_faces((x0, y0, cz0), edge, edge, edge, color)
            return y0, z0, edge, total_z

        def _draw_mhsa_shape(
            x0: float,
            y0: float,
            z0: float,
            x_len: float,
            y_len: float,
            z_len: float,
            color: str,
        ) -> None:
            """
            Geometry-only MHSA icon:
            three equal Q/K/V slices with per-slice labels.
            """
            g_x = min(0.09 * x_len, 0.020)
            slice_x = (x_len - 2.0 * g_x) / 3.0
            if slice_x <= 0.02:
                _draw_faces((x0, y0, z0), x_len, y_len, z_len, color)
                return

            slice_colors = (color, _shade(color, 0.94), _shade(color, 0.88))
            for i, tag in enumerate(("Q", "K", "V")):
                sx0 = x0 + i * (slice_x + g_x)
                _draw_faces((sx0, y0, z0), slice_x, y_len, z_len, slice_colors[i])
                tag_anchor = _rotate_xy((sx0 + 0.5 * slice_x, y0 + 0.50 * y_len, z0 + z_len))
                mhsa_qkv_labels.append(
                    {
                        "pt3d": (tag_anchor[0], tag_anchor[1], tag_anchor[2]),
                        "text": tag,
                        "dx_fig": (-0.0025, 0.0, 0.0025)[i],
                        "dy_fig": 0.016,
                    }
                )

        def _queue_rect_on_x_plane(
            x_plane: float,
            y0: float,
            y1: float,
            z0: float,
            z1: float,
            *,
            edge: str,
            fill: str | None = None,
            alpha: float = 1.0,
            lw: float = 1.2,
            ls: str = "-",
        ) -> None:
            pts_raw = [
                (x_plane, y0, z0),
                (x_plane, y1, z0),
                (x_plane, y1, z1),
                (x_plane, y0, z1),
            ]
            pts = [_rotate_xy(p) for p in pts_raw]
            all_points.extend(pts)
            overlay_quads.append(
                {
                    "pts3d": pts,
                    "edge": edge,
                    "fill": fill,
                    "alpha": alpha,
                    "lw": lw,
                    "ls": ls,
                }
            )

        def _queue_polyline(
            pts_raw: list[tuple[float, float, float]],
            *,
            color: str = "#334155",
            lw: float = 1.1,
            alpha: float = 0.9,
            arrow_end: bool = False,
            zorder: float = 997,
        ) -> None:
            pts = [_rotate_xy(p) for p in pts_raw]
            all_points.extend(pts)
            overlay_paths.append(
                {
                    "pts3d": pts,
                    "color": color,
                    "lw": lw,
                    "alpha": alpha,
                    "arrow_end": arrow_end,
                    "zorder": zorder,
                    "arrow_scale": 8.5,
                }
            )

        def _queue_polyline_anchor_fig(
            anchor_raw: tuple[float, float, float],
            offsets_fig: list[tuple[float, float]],
            *,
            color: str = "#334155",
            lw: float = 1.1,
            alpha: float = 0.9,
            arrow_end: bool = False,
            zorder: float = 997,
        ) -> None:
            anchor = _rotate_xy(anchor_raw)
            all_points.append(anchor)
            overlay_paths.append(
                {
                    "anchor3d": anchor,
                    "offsets_fig": offsets_fig,
                    "color": color,
                    "lw": lw,
                    "alpha": alpha,
                    "arrow_end": arrow_end,
                    "zorder": zorder,
                    "arrow_scale": 8.5,
                }
            )

        def _queue_plus_marker_anchor_fig(
            anchor_raw: tuple[float, float, float],
            offset_fig: tuple[float, float],
            *,
            rx: float = 0.0044,
            ry: float = 0.0106,
            edge: str = "#2f8f9b",
            fill: str = "#8fcca7",
            plus_color: str = "#275e57",
            lw: float = 1.0,
            alpha: float = 0.96,
            zorder: float = 1000,
        ) -> None:
            anchor = _rotate_xy(anchor_raw)
            all_points.append(anchor)
            overlay_paths.append(
                {
                    "kind": "plus_marker",
                    "anchor3d": anchor,
                    "offset_fig": (float(offset_fig[0]), float(offset_fig[1])),
                    "rx": rx,
                    "ry": ry,
                    "edge": edge,
                    "fill": fill,
                    "plus_color": plus_color,
                    "lw": lw,
                    "alpha": alpha,
                    "zorder": zorder,
                }
            )

        def _queue_token_pos_posenc_hint(
            x0: float,
            y0: float,
            z0: float,
            x_len: float,
            y_len: float,
            z_len: float,
        ) -> None:
            # Anchor to the top-center of Token/Pos, then draw the glyph in
            # screen space so it stays legible independent of perspective.
            anchor_raw = (x0 + 0.50 * x_len, y0 + 0.50 * y_len, z0 + z_len)

            wave_lift = 0.056
            ring_rx = 0.012
            # Figure coordinates are wider than tall in this layout, so use
            # a larger y-radius to keep the ring visually circular.
            ring_ry = 0.029

            ring_offsets: list[tuple[float, float]] = []
            n_ring = 49
            for i in range(n_ring):
                t = i / float(max(1, n_ring - 1))
                th = 2.0 * math.pi * t
                ring_offsets.append((ring_rx * math.cos(th), wave_lift + ring_ry * math.sin(th)))
            _queue_polyline_anchor_fig(
                anchor_raw,
                ring_offsets,
                color="#334155",
                lw=1.25,
                alpha=0.93,
                zorder=999,
            )

            wave_half_w = 0.0085
            wave_amp = 0.0044
            n = 65
            wave_offsets: list[tuple[float, float]] = []
            for i in range(n):
                t = i / float(max(1, n - 1))
                dx = wave_half_w * (2.0 * t - 1.0)
                dy = wave_lift + wave_amp * math.sin(2.0 * math.pi * 1.35 * t - 0.20)
                wave_offsets.append((dx, dy))
            _queue_polyline_anchor_fig(
                anchor_raw,
                wave_offsets,
                color="#334155",
                lw=1.30,
                alpha=0.93,
                zorder=999,
            )

            # Explicitly vertical feed arrow from the wave down to the block.
            _queue_polyline_anchor_fig(
                anchor_raw,
                [(0.0, wave_lift - ring_ry - 0.001), (0.0, 0.003)],
                color="#334155",
                lw=1.20,
                alpha=0.95,
                arrow_end=True,
                zorder=999,
            )

        def _queue_residual_skip_hint(
            tap_raw: tuple[float, float, float],
            merge_raw: tuple[float, float, float],
            *,
            kind: str,
            label_text: str | None = None,
        ) -> None:
            """
            Draw an engineered residual route tied to true connector geometry:
            tap at input-side flow line, route below, merge at output flow line.
            """
            tap_x, tap_y, tap_z = tap_raw
            merge_x, merge_y, merge_z = merge_raw
            span_x = max(1e-6, merge_x - tap_x)
            # Keep residual routes configurable to avoid overlaps in dense layouts.
            drop_scale = float(residual_mhsa_drop_factor if kind == "mhsa" else residual_mlp_drop_factor)
            drop = max(0.06 * z_max, drop_scale * z_max)
            z_low = tap_z - drop
            kx = min(0.16 * span_x, 0.18)
            p0 = (tap_x, tap_y, tap_z)
            p3 = (tap_x + kx, tap_y, z_low)
            p4 = (merge_x - kx, merge_y, z_low)
            p7 = (merge_x, merge_y, merge_z)
            c1 = (tap_x, tap_y, tap_z - 0.46 * drop)
            c2 = (tap_x + 0.28 * kx, tap_y, z_low + 0.11 * drop)
            c3 = (merge_x - 0.28 * kx, merge_y, z_low + 0.11 * drop)
            c4 = (merge_x, merge_y, merge_z - 0.46 * drop)

            def _cubic(
                a: tuple[float, float, float],
                b: tuple[float, float, float],
                c: tuple[float, float, float],
                d: tuple[float, float, float],
                n: int,
            ) -> list[tuple[float, float, float]]:
                pts: list[tuple[float, float, float]] = []
                for i in range(max(2, n)):
                    t = i / float(max(1, n - 1))
                    u = 1.0 - t
                    pts.append(
                        (
                            (u * u * u * a[0]) + (3.0 * u * u * t * b[0]) + (3.0 * u * t * t * c[0]) + (t * t * t * d[0]),
                            (u * u * u * a[1]) + (3.0 * u * u * t * b[1]) + (3.0 * u * t * t * c[1]) + (t * t * t * d[1]),
                            (u * u * u * a[2]) + (3.0 * u * u * t * b[2]) + (3.0 * u * t * t * c[2]) + (t * t * t * d[2]),
                        )
                    )
                return pts

            left_curve = _cubic(p0, c1, c2, p3, n=18)
            right_curve = _cubic(p4, c3, c4, p7, n=18)
            n_bottom = 8
            bottom = [
                (
                    p3[0] + (p4[0] - p3[0]) * (i / float(max(1, n_bottom - 1))),
                    tap_y,
                    z_low,
                )
                for i in range(n_bottom)
            ]
            pts_raw = left_curve[:-1] + bottom[:-1] + right_curve
            # Soft under-stroke for depth and cleaner antialiasing.
            _queue_polyline(
                pts_raw,
                color="#8cc9c9",
                lw=2.25,
                alpha=0.34,
                arrow_end=False,
                zorder=997,
            )
            _queue_polyline(
                pts_raw,
                color=self.color,
                lw=1.32,
                alpha=0.94,
                arrow_end=True,
                zorder=998,
            )

            _queue_plus_marker_anchor_fig(
                merge_raw,
                (0.0, 0.0),
                rx=0.0044,
                ry=0.0106,
                edge=self.color,
                fill="#8fcca7",
                plus_color="#275e57",
                lw=1.0,
                alpha=0.97,
                zorder=1000,
            )

            if label_text:
                lx = 0.5 * (tap_x + merge_x)
                lbl_anchor = _rotate_xy((lx, tap_y, z_low))
                residual_labels_2d.append(
                    {
                        "pt3d": (lbl_anchor[0], lbl_anchor[1], lbl_anchor[2]),
                        "text": label_text,
                        "fontsize": max(6.0, 0.78 * self.name_fontsize),
                        "rotation": 0.0,
                        "ha": "center",
                        "va": "top",
                        "dy_fig": float(residual_label_dy_fig),
                        "color": self.color,
                        "zorder": 1002,
                    }
                )

        def _block_color(block: ConvBlock | MaxPoolBlock | ComputeBlock) -> str:
            if isinstance(block, ConvBlock):
                return block.color
            if isinstance(block, MaxPoolBlock):
                return block.color
            return block.resolved_color()

        def _block_kind(block: ConvBlock | MaxPoolBlock | ComputeBlock) -> str:
            if isinstance(block, ConvBlock):
                return "conv"
            if isinstance(block, MaxPoolBlock):
                return "maxpool"
            return block.kind.lower()

        def _size_text(block: ConvBlock | MaxPoolBlock | ComputeBlock) -> str:
            if isinstance(block, ComputeBlock) and block.size_label is not None:
                return block.size_label
            bh, bw = _parse_size(block.size)
            if block.channels <= 1:
                return f"{bh} x {bw}"
            return f"{bh} x {bw} x {block.channels}"

        def _operator_overlay(
            prev_geom: tuple[float, float, float, float, float, float],
            op: ConvBlock | MaxPoolBlock,
            *,
            k_edge_a: str,
            k_fill_a: str,
            k_edge_b: str,
            k_fill_b: str,
            stride_fill: str,
        ) -> None:
            prev_x0, prev_y0, prev_z0, prev_x, prev_y, prev_z = prev_geom
            if isinstance(op, ConvBlock):
                kh, kw = int(op.filter_size[0]), int(op.filter_size[1])
                sh, sw = _as_pair(op.stride)
                ph, pw = _as_pair(op.padding)
            else:
                kh, kw = int(op.window_size[0]), int(op.window_size[1])
                sh, sw = _as_pair(op.stride)
                ph, pw = _as_pair(op.padding)

            k_h = max(0.01, (float(kh) / float(max(1, in_h))) * prev_z)
            k_w = max(0.01, (float(kw) / float(max(1, in_w))) * prev_y)
            s_w = max(0.0, (float(sw) / float(max(1, in_w))) * prev_y)
            p_h = max(0.0, (float(ph) / float(max(1, in_h))) * prev_z)
            p_w = max(0.0, (float(pw) / float(max(1, in_w))) * prev_y)

            x_plane = prev_x0 + prev_x + 0.02 * prev_x
            k1_y0 = prev_y0 + 0.20 * prev_y
            k1_z0 = prev_z0 + 0.42 * prev_z
            k1_y1 = k1_y0 + k_w
            k1_z1 = k1_z0 + k_h

            k2_y0 = k1_y0 + s_w
            k2_y1 = k2_y0 + k_w

            _queue_rect_on_x_plane(
                x_plane,
                k1_y0 - p_w,
                k1_y1 + p_w,
                k1_z0 - p_h,
                k1_z1 + p_h,
                edge="#1f2937",
                fill=None,
                lw=1.1,
                ls="--",
            )
            if s_w > 0.0:
                _queue_rect_on_x_plane(
                    x_plane,
                    k1_y0,
                    k2_y0,
                    k1_z0,
                    k1_z1,
                    edge=stride_fill,
                    fill=stride_fill,
                    alpha=0.25,
                    lw=1.0,
                )
            _queue_rect_on_x_plane(
                x_plane,
                k1_y0,
                k1_y1,
                k1_z0,
                k1_z1,
                edge=k_edge_a,
                fill=k_fill_a,
                alpha=0.44,
                lw=1.2,
            )
            _queue_rect_on_x_plane(
                x_plane,
                k2_y0,
                k2_y1,
                k1_z0,
                k1_z1,
                edge=k_edge_b,
                fill=k_fill_b,
                alpha=0.40,
                lw=1.1,
            )

        y_max = max([in_y] + [d[1] for d in dims])
        z_max = max([in_z] + [d[2] for d in dims])
        center_y = 0.5 * y_max
        center_z = 0.5 * z_max
        in_y0 = center_y - 0.5 * in_y
        in_z0 = center_z - 0.5 * in_z

        block_geoms: list[tuple[float, float, float, float, float, float]] = []

        in_slice_gap = float(self.channel_gap) * max(in_y, in_z)
        x_cursor = 0.0
        input_colors = input_block._channel_colors()
        for base in input_colors:
            _draw_faces((x_cursor, in_y0, in_z0), in_x, in_y, in_z, base)
            x_cursor += in_x + in_slice_gap
        in_total_x = (len(input_colors) * in_x) + (max(len(input_colors) - 1, 0) * in_slice_gap)

        x_gap = float(self.spacing) * self.overview_spacing_scale
        mhsa_res_idx = 0
        mlp_res_idx = 0

        for idx, block in enumerate(blocks):
            bx, by, bz = dims[idx]
            x0 = in_total_x + x_gap if idx == 0 else (block_geoms[-1][0] + block_geoms[-1][3] + x_gap)
            block_kind = _block_kind(block)
            is_class_output = (
                idx == len(blocks) - 1
                and isinstance(block, ComputeBlock)
                and block.kind.lower() == "linear"
            )
            class_count = 0
            if is_class_output:
                if block.size_label is not None and block.size_label.strip().isdigit():
                    class_count = int(block.size_label.strip())
                elif block.channels > 1:
                    class_count = int(block.channels)
            if is_class_output and 1 < class_count <= max(1, int(linear_stack_max_classes)):
                by0, bz0, edge, total_z = _draw_class_cube_stack(
                    x0,
                    count=class_count,
                    x_hint=bx,
                    y_hint=by,
                    z_hint=bz,
                    color=_block_color(block),
                )
                block_geoms.append((x0, by0, bz0, edge, edge, total_z))
                continue
            is_norm_pool = isinstance(block, ComputeBlock) and block.kind.lower() == "norm_pool"
            is_pool_frustum = isinstance(block, MaxPoolBlock) or is_norm_pool
            if is_pool_frustum:
                if idx == 0:
                    y_back, z_back = in_y, in_z
                else:
                    y_back, z_back = dims[idx - 1][1], dims[idx - 1][2]
                if idx + 1 < len(dims):
                    y_front, z_front = dims[idx + 1][1], dims[idx + 1][2]
                else:
                    y_front, z_front = by, bz
                if is_norm_pool:
                    # Ensure norm-pool remains visibly trapezoidal even when the
                    # neighboring blocks share the same spatial dimensions.
                    y_front = min(y_front, 0.72 * y_back)
                    z_front = min(z_front, 0.72 * z_back)
                _draw_frustum(x0, bx, y_back, z_back, y_front, z_front, _block_color(block))
                by0 = center_y - 0.5 * y_front
                bz0 = center_z - 0.5 * z_front
                block_geoms.append((x0, by0, bz0, bx, y_front, z_front))
            else:
                by0 = center_y - 0.5 * by
                bz0 = center_z - 0.5 * bz
                color = _block_color(block)
                if block_kind == "mlp":
                    # Two fused stages to suggest linear1 -> activation -> linear2.
                    split_gap = min(0.11 * bx, 0.032)
                    stage_x = 0.5 * (bx - split_gap)
                    if stage_x > 0.01:
                        _draw_faces((x0, by0, bz0), stage_x, by, bz, color)
                        _draw_faces((x0 + stage_x + split_gap, by0, bz0), stage_x, by, bz, _shade(color, 0.90))
                    else:
                        _draw_faces((x0, by0, bz0), bx, by, bz, color)
                    block_geoms.append((x0, by0, bz0, bx, by, bz))
                    residual_specs.append(
                        {
                            "idx": len(block_geoms) - 1,
                            "kind": "mlp",
                            "label": f"B{mlp_res_idx} ffn res",
                        }
                    )
                    mlp_res_idx += 1
                elif block_kind == "token_pos":
                    _draw_faces((x0, by0, bz0), bx, by, bz, color)
                    _queue_token_pos_posenc_hint(x0, by0, bz0, bx, by, bz)
                    block_geoms.append((x0, by0, bz0, bx, by, bz))
                elif block_kind == "mhsa":
                    layer_idx = mhsa_res_idx
                    _draw_mhsa_shape(x0, by0, bz0, bx, by, bz, color)
                    block_geoms.append((x0, by0, bz0, bx, by, bz))
                    mhsa_specs.append({"idx": len(block_geoms) - 1, "layer": layer_idx, "dim": block.channels})
                    residual_specs.append(
                        {
                            "idx": len(block_geoms) - 1,
                            "kind": "mhsa",
                            "label": f"B{layer_idx} attn res",
                        }
                    )
                    mhsa_res_idx += 1
                else:
                    _draw_faces((x0, by0, bz0), bx, by, bz, color)
                    block_geoms.append((x0, by0, bz0, bx, by, bz))

        arrows_3d: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        back_pad = 0.18
        arrow_y = center_y - back_pad * y_max

        def _gap_arrow_segment(src_out_x: float, dst_in_x: float) -> tuple[float, float]:
            """
            Place the arrow as a centered segment within the inter-block gap.
            A small forward bias can shift the segment toward the next block.
            """
            gap = max(1e-6, dst_in_x - src_out_x)
            center_frac = 0.5 + 0.10 * float(self.forward_bias)
            center_frac = max(0.35, min(0.65, center_frac))
            center_x = src_out_x + center_frac * gap
            # Slightly longer arrows improve readability around residual merges.
            half_len = 0.495 * gap
            pad = 0.006 * gap
            x_start = max(src_out_x + pad, center_x - half_len)
            x_end = min(dst_in_x - pad, center_x + half_len)
            if x_end <= x_start:
                x_start = src_out_x + pad
                x_end = dst_in_x - pad
            return x_start, x_end

        def _append_gap_arrows(src_out_x: float, dst_in_x: float, dst_idx: int) -> None:
            arrow_start_x, arrow_end_x = _gap_arrow_segment(src_out_x, dst_in_x)
            z_offsets = [0.0]
            if 0 <= dst_idx < len(blocks) and _block_kind(blocks[dst_idx]) == "mhsa":
                dst_z = block_geoms[dst_idx][5]
                dz = max(0.03 * z_max, 0.18 * dst_z)
                z_offsets = [-dz, 0.0, dz]
            for z_off in z_offsets:
                arrows_3d.append(
                    (
                        _rotate_xy((arrow_start_x, arrow_y, center_z + z_off)),
                        _rotate_xy((arrow_end_x, arrow_y, center_z + z_off)),
                    )
                )

        last_slice_x0 = in_total_x - in_x
        first_x0, first_y0, _first_z0, first_x, first_y, _first_z = block_geoms[0]
        _append_gap_arrows(last_slice_x0 + in_x, first_x0, 0)
        for i in range(len(block_geoms) - 1):
            sx0, sy0, _sz0, sx, sy, _sz = block_geoms[i]
            dx0, dy0, _dz0, _dx, dy, _dz = block_geoms[i + 1]
            _append_gap_arrows(sx0 + sx, dx0, i + 1)

        def _in_tap_x(dst_idx: int) -> float:
            if dst_idx <= 0:
                src_out = last_slice_x0 + in_x
            else:
                px0, _py0, _pz0, px, _py, _pz = block_geoms[dst_idx - 1]
                src_out = px0 + px
            xs, xe = _gap_arrow_segment(src_out, block_geoms[dst_idx][0])
            # Move the residual tap leftward on the incoming connector.
            return xe - 0.52 * (xe - xs)

        def _out_merge_x(src_idx: int) -> float:
            sx0, _sy0, _sz0, sx, _sy, _sz = block_geoms[src_idx]
            if src_idx + 1 >= len(block_geoms):
                return sx0 + sx
            dx0 = block_geoms[src_idx + 1][0]
            xs, xe = _gap_arrow_segment(sx0 + sx, dx0)
            # Slight left bias so the plus sits centered on the visible arrow body.
            return xs + 0.46 * (xe - xs)

        for spec in residual_specs:
            idx = int(spec["idx"])
            tap_x = _in_tap_x(idx)
            merge_x = _out_merge_x(idx)
            tap_raw = (tap_x, arrow_y, center_z)
            merge_raw = (merge_x, arrow_y, center_z)
            _queue_residual_skip_hint(
                tap_raw,
                merge_raw,
                kind=str(spec["kind"]),
                label_text=str(spec["label"]),
            )

        if show_kv_cache and mhsa_specs:
            cache_k_color = BLOCK_TYPE_COLORS["kv_cache_k"]
            cache_v_color = BLOCK_TYPE_COLORS["kv_cache_v"]
            cache_z_min = 0.0
            for ms in mhsa_specs:
                gidx = int(ms["idx"])
                layer_idx = int(ms["layer"])
                block_dim = int(ms["dim"])
                bx0, _by0, bz0, bx, _by, bz = block_geoms[gidx]
                edge = max(0.10 * z_max, min(0.28 * bz, 0.22 * z_max))
                cache_gap = 0.10 * edge
                mid_x = bx0 + 0.5 * bx
                kx0 = mid_x - edge - 0.5 * cache_gap
                vx0 = mid_x + 0.5 * cache_gap
                cache_y0 = center_y - 0.5 * edge
                cache_z0 = (center_z - 0.5 * z_max) - (float(kv_cache_drop_factor) * z_max + edge)
                cache_z_min = min(cache_z_min, cache_z0)

                _draw_faces((kx0, cache_y0, cache_z0), edge, edge, edge, cache_k_color)
                _draw_faces((vx0, cache_y0, cache_z0), edge, edge, edge, cache_v_color)

                k_ctr = _rotate_xy((kx0 + 0.5 * edge, center_y, cache_z0 + 0.5 * edge))
                v_ctr = _rotate_xy((vx0 + 0.5 * edge, center_y, cache_z0 + 0.5 * edge))
                k_shape = _rotate_xy((kx0 + 0.5 * edge, center_y, cache_z0 - 0.20 * edge))
                v_shape = _rotate_xy((vx0 + 0.5 * edge, center_y, cache_z0 - 0.20 * edge))
                cache_dim = int(block_dim if kv_dim is None else kv_dim)
                extra_labels_2d.append(
                    {
                        "pt3d": (k_ctr[0], k_ctr[1], k_ctr[2]),
                        "text": f"K{layer_idx}",
                        "fontsize": max(5.8, 0.82 * self.name_fontsize),
                        "rotation": 0.0,
                        "ha": "center",
                        "va": "center",
                        "zorder": 1002,
                    }
                )
                extra_labels_2d.append(
                    {
                        "pt3d": (k_shape[0], k_shape[1], k_shape[2]),
                        "text": f"[t+1,{cache_dim}]",
                        "fontsize": max(5.2, 0.72 * self.label_fontsize),
                        "rotation": 0.0,
                        "ha": "center",
                        "va": "top",
                        "dy_fig": -0.004,
                        "color": "#334155",
                        "zorder": 1002,
                    }
                )
                extra_labels_2d.append(
                    {
                        "pt3d": (v_ctr[0], v_ctr[1], v_ctr[2]),
                        "text": f"V{layer_idx}",
                        "fontsize": max(5.8, 0.82 * self.name_fontsize),
                        "rotation": 0.0,
                        "ha": "center",
                        "va": "center",
                        "zorder": 1002,
                    }
                )
                extra_labels_2d.append(
                    {
                        "pt3d": (v_shape[0], v_shape[1], v_shape[2]),
                        "text": f"[t+1,{cache_dim}]",
                        "fontsize": max(5.2, 0.72 * self.label_fontsize),
                        "rotation": 0.0,
                        "ha": "center",
                        "va": "top",
                        "dy_fig": -0.004,
                        "color": "#334155",
                        "zorder": 1002,
                    }
                )

                attn_start_k = (bx0 + 0.33 * bx, arrow_y, bz0 + 0.04 * bz)
                attn_start_v = (bx0 + 0.67 * bx, arrow_y, bz0 + 0.04 * bz)
                k_top = (kx0 + 0.5 * edge, arrow_y, cache_z0 + edge)
                v_top = (vx0 + 0.5 * edge, arrow_y, cache_z0 + edge)
                _queue_polyline([attn_start_k, k_top], color=self.color, lw=1.02, alpha=0.90, arrow_end=True, zorder=997)
                _queue_polyline([attn_start_v, v_top], color=self.color, lw=1.02, alpha=0.90, arrow_end=True, zorder=997)

            if kv_runtime_max_tokens is not None:
                if block_geoms:
                    left_x = block_geoms[0][0]
                    right_x = block_geoms[-1][0] + block_geoms[-1][3]
                else:
                    left_x, right_x = 0.0, 1.0
                note_anchor = _rotate_xy((0.5 * (left_x + right_x), arrow_y, cache_z_min - 0.18 * z_max))
                extra_labels_2d.append(
                    {
                        "pt3d": (note_anchor[0], note_anchor[1], note_anchor[2]),
                        "text": f"KV cache grows with time up to runtime max {int(kv_runtime_max_tokens)} tokens",
                        "fontsize": max(5.8, 0.80 * self.label_fontsize),
                        "rotation": 0.0,
                        "ha": "center",
                        "va": "center",
                        "color": "#4b5563",
                        "zorder": 1001,
                    }
                )

        if show_autoregressive_loop and block_geoms:
            chain_left = block_geoms[0][0]
            chain_right = block_geoms[-1][0] + block_geoms[-1][3]
            chain_span = max(1e-6, chain_right - chain_left)
            start_x = chain_right + 0.02 * chain_span
            right_x = chain_right + 0.12 * chain_span
            left_x = max(0.0, chain_left - 0.08 * chain_span)
            top_z = center_z + 0.92 * z_max
            end_x = max(0.0, last_slice_x0 + 0.18 * in_x)
            loop_pts = [
                (start_x, arrow_y, center_z),
                (right_x, arrow_y, center_z),
                (right_x, arrow_y, top_z),
                (left_x, arrow_y, top_z),
                (left_x, arrow_y, center_z),
                (end_x, arrow_y, center_z),
            ]
            _queue_polyline(
                loop_pts,
                color=self.color,
                lw=1.20,
                alpha=0.95,
                arrow_end=True,
                zorder=996,
            )
            if autoregressive_label:
                lbl_anchor = _rotate_xy((0.5 * (left_x + right_x), arrow_y, top_z))
                extra_labels_2d.append(
                    {
                        "pt3d": (lbl_anchor[0], lbl_anchor[1], lbl_anchor[2]),
                        "text": autoregressive_label,
                        "fontsize": max(5.6, 0.78 * self.label_fontsize),
                        "rotation": 0.0,
                        "ha": "center",
                        "va": "bottom",
                        "dy_fig": 0.003,
                        "color": self.color,
                        "zorder": 1001,
                    }
                )

        if self.show_kernel_overlay:
            prev_geom = (last_slice_x0, in_y0, in_z0, in_x, in_y, in_z)
            for idx, block in enumerate(blocks):
                if isinstance(block, ConvBlock):
                    _operator_overlay(
                        prev_geom,
                        block,
                        k_edge_a="#b91c1c",
                        k_fill_a="#ef4444",
                        k_edge_b="#b45309",
                        k_fill_b="#f59e0b",
                        stride_fill="#2a9d8f",
                    )
                elif isinstance(block, MaxPoolBlock):
                    _operator_overlay(
                        prev_geom,
                        block,
                        k_edge_a="#7c3aed",
                        k_fill_a="#a78bfa",
                        k_edge_b="#0369a1",
                        k_fill_b="#38bdf8",
                        stride_fill="#0f766e",
                    )
                prev_geom = block_geoms[idx]

        label_ref_z = z_max
        name_z = -0.24 * label_ref_z
        shape_z = -0.40 * label_ref_z

        in_ctr = _rotate_xy((0.5 * in_total_x, center_y, in_z0))
        input_name_anchor = _rotate_xy((0.0, in_y0 + 0.5 * in_y, center_z))
        labels_2d: list[dict] = [
            {
                "pt3d": (input_name_anchor[0], input_name_anchor[1], input_name_anchor[2]),
                "text": input_block.name,
                "fontsize": self.name_fontsize,
                "rotation": 0.0,
                "ha": "right",
                "dx_fig": self.input_name_dx_fig,
            },
            {
                "pt3d": (in_ctr[0], in_ctr[1], shape_z),
                "text": (input_size_text if input_size_text is not None else f"{in_h} x {in_w} x {input_block.channels}"),
                "fontsize": self.label_fontsize,
                "rotation": self.label_rotation,
                "dy_fig": self.size_label_dy_fig,
            },
        ]

        for idx, block in enumerate(blocks):
            bx0, by0, bz0, bx, _by, _bz = block_geoms[idx]
            ctr = _rotate_xy((bx0 + 0.5 * bx, center_y, bz0))
            if show_non_input_names:
                if isinstance(block, ConvBlock):
                    n = f"{block.name}\n{block.params_text()}"
                elif isinstance(block, MaxPoolBlock):
                    n = f"{block.name}\n{block.params_text()}"
                else:
                    n = block.legend_label()
                labels_2d.append(
                    {
                        "pt3d": (ctr[0], ctr[1], name_z),
                        "text": n,
                        "fontsize": self.name_fontsize,
                        "rotation": self.label_rotation,
                    }
                )
            if show_sizes:
                labels_2d.append(
                    {
                        "pt3d": (ctr[0], ctr[1], shape_z),
                        "text": _size_text(block),
                        "fontsize": self.label_fontsize,
                        "rotation": self.label_rotation,
                        "dy_fig": self.size_label_dy_fig,
                    }
                )

        for item in mhsa_qkv_labels:
            labels_2d.append(
                {
                    "pt3d": item["pt3d"],
                    "text": item["text"],
                    "fontsize": self.name_fontsize,
                    "rotation": 0.0,
                    "ha": "center",
                    "va": "center",
                    "dx_fig": item.get("dx_fig", 0.0),
                    "dy_fig": item.get("dy_fig", 0.0),
                    "zorder": 1003,
                }
            )
        labels_2d.extend(extra_labels_2d)
        labels_2d.extend(residual_labels_2d)

        if title:
            fig.suptitle(title, fontsize=16, fontweight="bold", y=0.965)
        if subtitle:
            fig.text(0.5, 0.925, subtitle, ha="center", va="center", fontsize=11, color="#4b5563")

        arrow_pts = [p for seg in arrows_3d for p in seg]
        x_vals = [p[0] for p in all_points] + [p[0] for p in arrow_pts] + [in_ctr[0]]
        y_vals = [p[1] for p in all_points] + [p[1] for p in arrow_pts] + [in_ctr[1]]
        z_vals = [p[2] for p in all_points] + [p[2] for p in arrow_pts]
        x_min, x_max = min(x_vals), max(x_vals)
        y_min, y_max = min(y_vals), max(y_vals)
        z_min, z_max = min(z_vals), max(z_vals)

        ref = max(y_max, z_max, 1e-6)
        x_span_raw = max(1e-6, x_max - x_min)
        y_span_raw = max(1e-6, y_max - y_min)
        z_span_raw = max(1e-6, z_max - z_min)
        # Keep generous margins to avoid near-plane clipping when zoom is active.
        # Symmetric x-margins to avoid clipping either end of the chain.
        pad_x_l = self.overview_x_pad_left_scale * x_span_raw
        pad_x_r = self.overview_x_pad_right_scale * x_span_raw
        pad_y = self.overview_y_pad_scale * y_span_raw
        label_pad = 0.18 * z_max
        ax.set_xlim(x_min - pad_x_l, x_max + pad_x_r)
        ax.set_ylim(y_min - pad_y, y_max + pad_y)
        ax.set_zlim(z_min - label_pad, z_max + 0.10 * z_span_raw)
        x_span = max(1e-6, (x_max - x_min) + pad_x_l + pad_x_r)
        y_span = max(1e-6, (y_max - y_min) + 2.0 * pad_y)
        z_span = max(1e-6, (z_max - z_min) + label_pad + 0.06 * z_span_raw)
        # Clamp extreme long-chain aspect so objects don't collapse visually.
        base_span = max(y_span, z_span, 1e-6)
        aspect_x = min(self.overview_aspect_cap, x_span / base_span)
        # Use true data ratios; forcing y/z floors shrinks horizontal occupancy.
        aspect_y = self.overview_y_aspect_scale * (y_span / base_span)
        aspect_z = z_span / base_span
        scene_points = all_points + arrow_pts
        self._autofit_zoom_to_bbox(
            fig,
            ax,
            (aspect_x, aspect_y, aspect_z),
            scene_points,
            initial_zoom=self.overview_zoom,
            target_bbox=(0.035, 0.965, 0.22, 0.84),
        )
        ax.set_axis_off()

        if show_legend:
            seen: set[str] = set()

            handles: list[mpatches.Patch] = []
            for block in blocks:
                key = _block_kind(block)
                if key in seen:
                    continue
                seen.add(key)
                if isinstance(block, ComputeBlock):
                    base_label = block.legend_label()
                    color = block.resolved_color()
                else:
                    base_label = BLOCK_TYPE_LABELS.get(key, key)
                    color = _block_color(block)
                label = base_label
                handles.append(mpatches.Patch(facecolor=color, edgecolor="#4b5563", label=label, alpha=0.95))
            if show_kv_cache:
                handles.append(
                    mpatches.Patch(
                        facecolor=BLOCK_TYPE_COLORS["kv_cache_k"],
                        edgecolor="#4b5563",
                        label="KV Cache",
                        alpha=0.95,
                    )
                )
            ax.legend(
                handles=handles,
                loc=legend_loc,
                bbox_to_anchor=legend_bbox_to_anchor,
                frameon=True,
                framealpha=0.9,
                fontsize=self.legend_fontsize,
                borderpad=0.35,
                labelspacing=0.3,
                handlelength=1.4,
                ncol=(max(1, int(legend_ncol)) if legend_ncol is not None else max(1, len(handles))),
                columnspacing=0.8,
                handletextpad=0.35,
            )

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Draw projected cubes first, then overlays, labels, and arrows.
        self._draw_cubes_2d(fig, ax, overview_cubes_2d)
        self._draw_quads_2d(fig, ax, overlay_quads)
        self._draw_paths_2d(fig, ax, overlay_paths)
        self._draw_texts_2d(fig, ax, labels_2d)
        for a_start, a_end in arrows_3d:
            self._draw_arrow_2d(fig, ax, a_start, a_end)
        if crop_to_content:
            fig.savefig(
                out,
                dpi=220,
                facecolor=fig.get_facecolor(),
                bbox_inches="tight",
                pad_inches=0.04,
            )
        else:
            fig.savefig(out, dpi=220, facecolor=fig.get_facecolor())
        plt.close(fig)
        return out.resolve()
