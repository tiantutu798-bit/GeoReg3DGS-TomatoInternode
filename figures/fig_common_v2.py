"""Shared COMPAG V2 publication plotting engine (pure English, pure black text, zero colored text boxes).

Design contract:
- Target journal: Computers and Electronics in Agriculture (Elsevier, COMPAG)
- Standard full double-column width: 7.48 in (190 mm); printed text >= 5.5 pt (glyph floor >= 5.0 pt)
- Typography: Arial / Helvetica sans-serif, STIX sans mathtext, 100% pure black (#000000) text/axes/ticks
- Zero colored text backgrounds, zero pill badges, zero descriptive prose sentences inside figures
- Closed 4-sided thin black axis spines (#000000, lw=0.75) for statistical panels
- Native editable PDF (Type 42) + SVG (svg.fonttype='none') + high-resolution 400 dpi PNG
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "实验阶段文件夹/实验"
FIG_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(FIG_ROOT / "_shared_refs/mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch, Circle, Polygon, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion

# =============================================================================
# 1. Global COMPAG V2 typography & hard publication defaults
# =============================================================================
BLACK = "#000000"

# Colorblind-safe, print-crisp scientific palette (applied ONLY to data marks, NEVER to text/boxes)
C_MAIN   = "#1B4F72"  # Primary method: GeoReg-3DGS (B2), ITA-Full/Leaf, T3, PCC
C_BASE   = "#8C96A0"  # Geometric baseline: OpenMVS (B1), T0, neutral reference
C_LIGHT  = "#D5DCE2"  # Light neutral fill (paired with black edge)
C_ORANGE = "#D55E00"  # 2DGS / local slip / warning / B1 tolerance curve
C_GREEN  = "#008B68"  # Pass / correct match / common visible interval / mode A
C_RED    = "#C62828"  # Error / failure / mismatch / zoom-in box / tolerance bound
C_PURPLE = "#6A4C93"  # TreeQSM / secondary baseline / L5 stage
C_GOLD   = "#C88A00"  # Amber: buffer views / L4 stage / mode B
C_TEAL   = "#2B8C9E"  # Raw-3DGS / secondary metric
C_SKY    = "#6BA3C8"  # Soft blue for secondary bars/series

# Consistent plant colors (for data marks only)
PLANT_COLORS = {"CH": C_MAIN, "BBH": C_ORANGE, "BFS": C_GREEN}

COMPAG_WIDTH = 7.48  # 190 mm full double-column Elsevier width


def apply_compag_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        # All text & spines strictly pure black
        "text.color": BLACK,
        "axes.labelcolor": BLACK,
        "axes.edgecolor": BLACK,
        "axes.titlecolor": BLACK,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "axes.linewidth": 0.72,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": False,
        "ytick.right": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.grid": False,
        "grid.color": "#E2E2E2",
        "grid.linewidth": 0.45,
        "grid.linestyle": "--",
        "legend.frameon": False,
        "legend.fontsize": 6.2,
        "legend.handlelength": 1.3,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 0.8,
        "font.size": 6.8,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.2,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
    })


apply_compag_style()


# =============================================================================
# 2. Layout & styling helpers (strictly pure black, zero colored backgrounds)
# =============================================================================
def style_ax(ax, grid_y=False, grid_x=False, top=True, right=True, tick_dir="in"):
    """Apply crisp COMPAG closed-box pure black axis styling."""
    for side, vis in [("top", top), ("right", right), ("left", True), ("bottom", True)]:
        ax.spines[side].set_visible(vis)
        ax.spines[side].set_color(BLACK)
        ax.spines[side].set_linewidth(0.72)
    ax.tick_params(axis="both", which="both", colors=BLACK, direction=tick_dir,
                   length=2.6, width=0.65, pad=2.2)
    if grid_y:
        ax.yaxis.grid(True, color="#E4E4E4", linestyle="--", linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)
    if grid_x:
        ax.xaxis.grid(True, color="#E4E4E4", linestyle="--", linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)
    return ax


def panel_label(fig, x_in, y_in, label, W, H, fontsize=8.8, ha="left", va="top"):
    """Place a crisp bold pure-black panel tag like '(a)' in figure inch coordinates (top-down y)."""
    fig.text(
        x_in / W, 1.0 - y_in / H, label,
        fontsize=fontsize, fontweight="bold", color=BLACK,
        ha=ha, va=va, zorder=30,
    )


def add_ax_in(fig, x, y, w, h, W, H):
    """Create axes using top-down inch coordinates (x, y, w, h) on a (W, H) figure."""
    return fig.add_axes([x / W, 1.0 - (y + h) / H, w / W, h / H])


def add_scale_bar(ax, length, label, loc="lower right", pad_x=0.05, pad_y=0.06,
                  lw=1.5, fontsize=5.8, text_offset_frac=0.035):
    """Draw a pure-black calibrated physical scale bar with pure-black text (no background box)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx = x1 - x0
    dy = y1 - y0
    if "right" in loc:
        bx1 = x1 - pad_x * dx
        bx0 = bx1 - length
    else:
        bx0 = x0 + pad_x * dx
        bx1 = bx0 + length
    if "lower" in loc:
        by = y0 + pad_y * dy
        ty = by + text_offset_frac * abs(dy)
        va = "bottom"
    else:
        by = y1 - pad_y * dy
        ty = by - text_offset_frac * abs(dy)
        va = "top"
    ax.plot([bx0, bx1], [by, by], color=BLACK, lw=lw, solid_capstyle="butt", zorder=20)
    ax.text((bx0 + bx1) * 0.5, ty, label, color=BLACK, fontsize=fontsize,
            ha="center", va=va, zorder=20)


def draw_zoom_link(fig, ax_src, rect_xywh, ax_dst, color=C_RED, lw=0.95,
                   src_corners=("upper right", "lower right"),
                   dst_corners=("upper left", "lower left"), ls="--"):
    """Draw COMPAG red dashed zoom rectangle on ax_src, dashed red frame on ax_dst, and connectors."""
    rx, ry, rw, rh = rect_xywh
    ax_src.add_patch(Rectangle((rx, ry), rw, rh, fill=False, edgecolor=color,
                               linewidth=lw, linestyle=ls, zorder=15))
    for side in ("top", "right", "bottom", "left"):
        ax_dst.spines[side].set_visible(True)
        ax_dst.spines[side].set_color(color)
        ax_dst.spines[side].set_linewidth(lw)
        ax_dst.spines[side].set_linestyle(ls)
    ax_dst.set_xticks([])
    ax_dst.set_yticks([])

    def corner_pt(x, y, w, h, name):
        cx = x + w if "right" in name else x
        cy = y + h if "upper" in name else y
        return (cx, cy)

    dx0, dx1 = ax_dst.get_xlim()
    dy0, dy1 = ax_dst.get_ylim()
    for sc, dc in zip(src_corners, dst_corners):
        p_src = corner_pt(rx, ry, rw, rh, sc)
        p_dst = corner_pt(dx0, dy0, dx1 - dx0, dy1 - dy0, dc)
        con = ConnectionPatch(
            xyA=p_src, coordsA=ax_src.transData,
            xyB=p_dst, coordsB=ax_dst.transData,
            color=color, linewidth=lw * 0.85, linestyle=ls, zorder=16
        )
        fig.add_artist(con)


# =============================================================================
# 3. Data loaders (100% real project data)
# =============================================================================
def read_ply_xyzrgb(path: Path):
    with Path(path).open("rb") as f:
        n_verts = 0
        while True:
            ln = f.readline().decode("ascii", errors="ignore").strip()
            if ln.startswith("element vertex"):
                n_verts = int(ln.split()[-1])
            if ln == "end_header":
                break
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                       ("r", "u1"), ("g", "u1"), ("b", "u1")])
        arr = np.frombuffer(f.read(n_verts * dt.itemsize), dtype=dt)
    xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
    rgb = np.column_stack([arr["r"], arr["g"], arr["b"]]) / 255.0
    return xyz, rgb


def project_3d(xyz, center=None, az_deg=210.0, el_deg=12.0):
    if center is None:
        center = np.median(xyz, axis=0)
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    p = xyz - center
    ca, sa = np.cos(az), np.sin(az)
    x1 = ca * p[:, 0] - sa * p[:, 1]
    y1 = sa * p[:, 0] + ca * p[:, 1]
    z1 = p[:, 2]
    ce, se = np.cos(el), np.sin(el)
    u = x1
    v = ce * z1 - se * y1
    depth = se * z1 + ce * y1
    return u, v, depth


def clean_plant_cloud(xyz, rgb, stem_xy=(26.0, 52.0)):
    r_xy = np.hypot(xyz[:, 0] - stem_xy[0], xyz[:, 1] - stem_xy[1])
    greenish = rgb[:, 1] - 0.5 * (rgb[:, 0] + rgb[:, 2])
    near_core = r_xy < 68.0
    is_board_rim_speck = (r_xy > 42.0) & (xyz[:, 2] < 38.0) & (greenish < 0.03)
    is_low_pot = (xyz[:, 2] < 2.2) & (r_xy > 12.0)
    keep = near_core & (~is_board_rim_speck) & (~is_low_pot) & (xyz[:, 2] > -0.5) & (xyz[:, 2] < 125.0)
    return xyz[keep], rgb[keep]


def load_crop_rgb(path: Path, box_frac):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    box = (int(w * box_frac[0]), int(h * box_frac[1]), int(w * box_frac[2]), int(h * box_frac[3]))
    return np.asarray(im.crop(box))


def load_masked_cutout(rgb_path: Path, mask_path: Path, box_frac, edge_color=(0.11, 0.31, 0.45)):
    im = Image.open(rgb_path).convert("RGB")
    mk = Image.open(mask_path).convert("L")
    if mk.size != im.size:
        mk = mk.resize(im.size, Image.NEAREST)
    w, h = im.size
    box = (int(w * box_frac[0]), int(h * box_frac[1]), int(w * box_frac[2]), int(h * box_frac[3]))
    rgb = np.asarray(im.crop(box)).astype(np.float32) / 255.0
    m = (np.asarray(mk.crop(box)) > 127)
    gray = rgb.mean(axis=2, keepdims=True)
    bg = 0.84 + 0.14 * gray
    out = np.where(m[:, :, None], rgb, bg)
    edge = binary_dilation(m, iterations=2) ^ binary_erosion(m, iterations=1)
    out[edge] = np.array(edge_color)
    return np.clip(out, 0, 1)


def render_point_cloud(ax, u, v, depth, rgb, s=0.8, alpha=0.92, max_pts=None, seed=42):
    """Render depth-sorted rasterized 3D point cloud cleanly onto ax."""
    n = len(u)
    if max_pts is not None and n > max_pts:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_pts, replace=False)
        u, v, depth, rgb = u[idx], v[idx], depth[idx], rgb[idx]
    order = np.argsort(depth)
    ax.scatter(u[order], v[order], c=rgb[order], s=s, linewidths=0,
               alpha=alpha, rasterized=True, zorder=2)
    ax.set_aspect("equal", adjustable="box")


# =============================================================================
# 4. Safe publication export (PNG 400 dpi + PDF Type42 + native editable SVG)
# =============================================================================
def save_v2(fig, out_dir: Path, stem: str, dpi=400, pad_inches=0.04):
    """Export publication-ready PNG, PDF (Type 42), and editable SVG."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = dict(facecolor="#FFFFFF", bbox_inches="tight", pad_inches=pad_inches)
    paths = {}
    for ext in ("png", "pdf", "svg"):
        p = out_dir / f"{stem}.{ext}"
        if ext == "png":
            fig.savefig(p, dpi=dpi, **opts)
        else:
            fig.savefig(p, **opts)
        paths[ext] = p
    plt.close(fig)
    return paths
