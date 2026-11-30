"""Collision-free labels for Plotly scatter charts.

Plotly puts every label in the same spot (e.g. "top center"), so crowded points
produce piles of overlapping text. `declutter_labels` fixes that: it tries 8
positions around each point, keeps the first one that does not hit another
label or another bubble, and hides a label only if no free spot exists
(the name is still shown on hover).
"""
import math

import numpy as np

# (plotly textposition, anchor on x, anchor on y); anchors say which way the text box extends
_POSITIONS = [
    ("top center", 0, 1),
    ("bottom center", 0, -1),
    ("middle right", 1, 0),
    ("middle left", -1, 0),
    ("top right", 1, 1),
    ("top left", -1, 1),
    ("bottom right", 1, -1),
    ("bottom left", -1, -1),
]


def _box(px, py, r, lw, lh, ax, ay, gap=2.0):
    """Label box (x0, y0, x1, y1) in pixels for a point at (px, py) with marker radius r."""
    d = r + gap
    if ax == 0:
        x0, x1 = px - lw / 2, px + lw / 2
    elif ax > 0:
        x0, x1 = px + d * (0.7 if ay else 1.0), px + d * (0.7 if ay else 1.0) + lw
    else:
        x1 = px - d * (0.7 if ay else 1.0)
        x0 = x1 - lw
    if ay == 0:
        y0, y1 = py - lh / 2, py + lh / 2
    elif ay > 0:
        y0 = py + d * (0.7 if ax else 1.0)
        y1 = y0 + lh
    else:
        y1 = py - d * (0.7 if ax else 1.0)
        y0 = y1 - lh
    return x0, y0, x1, y1


def _hit(a, b, pad=1.5):
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _hit_circle(box, cx, cy, r):
    nx = min(max(cx, box[0]), box[2])
    ny = min(max(cy, box[1]), box[3])
    return (nx - cx) ** 2 + (ny - cy) ** 2 < (r + 1) ** 2


def place_labels(x, y, labels, sizes=None, priority=None, plot_w=420, plot_h=320,
                 x_range=None, y_range=None, size_max=18, font_px=11, max_labels=None):
    """Return (positions, visible): a plotly textposition per point and whether to show its label.

    All inputs are 1-D sequences of equal length. Points with an empty label are only
    treated as obstacles. `priority` (higher = placed first) defaults to `sizes`.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    labels = ["" if l is None else str(l) for l in labels]
    sizes = np.ones(n) if sizes is None else np.nan_to_num(np.asarray(sizes, dtype=float))
    prio = sizes if priority is None else np.nan_to_num(np.asarray(priority, dtype=float))

    x0, x1 = x_range if x_range else (np.nanmin(x), np.nanmax(x))
    y0, y1 = y_range if y_range else (np.nanmin(y), np.nanmax(y))
    sx = plot_w / ((x1 - x0) or 1.0)
    sy = plot_h / ((y1 - y0) or 1.0)
    px = (x - x0) * sx
    py = (y - y0) * sy

    smax = sizes.max() if sizes.size and sizes.max() > 0 else 1.0
    if np.allclose(sizes, 1.0):
        rad = np.full(n, 4.0)
    else:
        rad = np.maximum(2.5, 0.5 * size_max * np.sqrt(np.clip(sizes, 0, None) / smax))

    positions = ["top center"] * n
    visible = np.zeros(n, dtype=bool)
    placed = []
    count = 0
    for i in np.argsort(-prio, kind="stable"):
        if not labels[i] or not np.isfinite(px[i]) or not np.isfinite(py[i]):
            continue
        if max_labels is not None and count >= max_labels:
            break
        lw = 6.2 * len(labels[i]) + 4
        lh = font_px + 4
        for name, ax, ay in _POSITIONS:
            b = _box(px[i], py[i], rad[i], lw, lh, ax, ay)
            if b[0] < 0 or b[1] < 0 or b[2] > plot_w or b[3] > plot_h:
                continue
            if any(_hit(b, q) for q in placed):
                continue
            if any(_hit_circle(b, px[j], py[j], rad[j]) for j in range(n)
                   if j != i and np.isfinite(px[j]) and np.isfinite(py[j])):
                continue
            positions[i] = name
            visible[i] = True
            placed.append(b)
            count += 1
            break
    return positions, visible


def padded_range(values, frac=0.08, lo=None, hi=None):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    a, b = float(v.min()), float(v.max())
    span = (b - a) or 1.0
    a, b = a - span * frac, b + span * frac
    if lo is not None:
        a = max(a, lo) if a < lo else a
    if hi is not None:
        b = min(b, hi)
    return a, b


def declutter_labels(fig, df, x, y, label, size=None, priority=None, plot_w=420, plot_h=320,
                     size_max=18, font_px=11, max_labels=None, x_range=None, y_range=None,
                     color="#343a40"):
    """Replace a scatter's built-in text with collision-free labels (call right after px.scatter).

    `df` must hold the rows plotted (columns named by x, y, label, size). The figure's axis
    ranges are fixed to padded data ranges so labels never get clipped at the edges.
    """
    import plotly.graph_objects as go

    d = df.reset_index(drop=True)
    xr = x_range or padded_range(d[x])
    yr = y_range or padded_range(d[y])
    pos, vis = place_labels(d[x], d[y], d[label], sizes=None if size is None else d[size],
                            priority=None if priority is None else d[priority],
                            plot_w=plot_w, plot_h=plot_h, x_range=xr, y_range=yr,
                            size_max=size_max, font_px=font_px, max_labels=max_labels)
    # drop the built-in (overlapping) text from the traces that exist right now
    fig.update_traces(mode="markers", text=None, selector=dict(type="scatter"))
    vis = np.asarray(vis)
    fig.add_trace(go.Scatter(
        x=d.loc[vis, x], y=d.loc[vis, y], mode="text", text=d.loc[vis, label].astype(str),
        textposition=[p for p, v in zip(pos, vis) if v], textfont=dict(size=font_px, color=color),
        showlegend=False, hoverinfo="skip"))
    fig.update_xaxes(range=list(xr))
    fig.update_yaxes(range=list(yr))
    return fig
