"""
scipy.optimize (dual_annealing / basinhopping) でベンチマーク関数を評価し、
探索経路を 3D 曲面に重ねて可視化する。
"""

import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import dual_annealing, basinhopping, minimize

from benchmarks import BENCHMARKS, f_ard, f_se_grid, ARD_BOUNDS, ARD_TRUE_OPT, ARD_FORMULA

np.random.seed(0)
OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")

COLORBAR = dict(
    title=dict(text="neg. log density<br>(clipped)", side="right"),
    len=0.85,
    y=0.5,
    yanchor="middle",
    thickness=14,
    x=1.02,
    xanchor="left",
)


def _uv_sphere_mesh(center, radii, nu=14, nv=10):
    """データ座標系での楕円体メッシュ (シーンの軸スケール差を補正して球に見せる)。"""
    cx, cy, cz = center
    rx, ry, rz = radii
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    v = np.linspace(0, np.pi, nv)
    uu, vv = np.meshgrid(u, v)
    x = (cx + rx * np.sin(vv) * np.cos(uu)).ravel()
    y = (cy + ry * np.sin(vv) * np.sin(uu)).ravel()
    z = (cz + rz * np.cos(vv)).ravel()
    i, j, k = [], [], []
    for iv in range(nv - 1):
        for iu in range(nu):
            a = iv * nu + iu
            b = iv * nu + (iu + 1) % nu
            c = (iv + 1) * nu + iu
            d = (iv + 1) * nu + (iu + 1) % nu
            i.extend([a, a])
            j.extend([b, c])
            k.extend([d, d])
    return x, y, z, i, j, k


def _pyramid_mesh(center, radii):
    """開始点用の三角錐 (2Dの△に対応する立体)。"""
    cx, cy, cz = center
    rx, ry, rz = radii
    # 頂点 + 底面3点
    verts = np.array([
        [cx, cy, cz + rz],
        [cx + rx, cy, cz - rz * 0.6],
        [cx - 0.5 * rx, cy + 0.866 * ry, cz - rz * 0.6],
        [cx - 0.5 * rx, cy - 0.866 * ry, cz - rz * 0.6],
    ])
    faces = [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)]
    i, j, k = zip(*faces)
    return verts[:, 0], verts[:, 1], verts[:, 2], list(i), list(j), list(k)


def _octahedron_mesh(center, radii):
    """真の最適解用の八面体。"""
    cx, cy, cz = center
    rx, ry, rz = radii
    verts = np.array([
        [cx + rx, cy, cz],
        [cx - rx, cy, cz],
        [cx, cy + ry, cz],
        [cx, cy - ry, cz],
        [cx, cy, cz + rz],
        [cx, cy, cz - rz],
    ])
    faces = [
        (4, 0, 2), (4, 2, 1), (4, 1, 3), (4, 3, 0),
        (5, 2, 0), (5, 1, 2), (5, 3, 1), (5, 0, 3),
    ]
    i, j, k = zip(*faces)
    return verts[:, 0], verts[:, 1], verts[:, 2], list(i), list(j), list(k)


def _marker_radii(x_span, y_span, z_span, frac=0.012, aspect_z=1.0):
    """画面上でほぼ球に見えるよう、シーンの aspect を考慮して半径を決める。"""
    return (frac * x_span, frac * y_span, frac * z_span / max(aspect_z, 1e-6))


def _add_mesh3d_marker(fig, kind, center, radii, color, legendgroup, row, col,
                       name=None, showlegend=False, opacity=0.95, visible=True):
    if kind == "start":
        x, y, z, i, j, k = _pyramid_mesh(center, radii)
    elif kind == "opt":
        x, y, z, i, j, k = _octahedron_mesh(center, radii)
    else:  # end
        x, y, z, i, j, k = _uv_sphere_mesh(center, radii)
    fig.add_trace(go.Mesh3d(
        x=x, y=y, z=z, i=i, j=j, k=k,
        color=color,
        opacity=opacity,
        flatshading=False,
        lighting=dict(ambient=0.45, diffuse=0.8, specular=0.4, roughness=0.4),
        lightposition=dict(x=100, y=200, z=300),
        name=name or kind,
        legendgroup=legendgroup,
        showlegend=showlegend,
        visible=visible,
        hoverinfo="skip",
    ), row=row, col=col)


def _add_marker_shape_legend(fig, center, radii, row, col):
    """開始=三角錐 / 終了=球 を凡例に出す (描画は legendonly)。"""
    _add_mesh3d_marker(
        fig, "start", center, radii, "dimgray", "marker_start", row, col,
        name="start of local-search segment (pyramid)", showlegend=True,
        visible="legendonly",
    )
    _add_mesh3d_marker(
        fig, "end", center, radii, "dimgray", "marker_end", row, col,
        name="end of local-search segment (sphere)", showlegend=True,
        visible="legendonly",
    )


def _domain_scale(bounds):
    spans = np.array([hi - lo for lo, hi in bounds], dtype=float)
    return float(np.linalg.norm(spans))


def break_teleports(path, bounds, jump_frac=0.1):
    """SA/盆地間の大きな飛躍で線を切り、局所探索だけ連続軌跡として描く。"""
    path = np.asarray(path, dtype=float)
    if len(path) == 0:
        return path
    thresh = jump_frac * _domain_scale(bounds)
    out = [path[0]]
    for i in range(1, len(path)):
        if np.linalg.norm(path[i] - path[i - 1]) > thresh:
            out.append(np.full(path.shape[1], np.nan))
        out.append(path[i])
    return np.asarray(out, dtype=float)


def _finite_points(path):
    path = np.asarray(path, dtype=float)
    mask = np.isfinite(path).all(axis=1)
    return path[mask]


def _coords_with_breaks(path, cols=(0, 1)):
    """Plotly の線切断用に NaN を None へ変換した座標列を返す。"""
    series = [[] for _ in cols]
    for p in path:
        if np.isfinite(p).all():
            for s, c in zip(series, cols):
                s.append(float(p[c]))
        else:
            for s in series:
                s.append(None)
    return series


def run_dual_annealing(func, bounds, x0):
    """局所最小化の各反復を記録し、盆地間ジャンプは描画時に切断する。"""
    path = [np.asarray(x0, dtype=float)]

    def local_cb(xk):
        path.append(np.asarray(xk, dtype=float))

    res = dual_annealing(
        func, bounds=bounds, x0=x0, seed=0, maxiter=300,
        minimizer_kwargs=dict(
            method="Nelder-Mead", bounds=bounds, callback=local_cb,
        ),
    )
    return res, break_teleports(path, bounds)


def run_basinhopping(func, bounds, x0):
    path = [np.asarray(x0, dtype=float)]

    def local_cb(xk):
        path.append(np.asarray(xk, dtype=float))

    res = basinhopping(
        func, x0, niter=150, seed=0, stepsize=0.6,
        minimizer_kwargs=dict(
            method="Nelder-Mead", bounds=bounds, callback=local_cb,
        ),
    )
    return res, break_teleports(path, bounds)


def run_nelder_mead_multistart(func, bounds, n_starts=8):
    """局所探索のみの手法として、複数初期点からのNelder-Meadも比較対象に加える。"""
    rng = np.random.default_rng(1)
    best = None
    all_paths = []
    for _ in range(n_starts):
        x0 = np.array([rng.uniform(lo, hi) for lo, hi in bounds])
        path = [x0]

        def cb(xk):
            path.append(np.array(xk, dtype=float))

        res = minimize(func, x0, method="Nelder-Mead", bounds=bounds, callback=cb)
        all_paths.append(np.array(path))
        if best is None or res.fun < best.fun:
            best = res
    return best, all_paths


def _path_z(func, path, z_clip):
    z = np.full(len(path), np.nan, dtype=float)
    for i, p in enumerate(path):
        if np.isfinite(p).all():
            z[i] = min(float(func(p)), z_clip)
    return z


def _z_with_breaks(z):
    return [None if not np.isfinite(v) else float(v) for v in z]


def split_path_segments(path, z=None):
    """NaN 区切りでセグメントに分割する。"""
    path = np.asarray(path, dtype=float)
    z = None if z is None else np.asarray(z, dtype=float)
    segs, zsegs = [], []
    cur, curz = [], []
    for i, p in enumerate(path):
        if np.isfinite(p).all():
            cur.append(p)
            if z is not None:
                curz.append(z[i])
        else:
            if cur:
                segs.append(np.asarray(cur, dtype=float))
                if z is not None:
                    zsegs.append(np.asarray(curz, dtype=float))
            cur, curz = [], []
    if cur:
        segs.append(np.asarray(cur, dtype=float))
        if z is not None:
            zsegs.append(np.asarray(curz, dtype=float))
    return (segs, zsegs) if z is not None else segs


def thin_points(pts, zvals=None, max_points=30):
    """セグメント内の点を間引く (先頭・末尾は必ず残す)。"""
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    if n <= max_points:
        return (pts, zvals) if zvals is not None else pts
    idx = np.unique(np.linspace(0, n - 1, max_points, dtype=int))
    pts_t = pts[idx]
    if zvals is None:
        return pts_t
    return pts_t, np.asarray(zvals, dtype=float)[idx]


def _add_path_3d(fig, path, z, color, name, legendgroup, row, col,
                 radii, showlegend=False, width=4, opacity=0.9, max_points=30):
    segs, zsegs = split_path_segments(path, z)
    if not segs:
        return

    first_line = True
    for seg, zseg in zip(segs, zsegs):
        if len(seg) == 0:
            continue
        seg, zseg = thin_points(seg, zseg, max_points=max_points)
        fig.add_trace(go.Scatter3d(
            x=seg[:, 0], y=seg[:, 1], z=zseg,
            mode="lines",
            line=dict(color=color, width=width),
            opacity=opacity,
            name=name,
            legendgroup=legendgroup,
            showlegend=showlegend and first_line,
            hovertemplate=f"{name}<br>x=%{{x:.3f}}<br>y=%{{y:.3f}}<br>z=%{{z:.3f}}<extra></extra>",
        ), row=row, col=col)
        first_line = False
        # 各セグメントの開始・終了マーカー
        _add_mesh3d_marker(
            fig, "start",
            (seg[0, 0], seg[0, 1], float(zseg[0])),
            radii, color, legendgroup, row, col,
        )
        _add_mesh3d_marker(
            fig, "end",
            (seg[-1, 0], seg[-1, 1], float(zseg[-1])),
            radii, color, legendgroup, row, col,
        )


def _add_param_path_3d(fig, path, color, name, legendgroup, row, col,
                       radii, showlegend=False, width=4, opacity=0.9, max_points=30):
    """(u, v, w) パラメータ空間上の経路。"""
    segs = split_path_segments(path)
    if not segs:
        return

    first_line = True
    for seg in segs:
        if len(seg) == 0:
            continue
        seg = thin_points(seg, max_points=max_points)
        fig.add_trace(go.Scatter3d(
            x=seg[:, 0], y=seg[:, 1], z=seg[:, 2],
            mode="lines",
            line=dict(color=color, width=width),
            opacity=opacity,
            name=name,
            legendgroup=legendgroup,
            showlegend=showlegend and first_line,
            hovertemplate=(
                f"{name}<br>u=%{{x:.3f}}<br>v=%{{y:.3f}}<br>w=%{{z:.3f}}<extra></extra>"
            ),
        ), row=row, col=col)
        first_line = False
        _add_mesh3d_marker(
            fig, "start",
            (seg[0, 0], seg[0, 1], seg[0, 2]),
            radii, color, legendgroup, row, col,
        )
        _add_mesh3d_marker(
            fig, "end",
            (seg[-1, 0], seg[-1, 1], seg[-1, 2]),
            radii, color, legendgroup, row, col,
        )


def plot_benchmark(name, spec):
    func = spec["func"]
    grid_func = spec["grid"]
    bounds = spec["bounds"]
    true_opt = spec["true_opt"]
    xlabel, ylabel = spec["labels"]

    u = np.linspace(bounds[0][0], bounds[0][1], 250)
    v = np.linspace(bounds[1][0], bounds[1][1], 250)
    U, V = np.meshgrid(u, v)
    Z = grid_func(U, V)
    vmin = float(Z.min())
    z_clip = vmin + 8
    Z_clipped = np.minimum(Z, z_clip)

    x0_shared = np.array([np.mean(b) for b in bounds])
    da_res, da_path = run_dual_annealing(func, bounds, x0_shared)
    bh_res, bh_path = run_basinhopping(func, bounds, x0_shared)
    nm_res, nm_paths = run_nelder_mead_multistart(func, bounds)

    x_span = bounds[0][1] - bounds[0][0]
    y_span = bounds[1][1] - bounds[1][0]
    z_span = float(Z_clipped.max() - Z_clipped.min()) or 1.0
    radii = _marker_radii(x_span, y_span, z_span, aspect_z=0.55)

    fig = make_subplots(
        rows=1, cols=1,
        specs=[[{"type": "scene"}]],
    )

    fig.add_trace(go.Surface(
        x=u, y=v, z=Z_clipped,
        colorscale="Viridis",
        cmin=float(Z_clipped.min()),
        cmax=float(Z_clipped.max()),
        opacity=0.95,
        colorbar=COLORBAR,
        contours=dict(
            z=dict(show=True, usecolormap=True, project_z=False, width=1),
        ),
        hovertemplate=(
            f"{xlabel}=%{{x:.3f}}<br>{ylabel}=%{{y:.3f}}"
            "<br>z=%{z:.3f}<extra></extra>"
        ),
        name="surface",
        showlegend=False,
    ), row=1, col=1)

    for i, p in enumerate(nm_paths):
        _add_path_3d(
            fig, p, _path_z(func, p, z_clip), color="white",
            name="Nelder-Mead path (x8 restarts)", legendgroup="nm",
            row=1, col=1, radii=radii, showlegend=(i == 0), width=2, opacity=0.35,
            max_points=25,
        )

    if len(_finite_points(bh_path)) > 1:
        _add_path_3d(
            fig, bh_path, _path_z(func, bh_path, z_clip), color="orange",
            name="basinhopping path (SA+MH proxy)", legendgroup="bh",
            row=1, col=1, radii=radii, showlegend=True, width=5, opacity=0.95,
            max_points=20,
        )

    if len(_finite_points(da_path)) > 1:
        _add_path_3d(
            fig, da_path, _path_z(func, da_path, z_clip), color="red",
            name="dual_annealing path", legendgroup="da",
            row=1, col=1, radii=radii, showlegend=True, width=4, opacity=0.85,
            max_points=25,
        )

    z_opt = float(min(func(true_opt), z_clip))
    _add_marker_shape_legend(fig, (true_opt[0], true_opt[1], z_opt), radii, 1, 1)
    _add_mesh3d_marker(
        fig, "opt", (true_opt[0], true_opt[1], z_opt),
        radii, "cyan", "opt", 1, 1,
        name="true optimum (octahedron)", showlegend=True,
    )

    fig.update_scenes(
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        zaxis_title="neg. log density",
        aspectmode="manual",
        aspectratio=dict(x=1, y=1, z=0.55),
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.1)),
        row=1, col=1,
    )
    fig.update_layout(
        title=dict(
            text=f"benchmark: {name} (3D)<br>{spec['formula']}",
            x=0.5, xanchor="center",
        ),
        legend=dict(
            orientation="h",
            yanchor="top", y=-0.08,
            xanchor="center", x=0.5,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="rgba(0,0,0,0.15)",
            borderwidth=1,
        ),
        width=900,
        height=750,
        margin=dict(l=0, r=80, t=100, b=80),
    )

    out_path = os.path.join(OUT_DIR, f"benchmark_{name}.html")
    fig.write_html(out_path, include_plotlyjs=True, include_mathjax="cdn")

    dist_da = np.linalg.norm(da_res.x - true_opt)
    dist_bh = np.linalg.norm(bh_res.x - true_opt)
    dist_nm = np.linalg.norm(nm_res.x - true_opt)

    print(f"\n=== {name} ===")
    print(f"true optimum      : x={true_opt}, f={func(true_opt):.4f}")
    print(f"dual_annealing    : x={da_res.x}, f={da_res.fun:.4f}, "
          f"dist={dist_da:.4f}, nfev={da_res.nfev}")
    print(f"basinhopping      : x={bh_res.x}, f={bh_res.fun:.4f}, "
          f"dist={dist_bh:.4f}, nfev={bh_res.nfev}")
    print(f"Nelder-Mead(x8)   : x={nm_res.x}, f={nm_res.fun:.4f}, "
          f"dist={dist_nm:.4f} (best of 8 restarts)")
    print(f"saved             : {out_path}")

    return out_path


def plot_ard():
    """3変数 ARD: w=0 断面の 3D 曲面 + (u,v,w) パラメータ空間の経路。"""
    bounds = ARD_BOUNDS
    true_opt = ARD_TRUE_OPT
    w_slice = float(true_opt[2])
    xlabel, ylabel = "log10(lengthscale)", "log10(noise)"
    wlabel = "log10(irrelevant lengthscale)"

    u = np.linspace(bounds[0][0], bounds[0][1], 250)
    v = np.linspace(bounds[1][0], bounds[1][1], 250)
    U, V = np.meshgrid(u, v)
    Z = f_se_grid(U, V) + 3.0 * (1.0 - np.exp(-(w_slice ** 2) / 2))
    vmin = float(Z.min())
    z_clip = vmin + 8
    Z_clipped = np.minimum(Z, z_clip)

    x0 = np.array([np.mean(b) for b in bounds])
    da_res, da_path = run_dual_annealing(f_ard, bounds, x0)
    bh_res, bh_path = run_basinhopping(f_ard, bounds, x0)
    nm_res, nm_paths = run_nelder_mead_multistart(f_ard, bounds)

    x_span = bounds[0][1] - bounds[0][0]
    y_span = bounds[1][1] - bounds[1][0]
    z_span = float(Z_clipped.max() - Z_clipped.min()) or 1.0
    w_span = bounds[2][1] - bounds[2][0]
    radii_surf = _marker_radii(x_span, y_span, z_span, aspect_z=0.55)
    radii_param = _marker_radii(x_span, y_span, w_span, aspect_z=1.0)

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            f"f(u,v) surface (w={w_slice:g})",
            "paths in (u, v, w) space",
        ),
        horizontal_spacing=0.06,
    )

    fig.add_trace(go.Surface(
        x=u, y=v, z=Z_clipped,
        colorscale="Viridis",
        cmin=float(Z_clipped.min()),
        cmax=float(Z_clipped.max()),
        opacity=0.95,
        colorbar=COLORBAR,
        contours=dict(
            z=dict(show=True, usecolormap=True, project_z=False, width=1),
        ),
        hovertemplate=(
            f"{xlabel}=%{{x:.3f}}<br>{ylabel}=%{{y:.3f}}"
            "<br>z=%{z:.3f}<extra></extra>"
        ),
        name="surface",
        showlegend=False,
    ), row=1, col=1)

    uu = np.linspace(bounds[0][0], bounds[0][1], 2)
    vv = np.linspace(bounds[1][0], bounds[1][1], 2)
    UU, VV = np.meshgrid(uu, vv)
    WW = np.full_like(UU, w_slice)
    fig.add_trace(go.Surface(
        x=UU, y=VV, z=WW,
        colorscale=[[0, "rgba(180,180,180,0.25)"], [1, "rgba(180,180,180,0.25)"]],
        showscale=False,
        opacity=0.35,
        name="w = true",
        hoverinfo="skip",
        showlegend=False,
    ), row=1, col=2)

    for i, p in enumerate(nm_paths):
        _add_path_3d(
            fig, p, _path_z(f_ard, p, z_clip), color="white",
            name="Nelder-Mead path (x8 restarts)", legendgroup="nm",
            row=1, col=1, radii=radii_surf, showlegend=(i == 0),
            width=2, opacity=0.35, max_points=25,
        )
        _add_param_path_3d(
            fig, p, color="white", name="Nelder-Mead path (x8 restarts)",
            legendgroup="nm", row=1, col=2, radii=radii_param,
            showlegend=False, width=2, opacity=0.35, max_points=25,
        )

    if len(_finite_points(bh_path)) > 1:
        _add_path_3d(
            fig, bh_path, _path_z(f_ard, bh_path, z_clip), color="orange",
            name="basinhopping path (SA+MH proxy)", legendgroup="bh",
            row=1, col=1, radii=radii_surf, showlegend=True, width=5, opacity=0.95,
            max_points=20,
        )
        _add_param_path_3d(
            fig, bh_path, color="orange", name="basinhopping path (SA+MH proxy)",
            legendgroup="bh", row=1, col=2, radii=radii_param, width=5, opacity=0.95,
            max_points=20,
        )

    if len(_finite_points(da_path)) > 1:
        _add_path_3d(
            fig, da_path, _path_z(f_ard, da_path, z_clip), color="red",
            name="dual_annealing path", legendgroup="da",
            row=1, col=1, radii=radii_surf, showlegend=True, width=4, opacity=0.85,
            max_points=25,
        )
        _add_param_path_3d(
            fig, da_path, color="red", name="dual_annealing path",
            legendgroup="da", row=1, col=2, radii=radii_param, width=4, opacity=0.85,
            max_points=25,
        )

    z_opt = float(min(f_ard(true_opt), z_clip))
    _add_marker_shape_legend(fig, (true_opt[0], true_opt[1], z_opt), radii_surf, 1, 1)
    _add_mesh3d_marker(
        fig, "opt", (true_opt[0], true_opt[1], z_opt),
        radii_surf, "cyan", "opt", 1, 1,
        name="true optimum (octahedron)", showlegend=True,
    )
    _add_mesh3d_marker(
        fig, "opt", (true_opt[0], true_opt[1], true_opt[2]),
        radii_param, "cyan", "opt", 1, 2,
    )

    fig.update_scenes(
        xaxis_title=xlabel, yaxis_title=ylabel, zaxis_title="neg. log density",
        aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.55),
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.1)),
        row=1, col=1,
    )
    fig.update_scenes(
        xaxis_title=xlabel, yaxis_title=ylabel, zaxis_title=wlabel,
        aspectmode="cube",
        camera=dict(eye=dict(x=1.6, y=1.4, z=1.0)),
        row=1, col=2,
    )

    fig.update_layout(
        title=dict(
            text=(
                "benchmark: ard (3 vars: u, v, w — w is near-irrelevant ridge)"
                f"<br>{ARD_FORMULA}"
            ),
            x=0.5, xanchor="center",
        ),
        legend=dict(
            orientation="h",
            yanchor="top", y=-0.08,
            xanchor="center", x=0.5,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="rgba(0,0,0,0.15)",
            borderwidth=1,
        ),
        width=1200,
        height=700,
        margin=dict(l=0, r=80, t=100, b=90),
    )

    out_path = os.path.join(OUT_DIR, "benchmark_ard.html")
    fig.write_html(out_path, include_plotlyjs=True, include_mathjax="cdn")

    print("\n=== ard (3 variables: u, v, w) ===")
    print(f"true optimum      : x={true_opt}, f={f_ard(true_opt):.4f}")
    print(f"dual_annealing    : x={da_res.x}, f={da_res.fun:.4f}, "
          f"dist={np.linalg.norm(da_res.x - true_opt):.4f}, nfev={da_res.nfev}")
    print(f"basinhopping      : x={bh_res.x}, f={bh_res.fun:.4f}, "
          f"dist={np.linalg.norm(bh_res.x - true_opt):.4f}, nfev={bh_res.nfev}")
    print(f"Nelder-Mead(x8)   : x={nm_res.x}, f={nm_res.fun:.4f}, "
          f"dist={np.linalg.norm(nm_res.x - true_opt):.4f} (best of 8 restarts)")
    print("note: w (無関係次元) は真値0からずれても f への影響がほぼ無いため、"
          "dist に w成分のばらつきが乗るのは想定通りの挙動。")
    print(f"saved             : {out_path}")
    return out_path


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, spec in BENCHMARKS.items():
        plot_benchmark(name, spec)
    plot_ard()
