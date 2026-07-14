"""
scipy.optimize (dual_annealing / basinhopping) でベンチマーク関数を評価し、
探索経路を等高線図 / 3D曲面に重ねて可視化する。

- dual_annealing : Simulated Annealing 系 (SAに相当)
- basinhopping   : 局所探索 + Metropolis判定による受理/棄却 (MHに相当)
                   => 組み合わせると "SA+MH" 的な挙動の比較になる
"""

import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import dual_annealing, basinhopping, minimize

from benchmarks import BENCHMARKS, f_ard, f_se_grid, ARD_BOUNDS, ARD_TRUE_OPT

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


def run_dual_annealing(func, bounds, x0):
    path = []

    def cb(x, f, context):
        path.append(np.array(x, dtype=float))

    res = dual_annealing(func, bounds=bounds, x0=x0, callback=cb, seed=0, maxiter=300)
    return res, np.array([x0] + path)


def run_basinhopping(func, bounds, x0):
    path = []

    def cb(x, f, accept):
        if accept:
            path.append(np.array(x, dtype=float))

    minimizer_kwargs = dict(method="Nelder-Mead", bounds=bounds)
    res = basinhopping(
        func, x0, niter=150, callback=cb, seed=0,
        minimizer_kwargs=minimizer_kwargs, stepsize=0.6,
    )
    return res, np.array([x0] + path) if path else np.array([x0])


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
    return np.minimum(np.array([func(p) for p in path], dtype=float), z_clip)


def _add_path_2d(fig, path, color, name, legendgroup, row, col,
                 showlegend=True, width=1.5, opacity=0.8):
    fig.add_trace(go.Scatter(
        x=path[:, 0], y=path[:, 1],
        mode="lines",
        line=dict(color=color, width=width),
        opacity=opacity,
        name=name,
        legendgroup=legendgroup,
        showlegend=showlegend,
        hovertemplate=f"{name}<br>x=%{{x:.3f}}<br>y=%{{y:.3f}}<extra></extra>",
    ), row=row, col=col)
    fig.add_trace(go.Scatter(
        x=[path[0, 0]], y=[path[0, 1]],
        mode="markers",
        marker=dict(symbol="triangle-up-open", size=12, color=color,
                    line=dict(width=2, color=color)),
        name=f"{name} start",
        legendgroup=legendgroup,
        showlegend=False,
        hovertemplate=f"{name} start<br>x=%{{x:.3f}}<br>y=%{{y:.3f}}<extra></extra>",
    ), row=row, col=col)
    fig.add_trace(go.Scatter(
        x=[path[-1, 0]], y=[path[-1, 1]],
        mode="markers",
        marker=dict(symbol="circle", size=10, color=color,
                    line=dict(width=1, color="black")),
        name=f"{name} end",
        legendgroup=legendgroup,
        showlegend=False,
        hovertemplate=f"{name} end<br>x=%{{x:.3f}}<br>y=%{{y:.3f}}<extra></extra>",
    ), row=row, col=col)


def _add_path_3d(fig, path, z, color, name, legendgroup, row, col,
                 showlegend=False, width=4, opacity=0.9):
    fig.add_trace(go.Scatter3d(
        x=path[:, 0], y=path[:, 1], z=z,
        mode="lines",
        line=dict(color=color, width=width),
        opacity=opacity,
        name=name,
        legendgroup=legendgroup,
        showlegend=showlegend,
        hovertemplate=f"{name}<br>x=%{{x:.3f}}<br>y=%{{y:.3f}}<br>z=%{{z:.3f}}<extra></extra>",
    ), row=row, col=col)
    fig.add_trace(go.Scatter3d(
        x=[path[0, 0]], y=[path[0, 1]], z=[z[0]],
        mode="markers",
        marker=dict(symbol="diamond", size=5, color=color,
                    line=dict(width=1, color=color)),
        name=f"{name} start",
        legendgroup=legendgroup,
        showlegend=False,
        hovertemplate=f"{name} start<br>x=%{{x:.3f}}<br>y=%{{y:.3f}}<br>z=%{{z:.3f}}<extra></extra>",
    ), row=row, col=col)
    fig.add_trace(go.Scatter3d(
        x=[path[-1, 0]], y=[path[-1, 1]], z=[z[-1]],
        mode="markers",
        marker=dict(symbol="circle", size=4, color=color,
                    line=dict(width=1, color="black")),
        name=f"{name} end",
        legendgroup=legendgroup,
        showlegend=False,
        hovertemplate=f"{name} end<br>x=%{{x:.3f}}<br>y=%{{y:.3f}}<br>z=%{{z:.3f}}<extra></extra>",
    ), row=row, col=col)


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

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "xy"}, {"type": "scene"}]],
        subplot_titles=("2D contour", "3D surface"),
        column_widths=[0.48, 0.52],
        horizontal_spacing=0.08,
    )

    # 滑らかな連続塗りつぶし (heatmap coloring + 高 ncontours)
    fig.add_trace(go.Contour(
        x=u, y=v, z=Z_clipped,
        colorscale="Viridis",
        ncontours=100,
        contours=dict(coloring="heatmap", showlines=False),
        line=dict(width=0),
        colorbar=COLORBAR,
        hovertemplate=(
            f"{xlabel}=%{{x:.3f}}<br>{ylabel}=%{{y:.3f}}"
            "<br>z=%{z:.3f}<extra></extra>"
        ),
        name="landscape",
        showlegend=False,
    ), row=1, col=1)

    fig.add_trace(go.Surface(
        x=u, y=v, z=Z_clipped,
        colorscale="Viridis",
        cmin=float(Z_clipped.min()),
        cmax=float(Z_clipped.max()),
        opacity=0.95,
        showscale=False,
        contours=dict(
            z=dict(show=True, usecolormap=True, project_z=False, width=1),
        ),
        hovertemplate=(
            f"{xlabel}=%{{x:.3f}}<br>{ylabel}=%{{y:.3f}}"
            "<br>z=%{z:.3f}<extra></extra>"
        ),
        name="surface",
    ), row=1, col=2)

    # 開始 = 三角 / 終了 = 丸
    for i, p in enumerate(nm_paths):
        _add_path_2d(
            fig, p, color="white", name="Nelder-Mead path (x8 restarts)",
            legendgroup="nm", row=1, col=1, showlegend=(i == 0),
            width=1, opacity=0.35,
        )
        _add_path_3d(
            fig, p, _path_z(func, p, z_clip), color="white",
            name="Nelder-Mead path (x8 restarts)", legendgroup="nm",
            row=1, col=2, showlegend=False, width=2, opacity=0.35,
        )

    if len(bh_path) > 1:
        _add_path_2d(
            fig, bh_path, color="orange", name="basinhopping path (SA+MH proxy)",
            legendgroup="bh", row=1, col=1, width=1.5, opacity=0.85,
        )
        _add_path_3d(
            fig, bh_path, _path_z(func, bh_path, z_clip), color="orange",
            name="basinhopping path (SA+MH proxy)", legendgroup="bh",
            row=1, col=2, width=5, opacity=0.95,
        )

    if len(da_path) > 1:
        _add_path_2d(
            fig, da_path, color="red", name="dual_annealing path",
            legendgroup="da", row=1, col=1, width=1.2, opacity=0.7,
        )
        _add_path_3d(
            fig, da_path, _path_z(func, da_path, z_clip), color="red",
            name="dual_annealing path", legendgroup="da",
            row=1, col=2, width=4, opacity=0.85,
        )

    z_opt = float(min(func(true_opt), z_clip))
    fig.add_trace(go.Scatter(
        x=[true_opt[0]], y=[true_opt[1]],
        mode="markers",
        marker=dict(symbol="star", size=16, color="cyan",
                    line=dict(width=1, color="black")),
        name="true optimum",
        legendgroup="opt",
        hovertemplate="true optimum<br>x=%{x:.3f}<br>y=%{y:.3f}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter3d(
        x=[true_opt[0]], y=[true_opt[1]], z=[z_opt],
        mode="markers",
        marker=dict(symbol="diamond", size=6, color="cyan",
                    line=dict(width=1, color="black")),
        name="true optimum",
        legendgroup="opt",
        showlegend=False,
        hovertemplate=(
            "true optimum<br>x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra></extra>"
        ),
    ), row=1, col=2)

    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers",
        marker=dict(symbol="triangle-up-open", size=10, color="gray",
                    line=dict(width=2, color="gray")),
        name="start point (hollow triangle)",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers",
        marker=dict(symbol="circle", size=9, color="gray",
                    line=dict(width=1, color="black")),
        name="end point (filled circle)",
    ), row=1, col=1)

    fig.update_xaxes(title_text=xlabel, row=1, col=1)
    fig.update_yaxes(title_text=ylabel, scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_scenes(
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        zaxis_title="neg. log density",
        aspectmode="manual",
        aspectratio=dict(x=1, y=1, z=0.55),
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.1)),
        row=1, col=2,
    )

    fig.update_layout(
        title=dict(text=f"benchmark: {name}", x=0.5, xanchor="center"),
        # 凡例は下、カラーバーは右 → 重ならない
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.12,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="rgba(0,0,0,0.15)",
            borderwidth=1,
        ),
        width=1200,
        height=620,
        margin=dict(l=60, r=90, t=60, b=120),
    )

    out_path = os.path.join(OUT_DIR, f"benchmark_{name}.html")
    fig.write_html(out_path, include_plotlyjs=True)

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


def _add_param_path_3d(fig, path, color, name, legendgroup, row, col,
                       showlegend=False, width=4, opacity=0.9):
    """(u, v, w) パラメータ空間上の経路。"""
    fig.add_trace(go.Scatter3d(
        x=path[:, 0], y=path[:, 1], z=path[:, 2],
        mode="lines",
        line=dict(color=color, width=width),
        opacity=opacity,
        name=name,
        legendgroup=legendgroup,
        showlegend=showlegend,
        hovertemplate=(
            f"{name}<br>u=%{{x:.3f}}<br>v=%{{y:.3f}}<br>w=%{{z:.3f}}<extra></extra>"
        ),
    ), row=row, col=col)
    fig.add_trace(go.Scatter3d(
        x=[path[0, 0]], y=[path[0, 1]], z=[path[0, 2]],
        mode="markers",
        marker=dict(symbol="diamond", size=5, color=color),
        legendgroup=legendgroup, showlegend=False,
        hovertemplate=(
            f"{name} start<br>u=%{{x:.3f}}<br>v=%{{y:.3f}}<br>w=%{{z:.3f}}<extra></extra>"
        ),
    ), row=row, col=col)
    fig.add_trace(go.Scatter3d(
        x=[path[-1, 0]], y=[path[-1, 1]], z=[path[-1, 2]],
        mode="markers",
        marker=dict(symbol="circle", size=4, color=color,
                    line=dict(width=1, color="black")),
        legendgroup=legendgroup, showlegend=False,
        hovertemplate=(
            f"{name} end<br>u=%{{x:.3f}}<br>v=%{{y:.3f}}<br>w=%{{z:.3f}}<extra></extra>"
        ),
    ), row=row, col=col)


def plot_ard():
    """3変数 ARD: w=0 断面の等高線/曲面 + (u,v,w) パラメータ空間の経路。"""
    bounds = ARD_BOUNDS
    true_opt = ARD_TRUE_OPT
    w_slice = float(true_opt[2])
    xlabel, ylabel = "log10(lengthscale)", "log10(noise)"
    wlabel = "log10(irrelevant lengthscale)"

    u = np.linspace(bounds[0][0], bounds[0][1], 250)
    v = np.linspace(bounds[1][0], bounds[1][1], 250)
    U, V = np.meshgrid(u, v)
    # w=true での断面 (リッジ上)。f_ard(u,v,w) = f_se(u,v) + ridge(w)
    Z = f_se_grid(U, V) + 3.0 * (1.0 - np.exp(-(w_slice ** 2) / 2))
    vmin = float(Z.min())
    z_clip = vmin + 8
    Z_clipped = np.minimum(Z, z_clip)

    x0 = np.array([np.mean(b) for b in bounds])
    da_res, da_path = run_dual_annealing(f_ard, bounds, x0)
    bh_res, bh_path = run_basinhopping(f_ard, bounds, x0)
    nm_res, nm_paths = run_nelder_mead_multistart(f_ard, bounds)

    fig = make_subplots(
        rows=1, cols=3,
        specs=[[{"type": "xy"}, {"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            f"uv contour (w={w_slice:g})",
            f"f(u,v) surface (w={w_slice:g})",
            "paths in (u, v, w) space",
        ),
        column_widths=[0.32, 0.34, 0.34],
        horizontal_spacing=0.04,
    )

    colorbar_ard = dict(COLORBAR)
    colorbar_ard["len"] = 0.75
    colorbar_ard["x"] = 1.01

    fig.add_trace(go.Contour(
        x=u, y=v, z=Z_clipped,
        colorscale="Viridis",
        ncontours=100,
        contours=dict(coloring="heatmap", showlines=False),
        line=dict(width=0),
        colorbar=colorbar_ard,
        hovertemplate=(
            f"{xlabel}=%{{x:.3f}}<br>{ylabel}=%{{y:.3f}}"
            "<br>z=%{z:.3f}<extra></extra>"
        ),
        name="landscape",
        showlegend=False,
    ), row=1, col=1)

    fig.add_trace(go.Surface(
        x=u, y=v, z=Z_clipped,
        colorscale="Viridis",
        cmin=float(Z_clipped.min()),
        cmax=float(Z_clipped.max()),
        opacity=0.95,
        showscale=False,
        contours=dict(
            z=dict(show=True, usecolormap=True, project_z=False, width=1),
        ),
        hovertemplate=(
            f"{xlabel}=%{{x:.3f}}<br>{ylabel}=%{{y:.3f}}"
            "<br>z=%{z:.3f}<extra></extra>"
        ),
        name="surface",
    ), row=1, col=2)

    # 無関係次元 w=0 平面 (リッジの参照)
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
    ), row=1, col=3)

    for i, p in enumerate(nm_paths):
        _add_path_2d(
            fig, p, color="white", name="Nelder-Mead path (x8 restarts)",
            legendgroup="nm", row=1, col=1, showlegend=(i == 0),
            width=1, opacity=0.35,
        )
        _add_path_3d(
            fig, p, _path_z(f_ard, p, z_clip), color="white",
            name="Nelder-Mead path (x8 restarts)", legendgroup="nm",
            row=1, col=2, showlegend=False, width=2, opacity=0.35,
        )
        _add_param_path_3d(
            fig, p, color="white", name="Nelder-Mead path (x8 restarts)",
            legendgroup="nm", row=1, col=3, showlegend=False, width=2, opacity=0.35,
        )

    if len(bh_path) > 1:
        _add_path_2d(
            fig, bh_path, color="orange", name="basinhopping path (SA+MH proxy)",
            legendgroup="bh", row=1, col=1, width=1.5, opacity=0.85,
        )
        _add_path_3d(
            fig, bh_path, _path_z(f_ard, bh_path, z_clip), color="orange",
            name="basinhopping path (SA+MH proxy)", legendgroup="bh",
            row=1, col=2, width=5, opacity=0.95,
        )
        _add_param_path_3d(
            fig, bh_path, color="orange", name="basinhopping path (SA+MH proxy)",
            legendgroup="bh", row=1, col=3, width=5, opacity=0.95,
        )

    if len(da_path) > 1:
        _add_path_2d(
            fig, da_path, color="red", name="dual_annealing path",
            legendgroup="da", row=1, col=1, width=1.2, opacity=0.7,
        )
        _add_path_3d(
            fig, da_path, _path_z(f_ard, da_path, z_clip), color="red",
            name="dual_annealing path", legendgroup="da",
            row=1, col=2, width=4, opacity=0.85,
        )
        _add_param_path_3d(
            fig, da_path, color="red", name="dual_annealing path",
            legendgroup="da", row=1, col=3, width=4, opacity=0.85,
        )

    z_opt = float(min(f_ard(true_opt), z_clip))
    fig.add_trace(go.Scatter(
        x=[true_opt[0]], y=[true_opt[1]],
        mode="markers",
        marker=dict(symbol="star", size=16, color="cyan",
                    line=dict(width=1, color="black")),
        name="true optimum",
        legendgroup="opt",
        hovertemplate="true optimum<br>u=%{x:.3f}<br>v=%{y:.3f}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter3d(
        x=[true_opt[0]], y=[true_opt[1]], z=[z_opt],
        mode="markers",
        marker=dict(symbol="diamond", size=6, color="cyan",
                    line=dict(width=1, color="black")),
        name="true optimum",
        legendgroup="opt",
        showlegend=False,
        hovertemplate=(
            "true optimum<br>u=%{x:.3f}<br>v=%{y:.3f}<br>f=%{z:.3f}<extra></extra>"
        ),
    ), row=1, col=2)
    fig.add_trace(go.Scatter3d(
        x=[true_opt[0]], y=[true_opt[1]], z=[true_opt[2]],
        mode="markers",
        marker=dict(symbol="diamond", size=6, color="cyan",
                    line=dict(width=1, color="black")),
        name="true optimum",
        legendgroup="opt",
        showlegend=False,
        hovertemplate=(
            "true optimum<br>u=%{x:.3f}<br>v=%{y:.3f}<br>w=%{z:.3f}<extra></extra>"
        ),
    ), row=1, col=3)

    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers",
        marker=dict(symbol="triangle-up-open", size=10, color="gray",
                    line=dict(width=2, color="gray")),
        name="start point",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers",
        marker=dict(symbol="circle", size=9, color="gray",
                    line=dict(width=1, color="black")),
        name="end point",
    ), row=1, col=1)

    fig.update_xaxes(title_text=xlabel, row=1, col=1)
    fig.update_yaxes(title_text=ylabel, scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_scenes(
        xaxis_title=xlabel, yaxis_title=ylabel, zaxis_title="neg. log density",
        aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.55),
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.1)),
        row=1, col=2,
    )
    fig.update_scenes(
        xaxis_title=xlabel, yaxis_title=ylabel, zaxis_title=wlabel,
        aspectmode="cube",
        camera=dict(eye=dict(x=1.6, y=1.4, z=1.0)),
        row=1, col=3,
    )

    fig.update_layout(
        title=dict(
            text="benchmark: ard (3 vars: u, v, w — w is near-irrelevant ridge)",
            x=0.5, xanchor="center",
        ),
        legend=dict(
            orientation="h",
            yanchor="top", y=-0.14,
            xanchor="center", x=0.5,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="rgba(0,0,0,0.15)",
            borderwidth=1,
        ),
        width=1500,
        height=620,
        margin=dict(l=50, r=80, t=70, b=130),
    )

    out_path = os.path.join(OUT_DIR, "benchmark_ard.html")
    fig.write_html(out_path, include_plotlyjs=True)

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
