"""
複数シードで dual_annealing / basinhopping を実行し、
真の最適解への到達成功率と収束距離の分布を比較する。

開始点 x0 は各ベンチマークで共通(探索域の中心)に固定し、
乱数シードのみを変えることで「手法自体の頑健性」を評価する。
"""

import os
import time
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import dual_annealing, basinhopping

from benchmarks import BENCHMARKS, f_ard, ARD_BOUNDS, ARD_TRUE_OPT

OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
N_SEEDS = 30
SUCCESS_THRESH = 0.2  # true_optまでの距離がこれ未満なら成功とみなす


def eval_seeds(func, bounds, x0, true_opt, n_seeds=N_SEEDS):
    results = {"dual_annealing": [], "basinhopping": []}
    for s in range(n_seeds):
        da_res = dual_annealing(func, bounds=bounds, x0=x0, seed=s, maxiter=300)
        results["dual_annealing"].append(
            dict(dist=np.linalg.norm(da_res.x - true_opt), nfev=da_res.nfev)
        )

        bh_res = basinhopping(
            func, x0, niter=150, seed=s,
            minimizer_kwargs=dict(method="Nelder-Mead", bounds=bounds),
            stepsize=0.6,
        )
        results["basinhopping"].append(
            dict(dist=np.linalg.norm(bh_res.x - true_opt), nfev=bh_res.nfev)
        )
    return results


def summarize(name, results):
    print(f"\n=== {name} (n_seeds={N_SEEDS}, success threshold dist<{SUCCESS_THRESH}) ===")
    summary = {}
    for method, runs in results.items():
        dists = np.array([r["dist"] for r in runs])
        nfevs = np.array([r["nfev"] for r in runs])
        success_rate = np.mean(dists < SUCCESS_THRESH) * 100
        print(f"{method:16s}: success={success_rate:5.1f}%  "
              f"mean_dist={dists.mean():.4f}  median_dist={np.median(dists):.4f}  "
              f"mean_nfev={nfevs.mean():.0f}")
        summary[method] = dict(dists=dists, success_rate=success_rate)
    return summary


def plot_summary(all_summaries):
    names = list(all_summaries.keys())
    methods = ["dual_annealing", "basinhopping"]
    colors = {"dual_annealing": "red", "basinhopping": "orange"}

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f"success rate over {N_SEEDS} seeds",
            "distribution of final distance",
        ),
        horizontal_spacing=0.1,
    )

    for method in methods:
        rates = [all_summaries[n][method]["success_rate"] for n in names]
        fig.add_trace(
            go.Bar(
                x=names, y=rates, name=method,
                marker_color=colors[method], opacity=0.85,
                hovertemplate=f"{method}<br>%{{x}}: %{{y:.1f}}%<extra></extra>",
                legendgroup=method,
            ),
            row=1, col=1,
        )

    for n in names:
        for method in methods:
            dists = all_summaries[n][method]["dists"] + 1e-6
            fig.add_trace(
                go.Box(
                    y=dists,
                    name=f"{n} / {method}",
                    marker_color=colors[method],
                    boxpoints="outliers",
                    legendgroup=method,
                    showlegend=False,
                    hovertemplate=f"{n} / {method}<br>dist=%{{y:.4g}}<extra></extra>",
                ),
                row=1, col=2,
            )

    fig.add_hline(
        y=SUCCESS_THRESH, line_dash="dash", line_color="gray",
        row=1, col=2,
    )

    fig.update_yaxes(
        title_text=f"success rate (%)  [dist < {SUCCESS_THRESH}]",
        range=[0, 105], row=1, col=1,
    )
    fig.update_yaxes(
        title_text="distance to true optimum (log scale)",
        type="log", row=1, col=2,
    )
    fig.update_layout(
        barmode="group",
        width=1100,
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.08, x=0),
        margin=dict(l=60, r=30, t=80, b=60),
    )

    out_path = os.path.join(OUT_DIR, "multi_seed_summary.html")
    fig.write_html(out_path, include_plotlyjs=True)
    print(f"saved: {out_path}")
    return out_path


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    all_summaries = {}

    for name, spec in BENCHMARKS.items():
        bounds = spec["bounds"]
        true_opt = spec["true_opt"]
        x0 = np.array([np.mean(b) for b in bounds])
        results = eval_seeds(spec["func"], bounds, x0, true_opt)
        all_summaries[name] = summarize(name, results)

    # ard (3変数)
    x0_ard = np.array([np.mean(b) for b in ARD_BOUNDS])
    ard_results = eval_seeds(f_ard, ARD_BOUNDS, x0_ard, ARD_TRUE_OPT)
    all_summaries["ard"] = summarize("ard", ard_results)

    plot_summary(all_summaries)
    print(f"\nelapsed: {time.time() - t0:.1f}s")
