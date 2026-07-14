"""
GPRの対数周辺尤度(LML)の性質を模した閉形式ベンチマーク関数群。

各関数は探索変数 (u, v[, w]) を受け取り、-log(混合ガウス密度) の形で
「過学習寄りの狭く深い解」と「過小学習寄りの広く浅い解」の双峰構造、
あるいは周期性由来のエイリアシング型多峰性を再現する。
実際のCholesky分解や合成データ生成を伴わないため O(1) で評価できる。
"""

import numpy as np


# ---------------------------------------------------------------------------
# (1) SEカーネル模擬: 過学習/過小学習の双峰 (2変数: u, v)
#     u = log10(lengthscale), v = log10(noise variance)
# ---------------------------------------------------------------------------
SE_TRUE_OPT = np.array([-1.0, -2.2])
SE_BOUNDS = [(-2.5, 2.0), (-3.5, 1.5)]


def f_se(x):
    u, v = x[0], x[1]
    g1 = np.exp(-((u + 1.0) ** 2 + (v + 2.2) ** 2) / (2 * 0.15 ** 2))
    g2 = 0.4 * np.exp(-((u - 0.6) ** 2 + (v + 0.3) ** 2) / (2 * 0.55 ** 2))
    return -np.log(g1 + g2 + 1e-300)


def f_se_grid(U, V):
    g1 = np.exp(-((U + 1.0) ** 2 + (V + 2.2) ** 2) / (2 * 0.15 ** 2))
    g2 = 0.4 * np.exp(-((U - 0.6) ** 2 + (V + 0.3) ** 2) / (2 * 0.55 ** 2))
    return -np.log(g1 + g2 + 1e-300)


# ---------------------------------------------------------------------------
# (2) ARD無関係次元のリッジ (3変数: u, v, w)
#     w = 無関係な入力次元の log10(lengthscale)
# ---------------------------------------------------------------------------
ARD_TRUE_OPT = np.array([-1.0, -2.2, 0.0])
ARD_BOUNDS = [(-2.5, 2.0), (-3.5, 1.5), (-3.0, 3.0)]


def f_ard(x):
    u, v, w = x[0], x[1], x[2]
    return f_se([u, v]) + 3.0 * (1 - np.exp(-w ** 2 / 2))


# ---------------------------------------------------------------------------
# (3) 周期カーネル模擬: エイリアシング型多峰性 (2変数: u, v)
#     u = log10(period), v = log10(lengthscale)
#     真の周期 p0=2.0 -> u* = log10(2.0)
# ---------------------------------------------------------------------------
_P0 = 2.0
PERIODIC_TRUE_OPT = np.array([np.log10(_P0 / 1), -0.3])
PERIODIC_BOUNDS = [(-0.7, 0.7), (-1.5, 0.5)]


def _periodic_widths(n_alias):
    widths = [0.07] + [0.20] * (n_alias - 1)
    return widths


def _periodic_v_centers(n_alias):
    # 各エイリアス峰をv方向(log10 lengthscale)にもずらし、
    # u方向だけの1次元的な多峰性にならないようにする。
    return [-0.3 + 0.18 * k for k in range(n_alias)]


def f_periodic(x, decay=0.6, n_alias=5):
    u, v = x[0], x[1]
    widths = _periodic_widths(n_alias)
    v_centers = _periodic_v_centers(n_alias)
    total = 0.0
    for k in range(1, n_alias + 1):
        center_u = np.log10(_P0 / k)
        su = widths[k - 1]
        vc = v_centers[k - 1]
        total += (1.0 / k ** decay) * np.exp(
            -((u - center_u) ** 2) / (2 * su ** 2) - ((v - vc) ** 2) / (2 * 0.2 ** 2)
        )
    return -np.log(total + 1e-300)


def f_periodic_grid(U, V, decay=0.6, n_alias=5):
    widths = _periodic_widths(n_alias)
    v_centers = _periodic_v_centers(n_alias)
    total = np.zeros_like(U)
    for k in range(1, n_alias + 1):
        center_u = np.log10(_P0 / k)
        su = widths[k - 1]
        vc = v_centers[k - 1]
        total += (1.0 / k ** decay) * np.exp(
            -((U - center_u) ** 2) / (2 * su ** 2) - ((V - vc) ** 2) / (2 * 0.2 ** 2)
        )
    return -np.log(total + 1e-300)


BENCHMARKS = {
    "se": dict(
        func=f_se, grid=f_se_grid, bounds=SE_BOUNDS, true_opt=SE_TRUE_OPT,
        labels=("log10(lengthscale)", "log10(noise)"),
        formula=(
            r"$f(u,v)=-\log\Big("
            r"e^{-[(u+1)^{2}+(v+2.2)^{2}]/(2\cdot 0.15^{2})}"
            r"+0.4\,e^{-[(u-0.6)^{2}+(v+0.3)^{2}]/(2\cdot 0.55^{2})}"
            r"+\varepsilon\Big)$"
        ),
    ),
    "periodic": dict(
        func=f_periodic, grid=f_periodic_grid, bounds=PERIODIC_BOUNDS,
        true_opt=PERIODIC_TRUE_OPT,
        labels=("log10(period)", "log10(lengthscale)"),
        formula=(
            r"$f(u,v)=-\log\Big(\sum_{k=1}^{5} k^{-0.6}"
            r"\exp\big(-(u-\log_{10}(2/k))^{2}/(2\sigma_{u,k}^{2})"
            r"-(v-v_{k})^{2}/(2\cdot 0.2^{2})\big)+\varepsilon\Big)$"
            r"<br>"
            r"$\sigma_{u,1}=0.07,\;\sigma_{u,k\geq 2}=0.20,\;"
            r"v_{k}=-0.3+0.18(k-1)$"
        ),
    ),
}

ARD_FORMULA = (
    r"$f(u,v,w)=f_{\mathrm{SE}}(u,v)+3\big(1-e^{-w^{2}/2}\big)$"
    r"<br>"
    r"($f_{\mathrm{SE}}$: same bimodal mixture as se benchmark)"
)
