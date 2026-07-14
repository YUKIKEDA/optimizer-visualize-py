# optimizer-visualize

GPR（ガウス過程回帰）の対数周辺尤度（LML）の性質を模した閉形式ベンチマーク上で、`scipy.optimize` の大域最適化手法の探索経路を 3D 可視化するツールです。

実際の Cholesky 分解や合成データ生成は行わず、混合ガウス密度の負対数として O(1) で評価できる関数を使います。

## 背景: SE カーネルとこのベンチマークが模しているもの

ガウス過程回帰（GPR）では、関数値の事前共分散を **カーネル** $k(x,x')$ で定めます。その代表が **SE カーネル**（Squared Exponential／二乗指数カーネル。RBF カーネルとも呼ばれる）です。

$$
k(x,x')
=\sigma_f^{2}
\exp\Bigl(-\frac{\|x-x'\|^2}{2\ell^{2}}\Bigr)
$$

| 記号 | 名前 | 役割 |
|------|------|------|
| $\ell$ | lengthscale（長さ尺度） | 入力空間で「どれくらい離れた点まで似ている」とみなすか。小さいほど急峻な関数を好む |
| $\sigma_f^{2}$ | signal variance | 関数振幅のスケール |

観測にノイズ分散 $\sigma_n^{2}$ を足した共分散行列を $K+\sigma_n^{2}I$ とすると、ハイパーパラメータ $\theta$（例: $\ell,\sigma_n^{2}$）は対数周辺尤度（LML）

$$
\log p(y\mid X,\theta)
=-\tfrac12 y^{\mathsf T}(K_\theta+\sigma_n^{2}I)^{-1}y
-\tfrac12\log\det(K_\theta+\sigma_n^{2}I)
-\tfrac{n}{2}\log 2\pi
$$

を最大化して選ぶのが一般的です。$\ell$ が小さすぎるとデータ点近傍にだけフィットする過学習、大きすぎ・ノイズが大きすぎると平坦すぎる過小学習になりやすく、LML 曲面は **狭く深い峰** と **広く浅い峰** の双峰（あるいはそれに近い多峰）になり得ます。

本リポジトリの関数は、この LML を毎回 Cholesky 分解して計算する代わりに、その幾何的な難しさ（双峰・エイリアス多峰・無関係次元のリッジ）を閉形式の $-\log(\text{混合ガウス})$ で模したものです。

## 比較する最適化手法

| 手法                      | 役割                                     |
| ------------------------- | ---------------------------------------- |
| `dual_annealing`          | シミュレーテッドアニーリング系の大域探索 |
| `basinhopping`            | 盆地跳躍（局所最小＋摂動）               |
| Nelder-Mead（複数初期点） | 局所探索のみのベースライン（`run.py`）   |

## ベンチマーク関数

定義は `benchmarks.py` にあります。いずれも混合ガウス密度の負対数で、変数はハイパーパラメータ空間を $\log_{10}$ で表したものです（$\varepsilon$ は数値安定化用の微小項）。

### `se`（2 変数）

上記の SE カーネル＋観測ノイズに対する LML の、過学習／過小学習の双峰構造を模したベンチマークです。  
$u=\log_{10}(\ell)$, $v=\log_{10}(\sigma_n^{2})$。真の最適解は峰1の中心。

$$
f(u,v)=-\log\Big(
\exp\big(-\|x-\mu_1\|^2/(2\sigma_1^{2})\big)
+w_2\exp\big(-\|x-\mu_2\|^2/(2\sigma_2^{2})\big)
+\varepsilon\Big),\qquad
x=(u,v)
$$

|     | 意味（LML 上の対応）     | パラメータ                                       |
| --- | ------------------------ | ------------------------------------------------ |
| 峰1 | 過学習寄り（狭く深い）   | $\mu_1=(-1,\,-2.2)$, $\sigma_1=0.15$             |
| 峰2 | 過小学習寄り（広く浅い） | $\mu_2=(0.6,\,-0.3)$, $\sigma_2=0.55$, $w_2=0.4$ |

### `periodic`（2 変数）

周期カーネルのエイリアシング型多峰性。  
$u=\log_{10}(p)$（$p$: period）、$v=\log_{10}(\ell)$。  
真の周期を $p_0=2$ とし、基本峰（$k=1$）の中心を真の最適解とする:

$$
(u^{*},\,v^{*})=\bigl(\log_{10}(p_0),\,-0.3\bigr)
=\bigl(\log_{10}(2),\,-0.3\bigr).
$$

各 $k=1,\ldots,5$ の峰は $u=\log_{10}(p_0/k)$ に立ち、整数分周のエイリアスに対応します。
$$
f(u,v)=-\log\Big(
\sum_{k=1}^{5} k^{-0.6}
\exp\big(
-(u-\log_{10}(2/k))^{2}/(2\sigma_{u,k}^{2})
-(v-v_{k})^{2}/(2\cdot 0.2^{2})
\big)+\varepsilon\Big)
$$

$$
\sigma_{u,1}=0.07,\quad
\sigma_{u,k\geq 2}=0.20,\quad
v_{k}=-0.3+0.18(k-1)
$$

### `ard`（3 変数）

無関係次元のリッジ。$w$ は無関係な入力次元の $\log_{10}(\text{lengthscale})$。真の最適解 $(-1,\,-2.2,\,0)$。

$$
f(u,v,w)=f_{\mathrm{SE}}(u,v)+3\big(1-e^{-w^{2}/2}\big)
$$

ここで $f_{\mathrm{SE}}$ は上記 `se` と同じ双峰混合です。

## 必要環境

- Python 3.10+（推奨）
- 依存パッケージ: `numpy`, `scipy`, `plotly`

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install numpy scipy plotly
```

## 使い方

### 経路の 3D 可視化

```bash
python run.py
```

`outputs/` に次の HTML を書き出します（ブラウザで開けます）。

- `benchmark_se.html`
- `benchmark_periodic.html`
- `benchmark_ard.html`

各図では曲面（またはパラメータ空間）上に、開始点・終了点・真の最適解、および各手法の探索経路を重ねています。

### 複数シードでの頑健性比較

```bash
python multiseed.py
```

開始点は探索域の中心に固定し、乱数シードだけを変えて成功率和最終距離の分布を集計します。結果は `outputs/multi_seed_summary.html` に保存されます（既定: 30 seeds、成功判定は真の最適解までの距離 `< 0.2`）。

## 構成

```
.
├── benchmarks.py   # ベンチマーク関数の定義
├── run.py          # 最適化 + 3D 経路可視化
├── multiseed.py    # 多シード成功率比較
└── outputs/        # 生成 HTML（gitignore 対象）
```

## 補足

- `ard` の無関係次元 `w` は真値からずれても目的関数への影響が小さいため、最終距離に `w` 成分のばらつきが乗るのは想定どおりの挙動です。
- 生成物は `outputs/` 以下にまとまり、リポジトリには含めない想定です。
