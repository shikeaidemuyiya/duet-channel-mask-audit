"""论文图 3 / 图 4（2026-12-05）。

只画图，不产生新数字：
- 图 3 的曲线是闭式 `q(p)=p^2/(p^2+(1-p)^2)`；散点是 `mask_density_check.md` 里
  五行的 `(p̄, 采样均值)`，逐行照抄。
- 图 4 的 (a)(b) 读 `results/tables/one_nn_probe.json`；(c) 用 `mask_density_check.md`
  的 `½Σp̄` 与 `½Σq̄`（= `½·C·(C−1)·q̄`，与采样边数一致到 0.01）。

输出 `results/figures/fig3_qcurve.{png,pdf}`、`fig4_graph.{png,pdf}`（300 dpi）。
"""

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[2]
TAB = HERE / "results" / "tables"
FIG = HERE / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 8,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "savefig.bbox": "tight",
    }
)

INK = "#1a1a1a"
GREY = "#9a9a9a"
ACC = "#b4451f"   # 强调色（正 = 高估 / 最近邻）
BLU = "#2f5d8a"


def q_of(p):
    p = np.asarray(p, dtype=float)
    return p**2 / (p**2 + (1 - p) ** 2)


# ---------------------------------------------------------------- 图 3
# `mask_density_check.md`（300 窗 × 60 次采样）：(数据集, A, p̄模型, 采样均值)
MEAS = [
    ("ETTh1", "ETTh1", 0.3517, 0.3221),
    ("ETTh1 (A=randn)", "ETTh1-randn", 0.3531, 0.3237),
    ("ETTh2", "ETTh2", 0.3792, 0.3358),
    ("ETTm1", "ETTm1", 0.3430, 0.3120),
    ("Weather", "Weather", 0.1652, 0.1396),
]


def fig3():
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    p = np.linspace(0.001, 1.0, 800)

    ax.plot(p, p, ls=(0, (4, 2)), lw=0.9, color=GREY, zorder=1,
            label=r"paper: $M_{ij}\sim\mathrm{Bernoulli}(P_{ij})$")
    ax.plot(p, q_of(p), lw=1.6, color=INK, zorder=2,
            label=r"code: $q(P)=P^2\,/\,\left(P^2+(1-P)^2\right)$")

    # 标称 0.30 -> 实际 0.156
    ax.plot([0.30, 0.30], [0.0, 0.156], lw=0.6, ls=":", color=ACC, zorder=1)
    ax.plot([0.0, 0.30], [0.156, 0.156], lw=0.6, ls=":", color=ACC, zorder=1)
    ax.annotate(r"$P=0.30\ \rightarrow\ q=0.156$", xy=(0.30, 0.156),
                xytext=(0.40, 0.06), fontsize=7.5, color=ACC,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=ACC))

    px = [m[2] for m in MEAS]
    py = [m[3] for m in MEAS]
    ax.scatter(px, py, s=26, facecolor="white", edgecolor=ACC, lw=1.0, zorder=3,
               label="measured: 5 datasets, 300 windows x 60 draws")

    ax.axhline(0.5, lw=0.5, color=GREY, zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"nominal edge probability $P$")
    ax.set_ylabel(r"actual edge probability $q$")
    ax.legend(loc="upper left", fontsize=6.8, handlelength=1.8, borderpad=0.2)
    ax.text(0.985, 0.02, r"max$|q-q(P)|=0.004$", ha="right", va="bottom",
            fontsize=6.5, color=GREY, transform=ax.transAxes)

    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig3_qcurve.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- 图 4
def fig4():
    rows = json.load(open(TAB / "one_nn_probe.json"))
    ident = [r for r in rows if r["a_mode"] == "identity"]
    order = ["ETTh1", "ETTh2", "ETTm1", "Weather", "Electricity"]
    ident = sorted(ident, key=lambda r: order.index(r["dataset"]))

    short = {"ETTh1": "ETTh1", "ETTh2": "ETTh2", "ETTm1": "ETTm1",
             "Weather": "Wthr", "Electricity": "Elec"}
    names = [f'{short[r["dataset"]]}\n{r["C"]}' for r in ident]
    exact = [r["exact_1nn"] for r in ident]
    non_nn = [max(r["deg"] - 1.0, 0.0) for r in ident]

    density = [
        ("ETTh1", 7.39, 21 * 0.3222),
        ("ETTh1*", 7.42, 21 * 0.3237),
        ("ETTh2", 7.96, 21 * 0.3361),
        ("ETTm1", 7.20, 21 * 0.3117),
        ("Wthr", 34.70, 210 * 0.1395),
    ]

    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 2.9], hspace=0.08, wspace=0.52,
                          left=0.085, right=0.985, top=0.86, bottom=0.17)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_t = fig.add_subplot(gs[0, 1])
    ax_b = fig.add_subplot(gs[1, 1])
    ax_c = fig.add_subplot(gs[:, 2])

    # ---- (a) 恰好 1-NN
    x = np.arange(len(names))
    ax_a.bar(x, exact, width=0.62, color="white", edgecolor=INK, lw=0.8)
    ax_a.axhline(0.5, lw=0.9, ls=(0, (4, 2)), color=ACC)
    ax_a.text(len(names) - 0.35, 0.512, "50% criterion", ha="right", va="bottom",
              fontsize=6.4, color=ACC)
    for xi, v in zip(x, exact):
        if v > 0.05:
            ax_a.text(xi, v - 0.012, f"{v*100:.0f}", ha="center", va="top",
                      fontsize=6.4, color=INK)
        else:
            ax_a.text(xi, v + 0.015, f"{v*100:.0f}", ha="center", va="bottom",
                      fontsize=6.4, color=INK)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(names, fontsize=5.4)
    ax_a.set_ylim(0, 0.62)
    ax_a.set_ylabel("rows whose only edge\nis the nearest neighbour")
    ax_a.set_title("(a) exact 1-NN share", fontsize=8, pad=5)

    # ---- (b) 零头边数，断轴：Elec 43.3 与其余 1-2.4 相差一个量级
    for ax in (ax_t, ax_b):
        ax.bar(x, non_nn, width=0.62, color="white", edgecolor=INK, lw=0.8)
        ax.set_xlim(-0.6, len(x) - 0.4)
    ax_t.set_ylim(40, 46)
    ax_t.set_yticks([40, 44])
    ax_b.set_ylim(0, 4.2)
    ax_b.set_yticks([0, 1, 2, 3, 4])
    ax_b.tick_params(axis="y", pad=2.5)

    ax_t.spines["bottom"].set_visible(False)
    ax_b.spines["top"].set_visible(False)
    ax_t.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    d = 0.012
    for ax, ys in ((ax_t, (-d, d)), (ax_b, (1 - d, 1 + d))):
        kw = dict(transform=ax.transAxes, color=INK, clip_on=False, lw=0.7)
        ax.plot((-d, +d), ys, **kw)
        ax.plot((1 - d, 1 + d), ys, **kw)

    for xi, v in zip(x, non_nn):
        target = ax_t if v > 10 else ax_b
        target.text(xi, v + (0.6 if v > 10 else 0.18), f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.2)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(names, fontsize=5.4)
    ax_t.set_title("(b) the remaining edges", fontsize=8, pad=5)
    pos_t, pos_b = ax_t.get_position(), ax_b.get_position()
    fig.text(pos_b.x0 - 0.042, (pos_t.y1 + pos_b.y0) / 2, "edges per row",
             rotation=90, va="center", ha="center", fontsize=8.0)

    # ---- (c) 名义 vs 实际边数
    xc = np.arange(len(density))
    nom = [d0[1] for d0 in density]
    act = [d0[2] for d0 in density]
    ax_c.bar(xc - 0.19, nom, width=0.36, color="white", edgecolor=INK, lw=0.8,
             label=r"nominal $\frac{1}{2}\sum P$")
    ax_c.bar(xc + 0.19, act, width=0.36, color=ACC, edgecolor=ACC, lw=0.8,
             label=r"actual $\frac{1}{2}\sum q(P)$")
    for xi, a, b in zip(xc, nom, act):
        ax_c.text(xi, max(a, b) + 1.0, f"+{100*(a/b-1):.0f}%", ha="center",
                  va="bottom", fontsize=5.8, color=ACC)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([d0[0] for d0 in density], fontsize=5.4)
    ax_c.set_ylim(0, 46)
    ax_c.set_ylabel("edges per window")
    ax_c.legend(loc="upper left", fontsize=5.6, handlelength=0.9, borderpad=0.15,
                labelspacing=0.2, handletextpad=0.4)
    ax_c.set_title("(c) nominal vs actual edges", fontsize=8, pad=5)

    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig4_graph.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig3()
    fig4()
    print("wrote", FIG / "fig3_qcurve.png", FIG / "fig4_graph.png")
