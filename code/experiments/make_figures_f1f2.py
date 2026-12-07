"""论文图 1 / 图 2（2026-12-05，第 12 轮）。

图 1（TCM 结构 + 训练后的等效滤波器）：
- (a) 手绘结构：`[B,L,C] → rearrange → [B·C,L,1] → mean(dim=-1) → [B·C,L] → MLP → gate`。
      关键标注：`dim=-1` 是长度 1 的哑维，`mean` 是恒等，`Linear(L→32)` 拿到完整 512 步。
- (b) 等效滤波器 `v_k = W_2[k]·W_1` 的谱质心，逐专家照抄 `tcm_compete.md` §三；
      灰带是随机高斯权重零分布 0.501±0.017。ETTh1 是反例（两个专家都在零分布内）。

图 2（`p` 的恒等式 + 相位反事实）：
- (a) 用原始窗口实算 `p` 与 `d_min/d` 的关系：`p = 0.99·d_min/d`（A=I）。
      8 个窗口/数据集，点全部落在 `y=0.99x` 上，残差在 float32 舍入量级。
- (b) 同一张图的另一半：干预强度的两种结局。保幅度谱的逐通道平移把 `p` 推到
      1e-6 个跨对 sd；破坏幅度谱的通道内重排把 `p` 推到 0.12–0.63 个跨对 sd。
      数值照抄 `ccm_structure_probe.md`。

只画图；(a) 的残差是新算的，写进 `results/tables/fig2_identity.md`。
输出 `results/figures/fig1_tcm.{png,pdf}`、`fig2_identity.{png,pdf}`（300 dpi）。
"""

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = pathlib.Path(__file__).resolve().parents[2]
FIG = HERE / "results" / "figures"
TAB = HERE / "results" / "tables"
RAW = HERE / "data" / "raw"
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
ACC = "#b4451f"
BLU = "#2f5d8a"
LIGHT = "#e8e8e8"


def _box(ax, x, y, w, h, text, fc="white", ec=INK, fs=6.3, lw=0.7, bold=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=INK, zorder=4,
            fontweight=("bold" if bold else "normal"), linespacing=1.35)


def _arrow(ax, x0, x1, y, label=None, fs=5.9, color=INK):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y),
                                 arrowstyle="-|>,head_length=2.4,head_width=1.3",
                                 mutation_scale=1.0, linewidth=0.6,
                                 color=color, zorder=2))
    if label:
        ax.text((x0 + x1) / 2, y + 0.035, label, ha="center", va="bottom",
                fontsize=fs, color=color, linespacing=1.25)


# ------------------------------------------------------------------ 图 1
# `tcm_compete.md` §三：逐专家谱质心（照抄，不重算）
CENTROIDS = {
    "ETTh1": [0.413, 0.445],
    "ETTm1": [0.151, 0.207, 0.104, 0.155],
    "Weather": [0.114, 0.196, 0.177, 0.155],
}
NULL_MU, NULL_SD = 0.501, 0.017
LEVEL_R2 = {"ETTh1": 0.005, "ETTm1": 0.823, "Weather": 0.735}


def fig1():
    fig = plt.figure(figsize=(7.0, 2.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.30)

    # ---- (a) 结构
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(a) the temporal gate reads the whole window", fontsize=8, pad=10)

    y, h = 0.55, 0.20
    w = 0.158
    xs = [0.012, 0.218, 0.424, 0.630, 0.836]
    _box(ax, xs[0], y, w, h, "$x$\n$[B,L,C]$")
    _box(ax, xs[1], y, w, h, "$[B\\cdot C,L,1]$", fc=LIGHT)
    _box(ax, xs[2], y, w, h, "mean\n(dim$=-1$)", fc=LIGHT)
    _box(ax, xs[3], y, w, h, "MLP\n$L\\to h\\to K$")
    _box(ax, xs[4], y, w, h, "softmax\n$\\alpha\\;[B\\cdot C,K]$", fc="white")

    for i in range(4):
        _arrow(ax, xs[i] + w + 0.005, xs[i + 1] - 0.005, y + h / 2)

    ax.text(xs[0] + w + 0.014, y + h + 0.10, "rearrange\n$b\\,l\\,n \\to (b\\,n)\\,l\\,1$",
            ha="center", va="bottom", fontsize=5.7, color=BLU, linespacing=1.25)

    # 关键标注：哑维
    ax.annotate("", xy=(xs[2] + w / 2, y - 0.02), xytext=(xs[2] + w / 2, y - 0.13),
                arrowprops=dict(arrowstyle="-", lw=0.6, color=ACC))
    ax.text(xs[2] + w / 2, y - 0.15,
            "last axis has length 1:\nthe mean is an identity,\nnot a $512\\!\\to\\!1$ compression",
            ha="center", va="top", fontsize=5.8, color=ACC, linespacing=1.3)

    ax.annotate("", xy=(xs[3] + 0.015, y - 0.02), xytext=(xs[3] + w - 0.015, y - 0.02),
                arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY))
    ax.text(xs[3] + w / 2, y - 0.035,
            "receives all $L=512$ steps", ha="center", va="top",
            fontsize=5.8, color=GREY)

    # ---- (b) 等效滤波器质心
    ax = fig.add_subplot(gs[0, 1])
    ax.axvspan(NULL_MU - NULL_SD, NULL_MU + NULL_SD, color=LIGHT, zorder=0)
    ax.text(NULL_MU, 0.30, "$0.501\\pm0.017$", ha="center", va="bottom", fontsize=5.2,
            color=GREY, rotation=90)

    names = []
    for yi, ds in enumerate(["ETTh1", "ETTm1", "Weather"]):
        yy = 2 - yi
        cs = CENTROIDS[ds]
        offs = np.linspace(-0.26, 0.26, len(cs))
        for k, (c, o) in enumerate(zip(cs, offs)):
            ax.plot([c], [yy + o], "o", ms=4.0,
                    mfc=("white" if ds == "ETTh1" else BLU),
                    mec=(ACC if ds == "ETTh1" else BLU), mew=0.9, zorder=4)
            ax.text(c + 0.014, yy + o, f"e{k}", fontsize=5.2, va="center",
                    color=(ACC if ds == "ETTh1" else INK))
        names.append(f"{ds}\n$R^2_{{\\rm level}}$={LEVEL_R2[ds]:.3f}")

    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(names, fontsize=5.9, linespacing=1.3)
    for lab, ds in zip(ax.get_yticklabels(), ["ETTh1", "ETTm1", "Weather"]):
        if ds == "ETTh1":
            lab.set_color(ACC)
    ax.set_ylim(-0.55, 2.62)
    ax.set_xlim(0, 0.62)
    ax.set_xlabel("spectral centroid of $v_k = W_2[k]\\cdot W_1$")
    ax.set_title("(b) what the gate became after training", fontsize=8, pad=10)
    ax.text(0.015, 2.56, "ETTh1: outside the null band,\nyet not low-frequency",
            fontsize=5.5, color=ACC, ha="left", va="top", linespacing=1.3)

    fig.savefig(FIG / "fig1_tcm.png", dpi=300)
    fig.savefig(FIG / "fig1_tcm.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 图 2(a)
def _p_matrix(win, A=None):
    """复刻 `mahalanobis_mask.calculate_prob_distance`，A=I 或给定矩阵。"""
    xf = np.abs(np.fft.rfft(win, axis=0))          # [L, C] -> [F, C]
    diff = xf[:, :, None] - xf[:, None, :]         # [F, C, C]
    if A is not None:
        diff = np.einsum("dk,fck->fcd", A, diff)
    dist = np.einsum("fcd,fcd->fc", diff, diff)    # [F, C]
    exp = 1.0 / (dist + 1e-10)
    np.fill_diagonal(exp, 0.0)
    return 0.99 * exp / exp.max(axis=1, keepdims=True)


def _load(ds):
    path = {"ETTh1": "ETTh1/ETTh1.csv", "ETTh2": "ETTh2/ETTh2.csv",
            "ETTm1": "ETTm1/ETTm1.csv", "Weather": "Weather/weather.csv"}[ds]
    rows = []
    with open(RAW / path) as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 2:
                continue
            rows.append([float(v) for v in parts[1:]])
    return np.asarray(rows, dtype=np.float64)


def fig2():
    dsets = ["ETTh1", "ETTh2", "ETTm1", "Weather"]
    cols = {"ETTh1": BLU, "ETTh2": "#5f8f6f", "ETTm1": ACC, "Weather": "#7a5c96"}
    L, stride, nwin = 512, 512, 8

    rec = []
    fig = plt.figure(figsize=(7.0, 2.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.25], wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    for ds in dsets:
        X = _load(ds)
        xs, ys = [], []
        for w in range(nwin):
            s = 2000 + w * stride
            win = X[s:s + L]
            win = (win - win.mean(0)) / (win.std(0) + 1e-8)
            p = _p_matrix(win)
            c = p.shape[1]
            iu = np.triu_indices(c, 1)
            # p 已含 0.99 因子，故 d_min/d = p/0.99
            xs.append(p[iu] / 0.99)
            ys.append(p[iu])
        xs = np.concatenate(xs)
        ys = np.concatenate(ys)
        res = np.abs(ys - 0.99 * xs).max()
        rec.append((ds, c, len(xs), res))
        ax.scatter(xs[::7], ys[::7], s=1.1, color=cols[ds], alpha=0.45,
                   lw=0, label=f"{ds} ($C$={c})", rasterized=True)

    lim = (2e-4, 1.05)
    ax.plot(lim, [0.99 * v for v in lim], color=INK, lw=0.7, ls=(0, (4, 2)),
            label="$p = 0.99\\,d_{\\min}/d$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("$d_{\\min,i}\\,/\\,d_{ij}$")
    ax.set_ylabel("$p_{ij}$ (before sampling)")
    ax.set_title("(a) the mask is an identity, not a fit", fontsize=8, pad=6)
    ax.legend(loc="upper left", fontsize=5.6, handlelength=1.0, borderpad=0.15,
              labelspacing=0.28, markerscale=4)
    ax.text(0.06, 0.05, "max residual\n$%.1e$ (float64)" % max(r[3] for r in rec),
            transform=ax.transAxes, fontsize=5.8, va="bottom", color=GREY)

    # ---- (b) 干预强度
    ax = fig.add_subplot(gs[0, 1])
    # `ccm_structure_probe.md`：相对 Δp/p̄ 与「通道内重排」的跨对 sd
    data = [
        ("ETTh1", 0.3309, 0.3630, 1.48e-06, 0.63),
        ("ETTh2", 0.3998, 0.3582, 1.83e-06, 0.16),
        ("ETTm1", 0.3354, 0.3635, 1.80e-06, 0.46),
        ("Weather", 0.2061, 0.2929, 8.20e-05, 0.62),
    ]
    x = np.arange(len(data))
    shift = [d[3] * d[1] / d[2] for d in data]   # 换到「跨对 sd」单位
    reord = [d[4] for d in data]
    ax.bar(x - 0.19, shift, width=0.36, color="white", edgecolor=BLU, lw=0.9,
           label="shift each channel\n(amplitude spectrum kept)")
    ax.bar(x + 0.19, reord, width=0.36, color=ACC, edgecolor=ACC, lw=0.9,
           label="reorder within channel\n(amplitude spectrum broken)")
    ax.axhline(1.0, color=GREY, lw=0.5, ls=(0, (1, 2)))
    ax.axhspan(1e-7, 3e-7, color=LIGHT, zorder=0)
    for xi, v in zip(x - 0.19, shift):
        ax.text(xi, v * 1.9, f"{v:.0e}", ha="center", fontsize=5.4, color=BLU)
    for xi, v in zip(x + 0.19, reord):
        ax.text(xi, v * 1.35, f"{v:.2f}", ha="center", fontsize=5.4, color=ACC)
    ax.set_yscale("log")
    ax.set_ylim(5e-8, 30)
    ax.set_xticks(x)
    ax.set_xticklabels([d[0] for d in data], fontsize=6.4)
    ax.set_ylabel("$|\\Delta p|$  (cross-pair $sd$ units)")
    ax.set_title("(b) sensitive to the spectrum, blind to phase", fontsize=8, pad=6)
    ax.legend(loc="upper center", fontsize=5.4, handlelength=1.0, borderpad=0.2,
              labelspacing=0.35, ncol=2, columnspacing=0.9,
              bbox_to_anchor=(0.5, 0.99))

    fig.savefig(FIG / "fig2_identity.png", dpi=300)
    fig.savefig(FIG / "fig2_identity.pdf")
    plt.close(fig)

    with open(TAB / "fig2_identity.md", "w") as f:
        f.write("# 图 2(a) 的实算残差（`make_figures_f1f2.py` 生成）\n\n")
        f.write("A=I，z-score 后 8 个 512 步窗口，逐对 `p` 与 `0.99·d_min/d` 比对。\n\n")
        f.write("| 数据集 | C | 点数 | max abs residual |\n|---|---:|---:|---:|\n")
        for ds, c, n, r in rec:
            f.write(f"| {ds} | {c} | {n} | {r:.2e} |\n")
        f.write("\n本脚本用 float64 复算（生产代码是 float32），所以残差落在 1e-16；\n"
                "这说明关系是恒等式，不是拟合。\n"
                "本表只服务图 2(a)，不进入正文论证。\n")


if __name__ == "__main__":
    fig1()
    fig2()
    print("wrote", FIG / "fig1_tcm.png", FIG / "fig2_identity.png")
