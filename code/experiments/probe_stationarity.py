"""探针：通道对结构到底有多"平稳"——决定静态先验该占多大权重。

为什么需要这个探针
------------------
R3b 在合成构造上得 `sfix`（静态配对先验）零参数 −3.6%，而在真实数据上同一个臂
几乎没有增益。两条结论不矛盾，它们各自处在一根 λ 轴的两端：

    Δ_ij(b) = gate · [ λ · Ẑ_ij  +  (1−λ) · Ẑ_ij(b) ]

λ=1 是"结构整段不变"的世界，取时间平均无损，静态最优；
λ=0 是"结构逐窗变化"的世界，平均把真信号抹掉。
真实数据落在哪里，不该靠猜，更不该由"哪个臂赢了"反推。这里量的是**结构本身的
时间变化**，与任何模型、任何训练都无关。

两个量
------
单位统一用**不重叠块**：把训练段切成首尾相接、长度 Lb 的块，
每块算一个结构向量 Z（通道对上三角的标准化频谱相似度）。块与块不共享样本，
所以估计噪声独立——这是后面所有判断的基础。

1. **持续性 ρ(gap)**：间隔 gap 个块的两块之间，结构向量的逐对相关（对块取平均）。
   真结构恒定 ⟹ E[ρ]=0；真结构变化慢于一个块 ⟹ 相邻块共享同一份真结构 ⟹ ρ>0。
   **正负号本身就是判据**，不需要阈值；衰减到 0 的位置就是结构的"记忆长度"。

2. **漂移比**：训练段按时间对半切，比较两半的平均结构图案。
   零分布由随机重切给出（同一批块，打乱时间顺序），剩下的只有估计噪声。
   `漂移比 = 实测差 / 置换均值`，≈1 表示"两半的差别跟随机分组没区别"，
   即整段可以用一张静态表概括；≫1 表示时间上的确有系统差异。
   **这个量的定义正好等于 `sfix` 的前提**：静态表要能概括整个训练段。
   注意它天然随训练段长度增长（更长的段有更多慢变），这不是混淆，
   而是定义的一部分——静态表本来就要概括更长的段。

两个量都不涉及标签、不涉及模型，所以不能被"哪个臂赢了"循环论证。

用法
----
    python probe_stationarity.py
    python probe_stationarity.py --datasets ETTh1 --lb 32
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

OUT_TAB = os.path.join(HERE, "..", "..", "results", "tables")
OUT_FIG = os.path.join(HERE, "..", "..", "results", "figures")

LAG_MULT = (1, 2, 4, 8, 16, 32)
N_PERM = 200
MAX_BLOCKS = 300


def block_z(seg: np.ndarray, lb: int, max_blocks: int = MAX_BLOCKS):
    """把 [T, C] 序列切成不重叠块，逐块算结构向量。返回 (Z[n, P], 块数)。

    Z 的定义与 ShrinkBlendMask._window_z 同式（频谱余弦相似度、逐块标准化、不含对角），
    只是块长换成 lb。
    """
    n = min(len(seg) // lb, max_blocks)
    if n < 8:
        raise ValueError(f"可用块数只有 {n}，太小（段长 {len(seg)}，块长 {lb}）")
    b = seg[: n * lb].reshape(n, lb, -1).astype(np.float32)      # [n, lb, C]
    a = np.abs(np.fft.rfft(b, axis=1))                           # [n, F, C]
    a /= (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    S = np.einsum("nfc,nfd->ncd", a, a)                          # [n, C, C]
    iu = np.triu_indices(S.shape[1], 1)
    v = S[:, iu[0], iu[1]]                                       # [n, P]
    mu = v.mean(axis=1, keepdims=True)
    sd = v.std(axis=1, keepdims=True) + 1e-9
    return (v - mu) / sd, n


def rowcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """逐行 Pearson 相关（a、b 同形状 [m, P]）。"""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1)) + 1e-12
    return num / den


def persistence(Z: np.ndarray) -> dict[int, tuple[float, float]]:
    """ρ(块间隔)：返回 {间隔块数: (均值, 标准误)}。块不重叠 ⟹ 零假设下 E[ρ]=0。"""
    n = len(Z)
    out = {}
    for g in LAG_MULT:
        if n - 2 * g < 10:          # 至少 10 对，保证标准误可估
            continue
        r = rowcorr(Z[: n - g], Z[g:])
        out[g] = (float(r.mean()), float(r.std(ddof=1) / np.sqrt(len(r))))
    return out


def drift_ratio(Z: np.ndarray, n_perm: int = N_PERM, seed: int = 0):
    """时间前后对半 vs 随机重切。返回 (实测, 置换均值, 漂移比, z)。"""
    n = len(Z)
    h = n // 2

    def stat(ia, ib):
        return float(np.abs(Z[ia].mean(axis=0) - Z[ib].mean(axis=0)).mean())

    real = stat(np.arange(h), np.arange(h, 2 * h))
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(n)
        null[i] = stat(p[:h], p[h: 2 * h])
    ratio = real / (null.mean() + 1e-12)
    z = (real - null.mean()) / (null.std(ddof=1) + 1e-12)
    return real, float(null.mean()), float(ratio), float(z)


def synth_segment(lb: int, n_blocks: int, seed: int = 1) -> np.ndarray:
    """R3b 用的那个合成构造（α=1, β=1, dwell=192），返回训练段原始矩阵 [T, C]。"""
    from synth.generator import MechDataConfig, generate

    T = n_blocks * lb + 4096
    d = generate(MechDataConfig(T=T, C=24, K=2, L=96, H=12,
                                alpha=1.0, beta=1.0, dwell=192, seed=seed))
    return d["x"][: n_blocks * lb]


def real_segment(name: str) -> np.ndarray:
    """真实数据训练段矩阵（已按训练段 mean/std 标准化，即模型实际看到的那个）。"""
    from data.tfb_loader import load, LoadSpec

    w = load(LoadSpec(name, seq_len=512, pred_len=96, max_train=None, max_eval=None))
    return w["train"]["x"].arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["ETTh1", "ETTm1", "Weather", "Electricity"])
    ap.add_argument("--lb", type=int, default=64, help="块长（时间步）")
    ap.add_argument("--blocks", type=int, default=200, help="每源最多用多少块")
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--out", default="stationarity_probe.md")
    a = ap.parse_args()

    sources = []
    if not a.no_synth:
        sources.append(("synthetic", synth_segment(a.lb, a.blocks)))
    for nm in a.datasets:
        sources.append((nm, real_segment(nm)))

    rows = []
    for nm, seg in sources:
        Z, n = block_z(seg, a.lb, a.blocks)
        per = persistence(Z)
        real, nul, ratio, z = drift_ratio(Z)
        span = n * a.lb
        # 归一化持续性：ρ(gap)/ρ(1)。同一个估计量、同一噪声水平，最短间隔当参照。
        # 结构完全不随时间变 ⟹ 该比值恒为 1；随时间变 ⟹ 单调低于 1。
        base = per[1][0] if 1 in per else float("nan")
        pern = {g: (v[0] / base, v[1] / base) for g, v in per.items()}
        rows.append(dict(name=nm, n=n, P=Z.shape[1], per=per, pern=pern, base=base,
                         span=span, ratio=ratio, z=z))
        print(f"{nm:<12} 块 {n:<4} 通道对 {Z.shape[1]:<6} 覆盖 {span:<6} 步  "
              f"ρ(1)={base:+.3f}  远端比 {pern[max(pern)][0]:+.2f}  "
              f"漂移比 {ratio:.2f} (z={z:+.1f})")
        del Z

    gaps = sorted({g for r in rows for g in r["per"]})
    lines = ["# 探针：通道对结构的时间变化（决定静态先验的权重）", "",
             f"单位：**不重叠块**，块长 `{a.lb}` 步。每块一个结构向量（通道对上三角的"
             "标准化频谱相似度），块间不共享样本 ⟹ 估计噪声独立。",
             "",
             "`ρ(1)` = 相邻（不重叠）块之间的结构相关。它**不是 0 基线**：两个独立噪声估计"
             "只要共享同一份真结构，相关就为正值。所以它同时充当该估计量的可靠性参照。",
             "",
             "`ρ(gap)/ρ(1)` = 归一的持续性，∈[0,1]。同一个估计量、同一噪声水平，"
             "所以**结构完全不随时间变 ⟹ 该比值恒为 1**；随时间变 ⟹ 单调低于 1。"
             "**这一列才是可以跨数据集比较的量。**",
             "",
             "`漂移比` = 训练段前后两半平均结构之差 ÷ 随机重切的同统计量。"
             "≈1 表示整段可由一张静态表概括（`sfix` 的前提成立）；≫1 表示时间上有系统差异。"
             "它不依赖任何归一化，用来交叉验证上面的曲线。",
             "",
             "| 数据源 | 块数 | 通道对 | 覆盖步数 | ρ(1) | "
             + " | ".join(f"ρ({g})/ρ(1)" for g in gaps[1:]) + " | 漂移比 | z |",
             "|---|---:|---:|---:|---:|" + "---|" * len(gaps[1:]) + "---:|---:|"]
    for r in rows:
        cells = []
        for g in gaps[1:]:
            if g in r["pern"]:
                m, se = r["pern"][g]
                cells.append(f"{m:+.2f} ± {se:.2f}")
            else:
                cells.append("—")
        lines.append(f"| {r['name']} | {r['n']} | {r['P']} | {r['span']} | "
                     f"{r['base']:+.3f} | " + " | ".join(cells)
                     + f" | {r['ratio']:.2f} | {r['z']:+.1f} |")
    lines += ["", "**未归一化的 ρ 原值**（可比性差，仅供核对）：", "",
              "| 数据源 | " + " | ".join(f"ρ({g})" for g in gaps) + " |",
              "|---|" + "---|" * len(gaps)]
    for r in rows:
        cells = []
        for g in gaps:
            if g in r["per"]:
                m, se = r["per"][g]
                cells.append(f"{m:+.3f} ± {se:.3f}")
            else:
                cells.append("—")
        lines.append(f"| {r['name']} | " + " | ".join(cells) + " |")
    lines += ["", f"置换次数 {N_PERM}；块长 {a.lb} 步，每源最多 {a.blocks} 块"
              "（覆盖步数不同是数据段本身长度不同）。", ""]

    os.makedirs(OUT_TAB, exist_ok=True)
    p = os.path.join(OUT_TAB, a.out)
    open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("表 →", os.path.relpath(p))

    # 机读版：给 analyze_boundary.py 用（增益 vs 漂移比）
    js = {r["name"]: dict(drift_ratio=r["ratio"], rho1=r["base"], z=r["z"],
                          blocks=r["n"], pairs=r["P"], span=r["span"],
                          lb=a.lb,
                          per_norm={str(g): v[0] for g, v in r["pern"].items()})
          for r in rows}
    jp = os.path.join(OUT_TAB, "stationarity_metrics.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(js, f, ensure_ascii=False, indent=2)
    print("指标 →", os.path.relpath(jp))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                             "axes.spines.right": False, "figure.dpi": 200})
        fig, ax = plt.subplots(figsize=(3.6, 2.6))
        cols = {"synthetic": "#888888", "ETTh1": "#2b6cb0",
                "Weather": "#d97706", "Electricity": "#b91c1c"}
        for r in rows:
            gs = sorted(r["pern"])
            xs = [g * a.lb for g in gs]
            ys = [r["pern"][g][0] for g in gs]
            es = [r["pern"][g][1] for g in gs]
            ax.errorbar(xs, ys, yerr=es, marker="o", ms=3, lw=1.1, capsize=2,
                        color=cols.get(r["name"], "k"),
                        label=f"{r['name']} (drift {r['ratio']:.1f}×)")
        ax.axhline(0, color="k", lw=0.6, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("block gap (steps, non-overlapping)")
        ax.set_ylabel("persistence $\\rho(gap)/\\rho(1)$")
        ax.set_title("pair structure persistence", fontsize=8.5)
        ax.legend(frameon=False, fontsize=6.6)
        fig.tight_layout()
        os.makedirs(OUT_FIG, exist_ok=True)
        fp = os.path.join(OUT_FIG, "fig_stationarity.png")
        fig.savefig(fp, bbox_inches="tight")
        plt.close(fig)
        print("图 →", os.path.relpath(fp))
    except Exception as e:      # 画图失败不影响表
        print("[warn] 图未生成：", repr(e))


if __name__ == "__main__":
    main()
