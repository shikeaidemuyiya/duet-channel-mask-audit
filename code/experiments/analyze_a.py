"""
A 阶段汇总：两张曲线 + 三张表。

这两张图是 A 阶段全部结论的载体：
  (a) 密度—增益曲线：固定全局偏置（无任何结构）就能拿到 −1.9%，
      而两个"学到的交互项"恰好落在这条曲线上 -> 交互项退化成密度旋钮。
  (b) 准确率—增益曲线：机制条件化的结构增益随标签准确率陡降，
      0.88 只值 −1.7%，0.75 只剩 −0.76%。

用法：python analyze_a.py
"""

from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOGS = os.path.join(ROOT, "results", "logs")
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")

LABEL = {
    "duet": "DUET ($M\\perp z$)",
    "free": "mask-free",
    "bias": "learned global bias",
    "bias_m3": "bias $b{=}{-}3$",
    "bias_m1": "bias $b{=}{-}1$",
    "bias_p1": "bias $b{=}{+}1$",
    "bias_p2": "bias $b{=}{+}2$",
    "bias_p4": "bias $b{=}{+}4$",
    "l0_oracle": "oracle $z$",
    "l0_oracle_p05": "oracle $z$, 5% flips",
    "l0_oracle_p12": "oracle $z$, 12% flips",
    "l0_oracle_p25": "oracle $z$, 25% flips",
    "l0_ss": "L0 + self-sup. $z$",
    "l0_ss_hard": "L0 + self-sup. $z$ (hard)",
    "dcc": "DCC (continuous)",
    "ddcc": "DCC on dense base",
}


def load(paths):
    rows, seen = [], set()
    for p in paths:
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if "mode" not in r or "test_mse" not in r:
                continue          # 非本实验的日志（如路由器单训）
            if "blocked_informative" in r:          # 早期日志的错名，归一
                r["kept_informative"] = r.pop("blocked_informative")
            if "kept_noise" in r:
                r["blocked_noise"] = r.pop("kept_noise")
            # 清理：早期一次 free 臂被错映射成 l0（密度 0.48 而非 1.0），不可用
            if r["mode"] == "free" and r.get("mask_density", 1) < 0.99:
                continue
            k = (r["alpha"], r["beta"], r["seed"], r["mode"])
            if k in seen:
                continue
            seen.add(k)
            rows.append(r)
    return rows


def rel_to(base_mse, mse):
    return (mse - base_mse) / base_mse * 100


def main():
    # 显式白名单：只用固定版代码、固定 epoch 的正式实验日志。
    # （曾经用通配符，把早期跑到一半的 smoke/pilot 日志混了进来）
    files = [os.path.join(LOGS, f) for f in [
        "base3.jsonl",      # 三种子 duet / free / oracle
        "ss_clean.jsonl",   # 五臂统一口径（含 oracle_p12）
        "ss_ctrl.jsonl",    # 准确率曲线 p05 / p25 + 学习偏置
        "densweep.jsonl",   # 纯密度曲线
        "dcc2.jsonl",       # 连续描述子版
        "ddcc.jsonl",       # 稠密基底版
    ]]
    rows = load(files)
    if not rows:
        raise SystemExit("没有找到日志")
    # 只取 α=1（A 阶段全部在此格子上）
    rows = [r for r in rows if abs(r["alpha"] - 1.0) < 1e-9 and abs(r["beta"] - 1.0) < 1e-9]

    by = {(r["seed"], r["mode"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    modes = sorted({r["mode"] for r in rows})

    def base(seed):
        return by[(seed, "duet")]["test_mse"] if (seed, "duet") in by else None

    # 参考基线：每个种子上 duet 与 free 里更好的那个（free 在本数据上更好，必须报出来）
    def best_flat(seed):
        vals = [by[(seed, m)]["test_mse"] for m in ("duet", "free") if (seed, m) in by]
        return min(vals) if vals else None

    L = ["# A 阶段：自监督机制识别 —— 结果汇总", ""]
    L += [f"- 数据：合成机制切换数据，α=1（异步度最大）、β=1、L=96、H=12、C=24、K=2",
          f"- 全部数值为测试 MSE；相对值为**种子配对**后相对 DUET 的变化",
          f"- 可用种子：{seeds}", ""]

    # ---- 表 1：各臂 ----
    L += ["## 表 1  各臂对比（α=1）", "",
          "| 臂 | MSE（均值±半幅） | 相对 DUET | 相对 mask-free | 掩码密度 | 有效对保留 | 噪声对掐断 | 门控准确率 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ["duet", "free", "bias", "l0_ss", "dcc", "ddcc",
              "l0_oracle_p25", "l0_oracle_p12", "l0_oracle_p05", "l0_oracle"]:
        v = [by[(s, m)] for s in seeds if (s, m) in by]
        if not v:
            continue
        mse = np.array([r["test_mse"] for r in v])
        rel = np.mean([rel_to(base(r["seed"]), r["test_mse"]) for r in v])
        relf = np.mean([rel_to(by[(r["seed"], "free")]["test_mse"], r["test_mse"])
                        for r in v if (r["seed"], "free") in by])
        rng = (mse.max() - mse.min()) / 2 if len(mse) > 1 else 0.0
        L.append(f"| {LABEL.get(m, m)} | {mse.mean():.4f} ± {rng:.4f} | {rel:+.2f}% "
                 f"| {relf:+.2f}% | {np.mean([r['mask_density'] for r in v]):.2f} "
                 f"| {np.mean([r['kept_informative'] for r in v]):.2f} "
                 f"| {np.mean([r['blocked_noise'] for r in v]):.2f} "
                 + ("| — |" if m in ("dcc", "ddcc") else
                    f"| {np.mean([r['gate_acc'] for r in v]):.2f} |"))
    L.append("")

    # ---- 表 2：密度曲线 ----
    dens = []
    for m in modes:
        if not (m.startswith("bias_") or m in ("bias", "free", "duet")):
            continue
        v = [by[(sd, m)] for sd in seeds if (sd, m) in by]
        if not v:
            continue
        dens.append((np.mean([r["mask_density"] for r in v]), m,
                     np.mean([rel_to(base(r["seed"]), r["test_mse"]) for r in v])))
    if dens:
        L += ["## 表 2  纯密度曲线（固定全局偏置，无任何结构）", "",
              "只给掩码一个常数 logit 偏置，与机制无关。曲线单调，说明本数据上"
              "掩码越稀越差；两个学习臂正好落在这条曲线上。", "",
              "| 臂 | 掩码密度 | 相对 DUET |", "|---|---:|---:|"]
        for d, m, rel in sorted(dens):
            L.append(f"| {LABEL.get(m, m)} | {d:.2f} | {rel:+.2f}% |")
        L.append("")

    # ---- 表 3：准确率曲线 ----
    curve = []
    for m, acc in [("l0_oracle", 1.00), ("l0_oracle_p05", 0.95),
                   ("l0_oracle_p12", 0.88), ("l0_oracle_p25", 0.75)]:
        v = [by[(s, m)] for s in seeds if (s, m) in by]
        if v:
            curve.append((acc, np.mean([rel_to(base(r["seed"]), r["test_mse"]) for r in v])))
    if curve:
        L += ["## 表 3  准确率—增益曲线（oracle 标签按比例翻转）", "",
              "| 标签准确率 | 相对 DUET |", "|---:|---:|"]
        for a, r in curve:
            L.append(f"| {a:.2f} | {r:+.2f}% |")
        # 只有带离散机制的臂才有"准确率"这个横坐标；DCC 两臂无离散标签，
        # 不放进本表（它们的门控准确率是 DUET 自己的，填进来会误导）。
        for m in ("l0_ss",):
            v = [by[(s, m)] for s in seeds if (s, m) in by]
            if v:
                acc = np.mean([r["gate_acc"] for r in v])
                rel = np.mean([rel_to(base(r["seed"]), r["test_mse"]) for r in v])
                L.append(f"| {acc:.2f}（{LABEL.get(m, m)}） | {rel:+.2f}% |")
        L.append("")

    os.makedirs(TAB, exist_ok=True)
    out_md = os.path.join(TAB, "a_summary.md")
    open(out_md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    if dens:
        dd = sorted([(d, r) for d, m, r in dens if m.startswith("bias_") or m == "free"])
        if dd:
            ax.plot([x for x, _ in dd], [y for _, y in dd], "o-", color="#4C6EF5",
                    lw=1.8, ms=5, label="global bias only (no structure)")
    for m, mk, c in [("l0_ss", "s", "#E8590C"), ("dcc", "^", "#2F9E44"),
                     ("ddcc", "v", "#9C36B5"), ("l0_oracle", "D", "#C2255C")]:
        v = [by[(s, m)] for s in seeds if (s, m) in by]
        if v:
            ax.scatter(np.mean([r["mask_density"] for r in v]),
                       np.mean([rel_to(base(r["seed"]), r["test_mse"]) for r in v]),
                       marker=mk, s=70, color=c, zorder=5, label=LABEL.get(m, m))
    ax.axhline(0, color="k", lw=0.6, ls=":")
    ax.set_xlabel("mask density")
    ax.set_ylabel("MSE change vs DUET (%)")
    ax.set_title("(a) structure vs density", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[1]
    if curve:
        ax.plot([a for a, _ in curve], [r for _, r in curve], "D-", color="#C2255C",
                lw=1.8, ms=6, label="oracle $z$ with label noise")
    v = [by[(s, "l0_ss")] for s in seeds if (s, "l0_ss") in by]
    if v:
        ax.scatter(np.mean([r["gate_acc"] for r in v]),
                   np.mean([rel_to(base(r["seed"]), r["test_mse"]) for r in v]),
                   marker="s", s=70, color="#E8590C", zorder=5,
                   label="self-supervised router")
    v = [by[(s, "free")] for s in seeds if (s, "free") in by]
    if v:
        ax.axhline(np.mean([rel_to(base(r["seed"]), r["test_mse"]) for r in v]),
                   color="#868E96", ls="--", lw=1.2, label="mask-free")
    ax.axhline(0, color="k", lw=0.6, ls=":")
    ax.set_xlabel("mechanism-label accuracy")
    ax.set_ylabel("MSE change vs DUET (%)")
    ax.set_title("(b) accuracy is the bottleneck", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    out_png = os.path.join(FIG, "fig_a_two_curves.png")
    fig.savefig(out_png, dpi=200)
    print(f"\n-> {out_md}\n-> {out_png}")


if __name__ == "__main__":
    main()
