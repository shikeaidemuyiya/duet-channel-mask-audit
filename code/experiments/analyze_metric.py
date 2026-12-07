"""L1（距离度量）结果汇总。

产出
----
results/tables/m_metric_summary.md
results/figures/fig_metric_a1.png

读法
----
三个差值把增益拆开，任何一步都不能省：
    Δ1 = msoft − duet      去掉 0/1 采样（确定性软掩码），机制未介入
    Δ2 = mpair − msoft     在**距离**上加机制对倾斜 g_ij（2K+1 参数）
    Δ3 = mlr   − mpair     再加机制门控的低秩度量 M（完整 L1）
若 Δ1 就吃掉了大部分差距，"掩码有害"的原因是采样噪声而非机制缺失；
若 Δ2/Δ3 才有效，说明交互项确实需要换空间/换参数化。
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")

ORDER = ["duet", "free", "msoft", "mpair", "mpair_ss", "mpair_ss_shuffle",
         "mpair_oracle_p12", "mpair_oracle_p5", "mpair_oracle", "mlr", "mlr_ss", "mrat_ss"]
NOTE = {
    "duet": "官方：稀疏硬掩码 + 采样，$M\\perp z$",
    "free": "全 1 掩码（架构上限参照）",
    "msoft": "确定性软掩码，无机制（$A$ 不变）",
    "mpair": "距离上加 $g_{ij}$，$z$ 取自 MoE 门控",
    "mpair_ss": "距离上加 $g_{ij}$，$z$ 取自自监督路由器",
    "mpair_ss_shuffle": "安慰剂：$g_{ij}$ 照旧，但 $z$ 在通道间随机置换",
    "mpair_oracle_p12": "真值 $z$ + 12% 随机翻转（等效 0.88 准确率）",
    "mpair_oracle_p5": "真值 $z$ + 5% 随机翻转（等效 0.95 准确率）",
    "mpair_oracle": "真值 $z$（该形式的上界）",
    "mlr": "距离 $+g_{ij}+$ 低秩 $M$，$z$ 取自 MoE 门控",
    "mlr_ss": "距离 $+g_{ij}+$ 低秩 $M$（$h$ 无界），$z$ 取自自监督路由器",
    "mrat_ss": "距离 $+g_{ij}+$ 低秩 $M$（$h$ 夹到 $[0,1]$，真正的凸混合）",
}
COLOR = {"duet": "#4C6EF5", "free": "#868E96", "msoft": "#0CA678",
         "mpair": "#E8590C", "mpair_ss": "#C2255C", "mpair_ss_shuffle": "#ADB5BD",
         "mpair_oracle_p12": "#66A80F", "mpair_oracle_p5": "#2B8A3E",
         "mpair_oracle": "#1971C2", "mlr": "#7048E8",
         "mlr_ss": "#AE3EC9", "mrat_ss": "#F08C00"}


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    # 同一 (alpha,beta,seed,mode) 只保留最后一条（重跑覆盖）
    d = {}
    for r in rows:
        d[(r["alpha"], r["beta"], r["seed"], r["mode"])] = r
    return list(d.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="../../results/logs/metric_a1.jsonl")
    ap.add_argument("--tag", default="m_metric")
    ap.add_argument("--base", default="duet")
    ap.add_argument("--ceiling", default="free")
    a = ap.parse_args()
    path = os.path.join(HERE, a.log)
    rows = load(path)
    if not rows:
        raise SystemExit("没有读到结果")
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)

    cells = defaultdict(dict)
    for r in rows:
        cells[(r["alpha"], r["beta"], r["seed"])][r["mode"]] = r
    arms = [m for m in ORDER if any(m in c for c in cells.values())]

    def rel(x, base):
        return (x - base) / base * 100

    L = ["# L1：机制条件化的距离度量（$M_b$ 调制 Mahalanobis）", "",
         f"- 日志：`{os.path.basename(path)}`；{len(cells)} 个 (α,β,seed) 单元格，"
         f"共 {len({k[2] for k in cells})} 个种子。",
         "- MSE 为逐通道标准化后的测试 MSE，表中为**跨种子** mean±range；"
         "`相对 DUET` 与 `补回缺口` 为**种子配对**后平均（同一单元格内各臂看到完全相同的窗）。",
         "- `补回缺口` = (DUET − 臂)/(DUET − free)：把\"DUET 掩码造成的净损失\"补回了多少"
         "（100% = 追平不过滤）。这是**逐种子**缺口率的平均，某种子的 free 缺口很小时会超过 100%，"
         "此时看\"还差多少点\"比看百分比可靠。",
         "- 未做显著性检验；n=3 下 0.3% 量级的差异只应作方向判读。",
         ""]

    # ---------- 主表 ----------
    L += ["| 臂 | MSE (mean±range) | 相对 DUET | 补回缺口 | 平均 $p$ | $p>0.5$ 占比 | 有效对保留 | 噪声对掐断 "
          "| $\\rho$(掩码,W) | 门控准确率 | 掩码参数 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in arms:
        rs = [c[m] for c in cells.values() if m in c]
        mse = np.mean([r["test_mse"] for r in rs])
        rng = (max(r["test_mse"] for r in rs) - min(r["test_mse"] for r in rs)) / 2 if len(rs) > 1 else 0.0
        lines = []
        for c in cells.values():
            if m in c and a.base in c:
                lines.append(rel(c[m]["test_mse"], c[a.base]["test_mse"]))
        d_rel = np.mean(lines) if lines else np.nan
        gaps = []
        for c in cells.values():
            if m in c and a.base in c and a.ceiling in c:
                den = c[a.base]["test_mse"] - c[a.ceiling]["test_mse"]
                if abs(den) > 1e-9:
                    gaps.append((c[a.base]["test_mse"] - c[m]["test_mse"]) / den * 100)
        gap = np.mean(gaps) if gaps else np.nan
        L.append(
            f"| `{m}` | {mse:.4f} ± {rng:.4f} | {d_rel:+.2f}% | "
            f"{'—' if np.isnan(gap) else f'{gap:.0f}%'} | "
            f"{np.mean([r['mask_density'] for r in rs]):.3f} | "
            f"{np.mean([r.get('mask_frac', np.nan) for r in rs]):.3f} | "
            f"{np.mean([r.get('kept_informative', np.nan) for r in rs]):.2f} | "
            f"{np.mean([r.get('blocked_noise', np.nan) for r in rs]):.2f} | "
            f"{np.mean([r.get('corr_mask_W', np.nan) for r in rs]):+.2f} | "
            f"{np.mean([r['gate_acc'] for r in rs]):.2f} | "
            f"{int(np.mean([r['mask_params'] if 'mask_params' in r else r['n_params'] for r in rs])):,} |")
    L += ["", "各臂含义：", ""]
    for m in arms:
        L.append(f"- `{m}`：{NOTE.get(m, '')}")
    L.append("")

    # ---------- 增益拆解 ----------
    L += ["## 增益拆解（逐单元格）", "",
          "| seed | duet | free | msoft | mpair | mpair_ss | mlr_ss | mrat_ss | Δ1=软掩码 | Δ2=距离交互 | Δ3=无界 M | Δ3′=凸 M |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (al, be, sd), c in sorted(cells.items()):
        g = lambda k: c[k]["test_mse"] if k in c else np.nan
        d1 = rel(g("msoft"), g("duet")) if "msoft" in c else np.nan
        d2 = rel(g("mpair_ss"), g("msoft")) if "mpair_ss" in c and "msoft" in c else np.nan
        d3 = rel(g("mlr_ss"), g("mpair_ss")) if "mlr_ss" in c and "mpair_ss" in c else np.nan
        d4 = rel(g("mrat_ss"), g("mpair_ss")) if "mrat_ss" in c and "mpair_ss" in c else np.nan
        f = lambda v: "—" if np.isnan(v) else f"{v:.4f}"
        fp = lambda v: "—" if np.isnan(v) else f"{v:+.2f}%"
        L.append(f"| {sd} | {f(g('duet'))} | {f(g('free'))} | {f(g('msoft'))} | "
                 f"{f(g('mpair'))} | {f(g('mpair_ss'))} | {f(g('mlr_ss'))} | {f(g('mrat_ss'))} | "
                 f"{fp(d1)} | {fp(d2)} | {fp(d3)} | {fp(d4)} |")
    L.append("")

    # ---------- 准确率-增益曲线 ----------
    curve = [m for m in ("mpair", "mpair_ss", "mpair_oracle_p12", "mpair_oracle_p5",
                         "mpair_oracle") if any(m in c for c in cells.values())]
    if len(curve) >= 3:
        L += ["## 准确率 → 增益（距离形式）", "",
              "同一形式、只换 $z$ 的准确率来源：从\"无机制\"(MoE 门控 0.53) 一路到真值 1.00。",
              "测的是这条曲线**有多陡**——它决定\"把 z 做准\"值不值得。", "",
              "| $z$ 来源 | 等效准确率 | MSE | 相对 DUET | 相对 msoft（只看倾斜的净贡献） |",
              "|---|---:|---:|---:|---:|"]
        for m in curve:
            rs = [c[m] for c in cells.values() if m in c]
            acc = np.mean([r["gate_acc"] for r in rs])
            mse = np.mean([r["test_mse"] for r in rs])
            r1 = [rel(c[m]["test_mse"], c["duet"]["test_mse"]) for c in cells.values() if m in c and "duet" in c]
            r2 = [rel(c[m]["test_mse"], c["msoft"]["test_mse"]) for c in cells.values() if m in c and "msoft" in c]
            L.append(f"| `{m}` | {acc:.2f} | {mse:.4f} | {np.mean(r1):+.2f}% | {np.mean(r2):+.2f}% |")
        L += ["", f"不过滤（`free`）的门槛是 {np.mean([rel(c['free']['test_mse'], c['duet']['test_mse']) for c in cells.values() if 'free' in c]):+.2f}%"
              "（相对 DUET）——曲线只有越过它，掩码才是净收益。", ""]

    # ---------- oracle / 安慰剂 ----------
    extra = [m for m in ("mpair_oracle", "mpair_ss_shuffle") if any(m in c for c in cells.values())]
    if extra:
        L += ["## 上界与安慰剂", "",
              "两条臂回答两个不同的问题：`mpair_oracle` 给出**该形式**在完美机制下的上界"
              "（若它明显好于 `mpair_ss`，瓶颈是 $z$ 的准确率；若只相当，瓶颈是形式本身）；"
              "`mpair_ss_shuffle` 保留 $z$ 的边际分布、破坏「通道↔机制」对齐，"
              "若增益在置换后基本消失，则增益来自逐对交互而非整体稀疏度。", "",
              "| 臂 | MSE | 相对 DUET | 相对 msoft | 补回缺口 |", "|---|---:|---:|---:|---:|"]
        for m in ["duet", "free", "msoft"] + extra:
            rs = [c[m] for c in cells.values() if m in c]
            if not rs:
                continue
            mse = np.mean([r["test_mse"] for r in rs])
            r1 = [rel(c[m]["test_mse"], c["duet"]["test_mse"]) for c in cells.values() if m in c and "duet" in c]
            r2 = [rel(c[m]["test_mse"], c["msoft"]["test_mse"]) for c in cells.values() if m in c and "msoft" in c]
            gp = [(c["duet"]["test_mse"] - c[m]["test_mse"]) /
                  (c["duet"]["test_mse"] - c["free"]["test_mse"]) * 100
                  for c in cells.values() if m in c and "duet" in c and "free" in c]
            L.append(f"| `{m}` | {mse:.4f} | {np.mean(r1):+.2f}% | "
                     f"{'—' if not r2 else f'{np.mean(r2):+.2f}%'} | "
                     f"{'—' if not gp else f'{np.mean(gp):.0f}%'} |")
        L.append("")

    # ---------- 学到的参数 ----------
    learned = [m for m in arms if any(("w_sym" in c.get(m, {}) or "h_b" in c.get(m, {}))
                                      for c in cells.values())]
    if learned:
        L += ["## 学到的交互参数", "",
              "| 臂 | $w_{sym}$ | $w_{lin}$ | $b$ | $h_b$ | $h_{sym}$ | $h_{lin}$ | $|h|$ 均值 | $\\|M\\|_F$ |",
              "|---|---|---|---:|---:|---|---|---:|---:|"]
        for m in learned:
            rs = [c[m] for c in cells.values() if m in c]
            ws = np.mean([r["w_sym"] for r in rs if "w_sym" in r], axis=0)
            wl = np.mean([r["w_lin"] for r in rs if "w_lin" in r], axis=0)
            b = np.mean([r.get("b", np.nan) for r in rs])
            hb = np.mean([r.get("h_b", np.nan) for r in rs])
            hs = [r["h_sym"] for r in rs if "h_sym" in r]
            hl = [r["h_lin"] for r in rs if "h_lin" in r]
            ha = np.mean([r.get("h_absmean", np.nan) for r in rs])
            mf = np.mean([r.get("M_fro", np.nan) for r in rs])
            fs = lambda v: "—" if (v is None or np.isnan(np.mean(v))) else str(np.round(np.mean(v, 0), 3).tolist())
            L.append(f"| `{m}` | {np.round(ws, 3).tolist()} | {np.round(wl, 3).tolist()} | "
                     f"{b:+.3f} | {hb:+.3f} | {fs(hs) if hs else '—'} | {fs(hl) if hl else '—'} | "
                     f"{'—' if np.isnan(ha) else f'{ha:.3f}'} | "
                     f"{'—' if np.isnan(mf) else f'{mf:.3f}'} |")
        L += ["", "读法：$w_{sym}<0$ 表示\"机制相同的通道对，距离被拉近、更倾向保留\"——"
              "正是块结构（同块密、跨块疏）的符号。$b$、$h_b$ 的常数部分会被 $p$ 的 max 归一化"
              "精确抵消，只有**跨对变化**的那部分才改变掩码结构，常数项只剩温度作用。", ""]

    # ---------- 图 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.6))
    ax = axes[0]
    rels = []
    for m in arms:
        v = [rel(c[m]["test_mse"], c[a.base]["test_mse"])
             for c in cells.values() if m in c and a.base in c]
        rels.append(np.mean(v) if v else np.nan)
    bars = ax.bar(range(len(arms)), rels, color=[COLOR.get(m, "#495057") for m in arms])
    ax.axhline(0, color="k", lw=.8)
    for i, v in enumerate(rels):
        if not np.isnan(v):
            ax.text(i, v + (0.06 if v >= 0 else -0.12), f"{v:+.2f}%", ha="center", fontsize=8)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(arms, rotation=20, fontsize=8)
    ax.set_ylabel("MSE change vs DUET (%)")
    ax.set_title("(a) relative test MSE", fontsize=10)
    ax.grid(axis="y", alpha=.25)
    fin = [v for v in rels if not np.isnan(v)]
    if fin:
        ax.set_ylim(min(fin) - 0.75, max(fin) + 0.55)

    ax = axes[1]
    for m in arms:
        rs = [c[m] for c in cells.values() if m in c]
        x = np.mean([r.get("mask_density") for r in rs])
        y = np.mean([r["test_mse"] for r in rs])
        ax.scatter(x, y, s=42, color=COLOR.get(m, "#495057"), label=m, zorder=3)
    ax.set_xlabel("mean mask value $\\bar p$")
    ax.set_ylabel("test MSE")
    ax.set_title("(b) density vs error", fontsize=10)
    ax.legend(fontsize=7); ax.grid(alpha=.25)
    fig.tight_layout()
    png = os.path.join(FIG, f"fig_{a.tag}.png")
    fig.savefig(png, dpi=200)
    L += [f"![metric]({os.path.relpath(png, TAB)})", ""]

    md = os.path.join(TAB, f"{a.tag}_summary.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("写入", md)
    print("写入", png)
    print("\n".join(L[:26]))


if __name__ == "__main__":
    main()
