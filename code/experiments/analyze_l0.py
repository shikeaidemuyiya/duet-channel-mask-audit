"""
L0 结果汇总：表 + 图

产出
----
results/tables/l0_summary.md      按 (alpha, beta) 汇总三臂的 MSE / 掐断率 / 门控准确率
results/figures/fig_l0_phase.png  三面板：(a) MSE vs α  (b) 相对增益 vs α  (c) 有效耦合被掐断率 vs α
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

ARMS = ["duet", "l0", "l0_oracle", "free"]
LABEL = {"duet": "DUET ($M \\perp z$)", "l0": "DUET + L0 (learned $z$)",
         "l0_oracle": "DUET + L0 (oracle $z$)", "free": "mask-free (arch. ceiling)"}
COLOR = {"duet": "#4C6EF5", "l0": "#E8590C", "l0_oracle": "#C2255C", "free": "#868E96"}


def load(paths):
    rows = []
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                # 早期日志用的是错名（blocked_informative 实为"保留率"），在此归一
                if "blocked_informative" in r:
                    r["kept_informative"] = r.pop("blocked_informative")
                if "kept_noise" in r:
                    r["blocked_noise"] = r.pop("kept_noise")
                rows.append(r)
    return rows


def agg(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[key(r)].append(r)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", default=["../../results/logs/pilot3.jsonl"])
    ap.add_argument("--tag", default="l0")
    a = ap.parse_args()
    paths = [os.path.join(HERE, p) if not os.path.isabs(p) else p for p in a.logs]
    rows = load(paths)
    seen, uniq = set(), []
    for r in rows:
        k = (r["alpha"], r["beta"], r["seed"], r["mode"])
        if k not in seen:
            seen.add(k); uniq.append(r)
    rows = uniq
    if not rows:
        raise SystemExit("没有读到任何结果")

    os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)

    cells = agg(rows, lambda r: (r["alpha"], r["beta"]))
    alphas = sorted({r["alpha"] for r in rows})
    betas = sorted({r["beta"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})

    # 按 (alpha, beta, seed, mode) 建索引，用于种子配对的相对增益
    idx = {}
    for r in rows:
        idx[(r["alpha"], r["beta"], r["seed"], r["mode"])] = r["test_mse"]

    def paired_rel(alpha, beta, arm):
        """只用两臂都存在的种子做配对，再平均，避免不同种子集混算。"""
        vals = []
        for sd in seeds:
            b = idx.get((alpha, beta, sd, "duet"))
            v = idx.get((alpha, beta, sd, arm))
            if b is not None and v is not None:
                vals.append((v - b) / b * 100)
        return (np.mean(vals), len(vals)) if vals else (np.nan, 0)

    # ---------- 表 ----------
    L = ["# L0 诊断结果汇总", "",
         f"- 运行数：{len(rows)}；种子：{seeds}；α：{alphas}；β：{betas}",
         "- MSE 为逐通道标准化后的测试 MSE，越低越好；同一单元格内各臂看到完全相同的窗。",
         "- `相对 DUET` 为**种子配对**后取平均（只用两臂同时存在的种子），括号内为配对数。",
         "- `有效对保留`：真实存在耦合的通道对中被保留的比例，越高越好。",
         "- `噪声对掐断`：无耦合对中被屏蔽的比例，用以判断是否在去噪。",
         "- `门控准确率`：逐通道门控与真实机制的最优置换匹配（0.5≈随机）。",
         ""]
    for beta in betas:
        L += [f"## β = {beta}", "",
              "| α | 臂 | MSE (mean±range) | 相对 DUET | n | 有效对保留 | 噪声对掐断 | 门控准确率 | 参数 |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        for alpha in alphas:
            cell = cells.get((alpha, beta), [])
            by = agg(cell, lambda r: r["mode"])
            for arm in ARMS:
                if arm not in by:
                    continue
                m = np.array([r["test_mse"] for r in by[arm]])
                rng = (m.max() - m.min()) / 2 if len(m) > 1 else 0.0
                rel, npaired = paired_rel(alpha, beta, arm)
                rel_s = "—" if np.isnan(rel) else f"{rel:+.2f}% ({npaired})"
                ki = np.mean([r.get("kept_informative", np.nan) for r in by[arm]])
                bn = np.mean([r.get("blocked_noise", np.nan) for r in by[arm]])
                ga = np.mean([r["gate_acc"] for r in by[arm]])
                prm = int(np.mean([r["n_params"] for r in by[arm]]))
                L.append(f"| {alpha} | {LABEL[arm]} | {m.mean():.4f} ± {rng:.4f} | {rel_s} "
                         f"| {len(m)} | {ki:.2f} | {bn:.2f} | {ga:.2f} | {prm:,} |")
        L.append("")

    # 安慰剂臂单独成表（若日志里存在）
    shuf = sorted({r["mode"] for r in rows if "shuffle" in r["mode"]})
    if shuf:
        L += ["## 安慰剂：z 跨通道随机置换", "",
              "置换保留 z 的边际分布、破坏「通道 ↔ 机制」的对齐。若增益来自逐对交互，置换后应基本丢失。",
              "", "| α | 臂 | MSE | 相对 DUET | 有效对保留 |", "|---:|---|---:|---:|---:|"]
        for alpha in alphas:
            for arm in ["duet"] + shuf + (["l0_oracle"] if "l0_oracle" in {r["mode"] for r in rows} else []):
                v = [r for r in rows if r["alpha"] == alpha and r["mode"] == arm]
                if not v:
                    continue
                m = np.mean([r["test_mse"] for r in v])
                rel, n = paired_rel(alpha, betas[-1], arm)
                ki = np.mean([r.get("kept_informative", np.nan) for r in v])
                L.append(f"| {alpha} | {arm} | {m:.4f} | {'—' if np.isnan(rel) else f'{rel:+.2f}% ({n})'} | {ki:.2f} |")
        L.append("")

    # ---------- 图 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    beta_plot = 1.0 if 1.0 in betas else betas[-1]

    ax = axes[0]
    for arm in ARMS:
        ys, es = [], []
        for alpha in alphas:
            v = [r["test_mse"] for r in cells.get((alpha, beta_plot), []) if r["mode"] == arm]
            ys.append(np.mean(v) if v else np.nan)
            es.append((np.max(v) - np.min(v)) / 2 if len(v) > 1 else 0.0)
        if np.sum(~np.isnan(ys)) < 2:
            continue
        ax.errorbar(alphas, ys, yerr=es, marker="o", capsize=3, label=LABEL[arm],
                    color=COLOR[arm], lw=1.8)
    ax.set_xlabel(r"asynchrony $\alpha$"); ax.set_ylabel("test MSE (normalized)")
    ax.set_title(f"(a) test MSE  [$\\beta$={beta_plot}]", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=.25)

    ax = axes[1]
    gain = []
    for alpha in alphas:
        d = [r["test_mse"] for r in cells.get((alpha, beta_plot), []) if r["mode"] == "duet"]
        orc = [r["test_mse"] for r in cells.get((alpha, beta_plot), []) if r["mode"] == "l0_oracle"]
        l0 = [r["test_mse"] for r in cells.get((alpha, beta_plot), []) if r["mode"] == "l0"]
        fr = [r["test_mse"] for r in cells.get((alpha, beta_plot), []) if r["mode"] == "free"]
        gain.append([(np.mean(d) - np.mean(orc)) / np.mean(d) * 100 if d and orc else np.nan,
                     (np.mean(d) - np.mean(l0)) / np.mean(d) * 100 if d and l0 else np.nan,
                     (np.mean(d) - np.mean(fr)) / np.mean(d) * 100 if d and fr else np.nan])
    gain = np.array(gain)
    ax.plot(alphas, gain[:, 0], marker="D", color=COLOR["l0_oracle"], label="L0 (oracle $z$)")
    ax.plot(alphas, gain[:, 1], marker="s", color=COLOR["l0"], label="L0 (learned $z$)")
    ax.plot(alphas, gain[:, 2], marker="^", color=COLOR["free"], ls="--", label="mask-free")
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel(r"asynchrony $\alpha$"); ax.set_ylabel("relative MSE reduction (%)")
    ax.set_title("(b) relative gain over DUET", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=.25)

    ax = axes[2]
    for arm in ARMS:
        ys = []
        for alpha in alphas:
            v = [r["kept_informative"] for r in cells.get((alpha, beta_plot), []) if r["mode"] == arm]
            ys.append(np.mean(v) if v else np.nan)
        if np.sum(~np.isnan(ys)) < 2:
            continue
        ax.plot(alphas, ys, marker="o", color=COLOR[arm], lw=1.8, label=LABEL[arm])
    ax.set_xlabel(r"asynchrony $\alpha$"); ax.set_ylabel("informative pairs RETAINED (higher = better)")
    ax.set_title("(c) coupling pairs retained by mask", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=.25)

    fig.tight_layout()
    out_png = os.path.join(FIG, f"fig_{a.tag}_phase.png")
    fig.savefig(out_png, dpi=200)
    L += [f"![phase]({os.path.relpath(out_png, TAB)})", ""]

    out_md = os.path.join(TAB, f"{a.tag}_summary.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("写入", out_md)
    print("写入", out_png)


if __name__ == "__main__":
    main()
