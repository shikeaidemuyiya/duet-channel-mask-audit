"""把"结构漂移"、"掩码本身值不值"和"先验增益"放进同一张表/同一张图。

问题
----
N4a 得到的是一个不舒服的结果：`sfix`（闭式静态谱先验）在真实数据上不赢 `duet`，
`plrd8`（可学习 Δ）在 ETTh1 赢、在 Weather/ETTm1 输。而合成构造上两者分别 −3.6% / −5.2%。

解释不能靠"哪个数据集更复杂"这种事后说法。这里放两个**都不是增益本身**的自变量：

1. `d_free` = （去掉掩码的 MSE − duet 的 MSE），同种子配对。
   **直接回答"这张掩码本身值不值钱"**，用的还是同一个模型、同一份数据。
2. `漂移比` = `probe_stationarity.py` 量的结构漂移，**模型无关、不看标签**：
   训练段前后两半平均配对结构之差 ÷ 随机重切的同统计量。
   ≈1 表示整段可由一张静态表概括。

两个自变量在四个数据源上并不共线（ETTh1 漂移大但掩码不值钱；Weather/ETTm1 漂移大
且掩码值钱），所以能分开看；但四个点就是四个点，不做拟合、不给 p 值，只报方向。

一个必须写明的读法
------------------
若 `Δ` 的增益与"真耦合强度"无关（R3b 的 β 扫描：β=0 与 β=1 逐位重合），
却与"掩码值不值钱"单调相关，那么它的作用就不是"找回耦合结构"，
而更接近"把一张有害的掩码部分抵消掉"。两面板图合起来就是这句话的全部证据。

用法
----
    python analyze_boundary.py
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
LOGS = os.path.join(PROJECT, "results", "logs")
TABLES = os.path.join(PROJECT, "results", "tables")
FIG = os.path.join(PROJECT, "results", "figures")


def load(*pats: str) -> list[dict]:
    rows = []
    for pat in pats:
        for p in sorted(glob.glob(os.path.join(LOGS, pat))):
            rows += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return rows


def paired_gain(rows: list[dict], arm: str, base: str = "duet") -> np.ndarray:
    """同种子配对的相对差（%），负 = 更好。"""
    b = {r["seed"]: r["test_mse"] for r in rows if r["mode"] == base}
    a = {r["seed"]: r["test_mse"] for r in rows if r["mode"] == arm}
    seeds = sorted(set(a) & set(b))
    return np.array([(a[s] - b[s]) / b[s] * 100 for s in seeds])


def main() -> int:
    mpath = os.path.join(TABLES, "stationarity_metrics.json")
    if not os.path.exists(mpath):
        print("先跑 probe_stationarity.py")
        return 1
    met = json.load(open(mpath, encoding="utf-8"))

    # 各数据源的日志：合成用 α=1/β=1 那一档（`base3` 提供 free 臂，duet 与 n12 逐位相同），
    # 真实各自一个文件（可多份合并）
    sources = {
        "synthetic": load("n12_s*.jsonl", "n2_sfix.jsonl", "base3.jsonl"),
        "ETTh1": load("real_ETTh1.jsonl", "real_ETTh1_s46.jsonl"),
        "ETTm1": load("real_ETTm1.jsonl"),
        "Weather": load("real_Weather.jsonl"),
        "Electricity": load("real_Electricity.jsonl"),
    }

    arms = ["sfix", "plrd8"]
    rows = []
    for name, rr in sources.items():
        if name not in met or not rr:
            continue
        rec = dict(name=name, drift=met[name]["drift_ratio"], rho1=met[name]["rho1"])
        ok = False
        for a in arms:
            g = paired_gain(rr, a)
            rec[a] = g
            ok = ok or len(g) > 0
        rec["dfree"] = paired_gain(rr, "free")
        if ok:
            rows.append(rec)

    rows.sort(key=lambda r: r["drift"])

    lines = ["# 增益的两个自变量：掩码值不值钱、结构漂不漂", "",
             "增益为同种子配对，相对 `duet`，**负 = 更好**。", "",
             "`d_free` = 去掉掩码相对 duet 的差（正 = 掩码本身有用）。"
             "`漂移比` = `probe_stationarity.py`（模型无关）：训练段前后两半平均配对结构之差"
             " ÷ 随机重切的同统计量，≈1 = 整段可由一张静态表概括。", "",
             "| 数据源 | d_free | 漂移比 | ρ(1) | `sfix` | `plrd8` |",
             "|---|---:|---:|---:|---|---|"]
    for r in rows:
        def cell(a):
            g = r.get(a, np.empty(0))
            if len(g) == 0:
                return "—"
            sd = f" ± {g.std(ddof=1):.2f}" if len(g) > 1 else ""
            return f"{g.mean():+.2f}{sd}（{int((g < 0).sum())}/{len(g)}）"
        df = r["dfree"]
        dfs = f"{df.mean():+.2f}" if len(df) else "—"
        lines.append(f"| {r['name']} | {dfs} | {r['drift']:.2f} | {r['rho1']:+.3f} | "
                     f"{cell('sfix')} | {cell('plrd8')} |")
    lines += ["", "括号内是\"赢 duet\"的种子数 / 总种子数。", ""]

    os.makedirs(TABLES, exist_ok=True)
    p = os.path.join(TABLES, "boundary_summary.md")
    open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- 图：两面板，两条候选自变量 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                             "axes.spines.right": False, "figure.dpi": 200})
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True)
        style = {"sfix": ("o", "#2b6cb0", "sfix (closed-form)"),
                 "plrd8": ("^", "#c2410c", "plrd8 (learned $\\Delta$)")}
        panels = (("dfree", "mask value: free − duet (%)",
                   "(a) tilt helps only where the mask is useless"),
                  ("drift", "structure drift ratio (model-free)",
                   "(b) ... and where structure is stationary"))
        for ax, (key, xlab, ttl) in zip(axes, panels):
            for a in arms:
                pts = []
                for r in rows:
                    if not len(r.get(a, np.empty(0))) or np.size(r[key]) == 0:
                        continue
                    xx = float(np.mean(r[key]))
                    pts.append((xx, float(r[a].mean()), r["name"]))
                if not pts:
                    continue
                mk, col, lab = style[a]
                ax.scatter([q[0] for q in pts], [q[1] for q in pts], marker=mk,
                           s=34, color=col, label=lab, zorder=5)
            # 每个数据源只标一次，挂在 plrd8 那个点上：两个臂的 x 相同，
            # 重复标注只会在 Weather 这种两臂几乎重合的地方糊成一团。
            for r in rows:
                if not len(r.get("plrd8", np.empty(0))) or np.size(r[key]) == 0:
                    continue
                ax.annotate(r["name"], (float(np.mean(r[key])), float(r["plrd8"].mean())),
                            xytext=(5, 4), textcoords="offset points", fontsize=6.4,
                            color="#444444")
            ax.axhline(0, color="k", lw=0.6, ls=":")
            ax.set_xlabel(xlab)
            ax.set_title(ttl, fontsize=8)
        axes[0].set_ylabel("MSE change vs duet (%)")
        axes[0].legend(frameon=False, fontsize=6.6, loc="upper left")
        fig.tight_layout()
        os.makedirs(FIG, exist_ok=True)
        fp = os.path.join(FIG, "fig_boundary.png")
        fig.savefig(fp, bbox_inches="tight")
        plt.close(fig)
        print("图 →", os.path.relpath(fp))
    except Exception as e:
        print("[warn] 图未生成：", repr(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
