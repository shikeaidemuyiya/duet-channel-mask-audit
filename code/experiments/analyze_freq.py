"""频谱假说的直接检验：按"主频分组"而不是"机制标签"构造掩码。

为什么要两组数据
----------------
原生成器里主频是机制的确定性函数（`freqs=(0.062, 0.021)` 按 regime 取），
所以"用真值主频构造 z"与"用机制真值"是**同一个划分**——直接比会得到必然相等，
是同义反复而不是检验。

因此加了 `freq_by="channel"`：主频变成通道的常驻属性、与机制无关（平衡随机分配，
且用独立 rng，使主随机流不变——A/B 两组数据的 regime 与 W 逐位相同，唯一差别是 freq）。

两组数据上的四格
----------------
    A（freq 由 regime 决定）：oracle 与 foracle 必须逐位相同  <- 实现校验
    B（freq 与机制解耦）：
        foracle 仍高、oracle 掉   -> 频谱分组足够，"机制"标签本身不值钱
        oracle 仍高、foracle 掉   -> 价值来自机制的动力学（phi / 耦合符号）
        两者都掉                  -> 需要"机制与频谱一致"才成立
        两者都高                  -> 任何与生成对齐的二分都行（分组先验效应）

用法：python analyze_freq.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")


def load(paths):
    d = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                d[(r.get("freq_by", "regime"), r["alpha"], r["beta"],
                   r["seed"], r["mode"])] = r
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="../../results/logs/freq_[AB]_s*.jsonl")
    ap.add_argument("--tag", default="freq_hypothesis")
    ap.add_argument("--base", default="msoft")
    ap.add_argument("--beta", type=float, default=1.0,
                    help="只分析该 β 的单元格（β=0 的 B 组是频谱假说的推断检验）")
    a = ap.parse_args()

    rows = load(sorted(glob.glob(os.path.join(HERE, a.logs))))
    rows = {k: v for k, v in rows.items() if abs(k[2] - a.beta) < 1e-9}
    if not rows:
        raise SystemExit("没有读到 freq 日志")

    cells = defaultdict(dict)     # (data, seed) -> mode -> row
    for (fb, al, be, sd, mode), r in rows.items():
        cells[("A" if fb == "regime" else "B", sd)][mode] = r

    def ig(data, seed, mode):
        c = cells.get((data, seed), {})
        if mode not in c or a.base not in c:
            return np.nan
        return (c[a.base]["test_mse"] - c[mode]["test_mse"]) / c[a.base]["test_mse"] * 100

    def agg(data, mode, field):
        v = [cells[(data, s)][mode][field] for s in (1, 2, 3)
             if (data, s) in cells and mode in cells[(data, s)] and field in cells[(data, s)][mode]]
        return (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0) if v else (np.nan, np.nan)

    arms = ["duet", "free", "msoft", "mpair_oracle", "mpair_foracle"]
    L = [f"# 频谱假说的直接检验：主频标签 vs 机制标签（β={a.beta:g}）", "",
         "- 两组数据：**A** = 主频由机制决定（原设定）；**B** = 主频是通道常驻属性、"
         "与机制解耦（平衡随机分配）。",
         "- 两组数据同 seed 下 `regime` 与 `W` **逐位相同**，唯一差别是振荡主频——"
         "所以 A/B 的差异只能归因于频率结构。",
         "- `IG` = (msoft − 臂)/msoft × 100，同 seed 配对后平均（n=3）。",
         "- `acc*` = `gate_acc_oracle`，即 $z$ 相对**注入源**的准确率；`foracle` 臂在 B 上"
         "相对主频组，`oracle` 臂相对机制标签。",
         ""]

    L += ["| 臂 | A MSE | A IG | A acc* | B MSE | B IG | B acc* |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for m in arms:
        line = f"| `{m}` |"
        for data in ("A", "B"):
            mse, _ = agg(data, m, "test_mse")
            if m == a.base:
                line += " {:.4f} | 0.00% |".format(mse)
                line += " {:.2f} |".format(agg(data, m, "gate_acc")[0])
            else:
                igs = [ig(data, s, m) for s in (1, 2, 3)]
                igs = [v for v in igs if not np.isnan(v)]
                acc, _ = agg(data, m, "gate_acc_oracle")
                line += " {:.4f} | **{:+.2f}%** | {:.2f} |".format(
                    mse, np.mean(igs) if igs else np.nan, acc)
        L.append(line[:-1] + " |")
    L.append("")

    # ---------- 四格 ----------
    core = {"A": "regime", "B": "channel"}
    L += ["## 四格：机制标签 vs 主频标签", "",
          "| 数据 | 机制标签 `oracle` | 主频标签 `foracle` | 差（机制 − 主频） |",
          "|---|---:|---:|---:|"]
    g = {}
    for data in ("A", "B"):
        io = [ig(data, s, "mpair_oracle") for s in (1, 2, 3)]
        iff = [ig(data, s, "mpair_foracle") for s in (1, 2, 3)]
        io_m, iff_m = np.mean(io), np.mean(iff)
        g[data] = (io_m, iff_m)
        L.append(f"| {data}（{core[data]}） | {io_m:+.2f}% | {iff_m:+.2f}% | "
                 f"{io_m - iff_m:+.2f} |")
    L.append("")

    ioA, ifA = g["A"]
    ioB, ifB = g["B"]
    ok = abs(ioA - ifA) < 0.15
    L += ["## 判读", ""]
    L += [f"**（1）实现校验**：A 组上 `oracle` 与 `foracle` 差 "
          f"{ioA - ifA:+.2f} 点" + ("（< 0.15，通过——两者在 A 上本来就是同一划分）"
                                    if ok else "（**失败**：A 上两者应等价，检查 oracle_key 通路）") + "。", ""]

    L += [f"**（2）解耦后的 B 组**：机制标签 {ioB:+.2f}%，主频标签 {ifB:+.2f}%。", ""]
    if ifB > 1.5 and ioB < 0.5:
        L += ["**频谱假说成立。** 把主频从机制里抽走之后，机制标签的增益消失，"
              "而按通道常驻主频分组仍能拿到大部分增益——机制项真正用到的是"
              "**频谱分组**，不是\"哪个通道处于哪个机制\"。"]
    elif ioB > 1.5 and ifB < 0.5:
        L += ["**机制假说成立、频谱假说被否。** 主频与机制解耦后，按主频分组失效，"
              "按机制分组仍有效——增益来自机制相关的动力学差异（$\\phi$ 与耦合符号），"
              "不是频谱本身。"]
    elif ioB > 1.5 and ifB > 1.5:
        L += ["**两者都有效。** 解耦后两种划分各自都能拿到增益，说明增益对"
              "\"与数据生成对齐的通道二分\"并不挑剔——这更像**分组先验**效应，"
              "而非某种特定的物理量；需要再加一个\"与生成无关的二分\"安慰剂来定位。"]
    else:
        L += ["**两者都失效。** 解耦后两种划分都拿不到增益，说明增益要求"
              "\"机制标签与频谱分组是同一件事\"——机制项利用的是两者的**一致性**，"
              "拆开后任一方都不足以单独支撑。"]
    L.append("")

    out = os.path.join(TAB, f"{a.tag}_summary.md")
    os.makedirs(TAB, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {out}")

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = ["A: mechanism\n(freq tied to regime)", "A: frequency\n(same split)",
                  "B: mechanism\n(freq decoupled)", "B: frequency\n(channel-fixed)"]
        vals = [ioA, ifA, ioB, ifB]
        errs = []
        for data, mode in (("A", "mpair_oracle"), ("A", "mpair_foracle"),
                           ("B", "mpair_oracle"), ("B", "mpair_foracle")):
            v = [ig(data, s, mode) for s in (1, 2, 3)]
            v = [x for x in v if not np.isnan(x)]
            errs.append(np.std(v, ddof=1) if len(v) > 1 else 0.0)
        colors = ["#C2255C", "#F783AC", "#1C7ED6", "#74C0FC"]
        fig, ax = plt.subplots(figsize=(5.8, 3.5), dpi=170)
        ax.bar(range(4), vals, width=0.62, color=colors, yerr=errs, capsize=3,
               error_kw=dict(lw=1.0, ecolor="#495057"))
        ax.axhline(0, color="#212529", lw=1.0)
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=7.6)
        ax.set_ylim(-0.55, max(vals) + max(errs) + 0.6)
        ax.set_ylabel("IG vs msoft (%)", fontsize=9)
        ax.set_title("Mechanism label vs true dominant-frequency grouping", fontsize=9.5)
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        fp = os.path.join(FIG, "fig_freq_hypothesis.png")
        fig.savefig(fp)
        print(f"-> {fp}")
    except Exception as e:
        print(f"[fig] 跳过：{e}")


if __name__ == "__main__":
    main()
