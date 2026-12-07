"""拆开"联合训练 vs 冻结注入"这一个受控差异（L1c §4.1 唯一未拆项）。

三组对照，同一 (alpha, beta, seed) 单元格、同一 msoft 基准：

    A  0.88  联合训练    metric_a1.jsonl      mpair_ss 随预测损失一起训
    B  0.89  冻结注入    ss16_frz_s*.jsonl    单尺度路由器（tail=16）预训后冻结
    C  0.925 冻结注入    ms_frz_s*.jsonl      多尺度路由器（8,16,32）预训后冻结

判读
----
若 B 落回 ~-0.3%（与 C 同带）  -> 有害的是"冻结注入"本身，与精度无关；
若 B 仍是 ~+0.35%（与 A 同带）  -> "路由器须在训练中继续适应"被证伪，差异在别处。

用法：python analyze_freeze.py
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
                d[(r["alpha"], r["beta"], r["seed"], r["mode"])] = r
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", default="../../results/logs/metric_a1_seeds.jsonl")
    ap.add_argument("--frz16", default="../../results/logs/ss16_frz_s*.jsonl")
    ap.add_argument("--frzms", default="../../results/logs/ms_frz_s*.jsonl")
    ap.add_argument("--jit", default="../../results/logs/ss16_jit_s*.jsonl")
    ap.add_argument("--base", default="msoft")
    ap.add_argument("--tag", default="freeze_control")
    a = ap.parse_args()

    def abspat(p):
        return os.path.join(HERE, p)

    joint = load([abspat(a.joint)])
    f16 = load(sorted(glob.glob(abspat(a.frz16))))
    fms = load(sorted(glob.glob(abspat(a.frzms))))
    jit = load(sorted(glob.glob(abspat(a.jit))))
    if not f16:
        raise SystemExit("没有读到 ss16 冻结注入日志")

    def get(src, cell, mode):
        return src.get((cell[0], cell[1], cell[2], mode))

    cells = sorted({(k[0], k[1], k[2]) for k in f16})

    # ---- 基准一致性：新日志里的 msoft 必须与 joint 的 msoft 逐位相同 ----
    drift = []
    for c in cells:
        r_new, r_old = get(f16, c, "msoft"), get(joint, c, a.base)
        if r_new and r_old:
            drift.append(abs(r_new["test_mse"] - r_old["test_mse"]) / r_old["test_mse"] * 100)
    drift_max = max(drift) if drift else float("nan")

    rows = []

    def add(name, note, src, mode, cell_filter=None):
        cs = [c for c in cells if cell_filter is None or c in cell_filter]
        rel, acc, den, rho, mse, wsy = [], [], [], [], [], []
        for c in cs:
            r, b = get(src, c, mode), get(f16, c, a.base) or get(joint, c, a.base)
            if not r or not b:
                continue
            rel.append((b["test_mse"] - r["test_mse"]) / b["test_mse"] * 100)
            acc.append(r["gate_acc"])
            den.append(r.get("mask_density", np.nan))
            rho.append(r.get("corr_mask_W", np.nan))
            mse.append(r["test_mse"])
            if "w_sym" in r:
                wsy.append(float(np.abs(r["w_sym"]).mean()))
        if not rel:
            return
        rows.append(dict(name=name, note=note, n=len(rel), ig=np.mean(rel),
                         ig_sd=np.std(rel, ddof=1) if len(rel) > 1 else 0.0,
                         acc=np.mean(acc), den=np.mean(den), rho=np.nanmean(rho),
                         mse=np.mean(mse), igs=rel,
                         wsym=np.mean(wsy) if wsy else np.nan))

    add("A_joint88", "0.88 联合训练（原方案）", joint, "mpair_ss")
    add("B_frz16", "0.89 冻结注入（单尺度 tail=16）", f16, "mpair_ss")
    add("B_frz16_shuf", "0.89 冻结注入 + 通道置换安慰剂", f16, "mpair_ss_shuffle")
    add("C_frz925", "0.925 冻结注入（多尺度 8,16,32）", fms, "mpair_ss")
    add("C_frz925_shuf", "0.925 冻结注入 + 通道置换安慰剂", fms, "mpair_ss_shuffle")
    add("D_jit5", "冻结 + 5% z 抖动（仅训练期）", jit, "mpair_ss_j5")
    add("D_jit10", "冻结 + 10% z 抖动", jit, "mpair_ss_j10")
    add("D_jit20", "冻结 + 20% z 抖动", jit, "mpair_ss_j20")
    add("msoft", "无机制基底", f16, "msoft")

    order = ["msoft", "A_joint88", "B_frz16", "B_frz16_shuf", "C_frz925", "C_frz925_shuf",
             "D_jit5", "D_jit10", "D_jit20"]
    rows.sort(key=lambda r: order.index(r["name"]) if r["name"] in order else 99)

    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    L = ["# 冻结注入 vs 联合训练：拆开 L1c 唯一未解释的差异", "",
         f"- 单元格：{len(cells)} 个 (alpha, beta, seed)；三组对照共用同一 `msoft` 基准，"
         "种子内配对后平均。",
         "- `IG` = (msoft − 臂)/msoft × 100，正值为增益；`±` 为跨种子标准差（n=3，仅作方向判读）。",
         f"- 基准自检：新跑的 `msoft` 与 L1 日志的 `msoft` 最大相对差 **{drift_max:.2e}%**"
         "（同一 seed、同一数据划分，应逐位一致，否则说明对照不成立）。",
         ""]

    L += ["| 组 | 说明 | z 准确率 | IG | 掩码密度 | ρ(掩码,W) | MSE |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| `{r['name']}` | {r['note']} | {r['acc']:.3f} | "
                 f"**{r['ig']:+.2f}%** ± {r['ig_sd']:.2f} | {r['den']:.3f} | "
                 f"{r['rho']:+.2f} | {r['mse']:.4f} |")
    L.append("")

    L += ["## 逐种子（IG，相对同单元格 msoft）", "",
          "| seed | " + " | ".join(r["name"] for r in rows) + " |",
          "|---:|" + "---:|" * len(rows)]
    for i, c in enumerate(cells):
        L.append(f"| {c[2]} | " + " | ".join(
            (f"{r['igs'][i]:+.2f}%" if i < len(r["igs"]) else "—") for r in rows) + " |")
    L.append("")

    b = next((r for r in rows if r["name"] == "B_frz16"), None)
    cc = next((r for r in rows if r["name"] == "C_frz925"), None)
    aa = next((r for r in rows if r["name"] == "A_joint88"), None)

    # 逐种子配对差：n=3 下组均值的 t 检验没有意义，但"三种子同号"本身就是证据。
    if aa and b and cc:
        L += ["## 逐种子配对差（同单元格，抵消数据/种子差异）", "",
              "| 对比 | seed1 | seed2 | seed3 | 均值 | 同号 |", "|---|---:|---:|---:|---:|---:|"]
        for n1, n2, lab in (("A_joint88", "B_frz16", "联合 0.89 − 冻结 0.89"),
                            ("A_joint88", "C_frz925", "联合 0.89 − 冻结 0.93"),
                            ("B_frz16", "C_frz925", "冻结 0.89 − 冻结 0.93")):
            r1 = next(r for r in rows if r["name"] == n1)
            r2 = next(r for r in rows if r["name"] == n2)
            d = [x - y for x, y in zip(r1["igs"], r2["igs"])]
            same = "是" if (all(v > 0 for v in d) or all(v < 0 for v in d)) else "否"
            L.append(f"| {lab} | " + " | ".join(f"{v:+.2f}" for v in d) +
                     f" | {np.mean(d):+.2f} | {same} |")
        L.append("")

    # ---------------- 抖动幅度 ----------------
    jr = {k: next((r for r in rows if r["name"] == f"D_jit{k}"), None) for k in (5, 10, 20)}
    if all(jr.values()):
        L += ["## 抖动幅度：i.i.d. 的 z 噪声能否替代“共同演化”", "",
              "冻结同一条路由器（0.898），训练期以概率 $p$ 把通道的机制身份翻到另一个专家；"
              "评估用干净 $z$。$p=0$ 即上一节的 B 组（−0.31%）。", "",
              "| 训练期抖动 $p$ | IG | $\\lvert w_{sym}\\rvert$ 均值 | 掩码密度 | MSE |",
              "|---:|---:|---:|---:|---:|"]
        L.append(f"| 0（纯冻结） | {b['ig']:+.2f}% ± {b['ig_sd']:.2f} | {b['wsym']:.3f} | "
                 f"{b['den']:.3f} | {b['mse']:.4f} |")
        for k in (5, 10, 20):
            r = jr[k]
            L.append(f"| {k}% | **{r['ig']:+.2f}%** ± {r['ig_sd']:.2f} | {r['wsym']:.3f} | "
                     f"{r['den']:.3f} | {r['mse']:.4f} |")
        L.append(f"| msoft（参照） | 0.00% | 0.000 | "
                 f"{next(r['den'] for r in rows if r['name'] == 'msoft'):.3f} | — |")
        L.append(f"| 联合训练（参照） | {aa['ig']:+.2f}% ± {aa['ig_sd']:.2f} | {aa['wsym']:.3f} | "
                 f"{aa['den']:.3f} | {aa['mse']:.4f} |")
        L += ["", f"参照：$p=0$（纯冻结）{b['ig']:+.2f}%，联合训练 {aa['ig']:+.2f}%，"
                  f"安慰剂 −0.04% ~ −0.08%。", ""]

        best = max(jr.values(), key=lambda r: r["ig"])
        kbest = [k for k in (5, 10, 20) if jr[k] is best][0]
        d_pair = [x - y for x, y in zip(aa["igs"], best["igs"])]
        same = all(v > 0 for v in d_pair) or all(v < 0 for v in d_pair)
        mono = bool(jr[5]["ig"] <= jr[10]["ig"] <= jr[20]["ig"])
        L += [f"抖动幅度与 IG 的关系{'单调上升' if mono else '非单调'}："
              f"{b['ig']:+.2f} → {jr[5]['ig']:+.2f} → {jr[10]['ig']:+.2f} → {jr[20]['ig']:+.2f}。", "",
              f"但与 IG 同时上移的还有密度（{b['den']:.3f} → {jr[20]['den']:.3f}，"
              f"`msoft` 是 {next(r['den'] for r in rows if r['name'] == 'msoft'):.3f}），"
              f"以及反向移动的 $\\lvert w_{{sym}}\\rvert$（{b['wsym']:.3f} → {jr[20]['wsym']:.3f}）。"
              f"也就是说，IG 回零是**机制倾斜被压平**的结果，不是“突然学会了正确使用 $z$”——"
              f"若后者成立，$|w_{{sym}}|$ 应当保持甚至增大。", "",
              f"联合训练与最佳抖动档的逐种子配对差为 "
              f"{' / '.join(f'{v:+.2f}' for v in d_pair)}（均值 {np.mean(d_pair):+.2f}，"
              f"三种子{'同号' if same else '不同号'}）"
              + ("，两者统计上不可区分。" if not same else "，联合仍更高。"), ""]

        if best["ig"] < 0.1:
            L += ["**结论：i.i.d. 抖动不能替代共同演化（H_b 被否）。** 它只证明了另一半："
                  "冻结的负号来自 $g$ 在确定性 $z$ 上的过拟合——任何把 $g$ 压平的手段"
                  "（抖动、加噪、调温度）都能消除这个负号，但消除负号不等于产生收益。"]
        elif not same:
            L += [f"另需注意：联合档自身是 {aa['ig']:+.2f}% ± {aa['ig_sd']:.2f}（逐种子 "
                  f"{' / '.join(f'{v:+.2f}' for v in aa['igs'])}），与 0 也不可区分；"
                  f"把它当作“应达到的水平”本身就是一次过度解读。", "",
                  "**结论：抖动档与联合档统计上不可区分，但两者达到同一水平的路径不同。** "
                  "联合训练的 $g$ 保持强度（$|w_{sym}|$ 不降），抖动档是把 $g$ 压平、"
                  "让掩码退回 `msoft`。前者是“机制项在起作用”，后者是“机制项被关掉”。"
                  "本实验支持后者：抖动幅度越大，掩码越接近无机制基线，IG 也就越接近 0。"]
        else:
            L += [f"**结论：抖动恢复了大部分差距（{best['ig']:+.2f}% vs 联合 {aa['ig']:+.2f}%），"
                  "且联合档与抖动档的配对差三种子同号。** 收益主要由“掩码在训练中见过 $z$ 的误差”"
                  "解释，运动学耦合不是必需的。"]
        L.append("")

    if b and cc and aa:
        L += ["## 判读", ""]
        if b["ig"] < 0.1:
            L += [f"B（0.89 冻结注入）为 **{b['ig']:+.2f}%**，与 C（0.925 冻结，"
                  f"{cc['ig']:+.2f}%）同带，而 A（联合训练）为 {aa['ig']:+.2f}%。",
                  "",
                  "**结论：负增益来自\"冻结注入\"这一协议，而不是路由器精度。** "
                  "换言之，把 $g_{ij}$ 挂到一个不再随预测损失调整的 $z$ 上，本身就是负的；"
                  "L1b 的 0.95 门槛只是对称噪声模型的性质，真实路由器无论多准都不会兑现。"]
        else:
            L += [f"B（0.89 冻结注入）为 **{b['ig']:+.2f}%**，与 A（联合训练，"
                  f"{aa['ig']:+.2f}%）同带，明显高于 C（0.925 冻结，{cc['ig']:+.2f}%）。",
                  "",
                  "**结论：\"路由器须在训练中继续适应\"被证伪。** 同一注入协议下 0.89 与 0.925 "
                  "给出相反的符号，差异只能来自路由器本身（误差的时间集中度或多尺度表征），"
                  "与是否冻结无关。"]
        L.append("")

    out = os.path.join(TAB, f"{a.tag}_summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {out}")

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        show = [r for r in rows if r["name"] != "msoft" and not r["name"].startswith("D_")]
        fig, ax = plt.subplots(figsize=(6.6, 3.9), dpi=170)
        colors = {"A_joint88": "#C2255C", "B_frz16": "#1C7ED6",
                  "B_frz16_shuf": "#A5D8FF", "C_frz925": "#0CA678",
                  "C_frz925_shuf": "#96F2D7"}
        for i, r in enumerate(show):
            ax.bar(i, r["ig"], width=0.62, color=colors.get(r["name"], "#868E96"),
                   yerr=r["ig_sd"], capsize=3,
                   error_kw=dict(lw=1.0, ecolor="#495057"))
        ax.axhline(0, color="#212529", lw=1.0)
        ax.set_xticks(range(len(show)))
        # 数值写在刻度标签里：柱端有误差棒，标在柱上必然与 cap 重叠
        ax.set_xticklabels([f"{r['name']}\n{r['acc']:.2f} | {r['ig']:+.2f}%"
                            for r in show], fontsize=8)
        ax.set_ylabel("IG vs msoft (%)", fontsize=9)
        ax.set_title("Joint training vs frozen injection (alpha=1, beta=1, n=3 seeds)",
                     fontsize=9.5)
        ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fp = os.path.join(FIG, "fig_freeze_control.png")
        fig.savefig(fp)
        print(f"-> {fp}")
        if all(jr.values()):
            xs = [0, 5, 10, 20]
            ys = [b["ig"]] + [jr[k]["ig"] for k in (5, 10, 20)]
            es = [b["ig_sd"]] + [jr[k]["ig_sd"] for k in (5, 10, 20)]
            fig2, ax2 = plt.subplots(figsize=(5.2, 3.2), dpi=170)
            ax2.axhline(0, color="#868E96", lw=0.9, ls="--")
            ax2.axhline(aa["ig"], color="#C2255C", lw=1.1, ls=":")
            ax2.errorbar(xs, ys, yerr=es, marker="o", ms=4.5, lw=1.6,
                         color="#1C7ED6", capsize=3, ecolor="#495057")
            for x, y in zip(xs, ys):
                up = y >= 0
                ax2.annotate(f"{y:+.2f}", (x, y), textcoords="offset points",
                             xytext=(0, 11 if up else -24), ha="center",
                             va="bottom" if up else "top", fontsize=8, color="#212529",
                             bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                       ec="none", alpha=0.92))
            ax2.annotate("joint training", (0.6, aa["ig"]), textcoords="offset points",
                         xytext=(0, 7), fontsize=7.5, color="#C2255C")
            ax2.set_xlabel("training-time z jitter p (%)", fontsize=9)
            ax2.set_ylabel("IG vs msoft (%)", fontsize=9)
            ax2.set_xticks(xs)
            ax2.set_title("Frozen router + z jitter (alpha=1, beta=1, n=3)", fontsize=9.5)
            ax2.tick_params(labelsize=8)
            for sp in ("top", "right"):
                ax2.spines[sp].set_visible(False)
            fig2.tight_layout()
            fp2 = os.path.join(FIG, "fig_z_jitter.png")
            fig2.savefig(fp2)
            print(f"-> {fp2}")
    except Exception as e:  # 图不是必需
        print(f"[fig] 跳过：{e}")


if __name__ == "__main__":
    main()
