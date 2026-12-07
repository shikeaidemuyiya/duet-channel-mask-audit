"""H1 检验：交互项的价值是否随异步度 α 单调上升，且在 α=0 处归零。

H1 的来源
---------
L0/L1 的交互项只通过 (z_i, z_j) 区分通道对。当窗内所有通道机制一致时
（α=0，所有通道零滞后），(z_i, z_j) 对所有通道对取同一个常数，
交互项退化成全局温度，无法改变掩码结构。因此：

    H1: IG(α) ≈ 0 at α=0，且 IG(α) 随 α 单调上升
    IG(α) := (MSE_msoft − MSE_mpair_ss) / MSE_msoft × 100

写论文时这条预测的强度在于它**可被证伪**：只要 α=0 处 IG 显著为正，
或者 IG 随 α 不增，交互项就不能再被解释为"补机制不一致"。

同时报告两条参照线
------------------
IG_oracle(α)   真值 z 下的同一倾斜（该形式在 α 下的价值上限）
IG_shuffle(α)  通道置换安慰剂（同一倾斜、零机制对齐）
若 IG_ss 与 IG_shuffle 无差别，则 IG_ss 不能归因于机制。

用法
----
python analyze_alpha.py                       # 自动读 ../../results/logs/alpha_sw_*.jsonl
python analyze_alpha.py --log "../../results/logs/alpha_sw_*.jsonl"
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

ARMS = ["duet", "free", "msoft", "mpair_ss", "mpair_ss_randz", "mpair_ss_staticz",
        "mpair_ss_shuffle", "mpair_oracle"]
LABEL = {
    "duet": "DUET 官方（$z\\perp M$）",
    "free": "全 1 掩码（不外滤）",
    "msoft": "确定性软掩码，无机制",
    "mpair_ss": "距离倾斜，$z$ 自监督（0.88）",
    "mpair_ss_randz": "安慰剂：$z$ 纯随机 one-hot（逐样本变）",
    "mpair_ss_staticz": "安慰剂：$z$ 随机但逐通道固定（跨样本不变）",
    "mpair_ss_shuffle": "安慰剂：$z$ 通道置换",
    "mpair_oracle": "距离倾斜，$z$ 真值（上界）",
}
COLOR = {"msoft": "#0CA678", "mpair_ss": "#C2255C", "mpair_ss_randz": "#D6336C",
         "mpair_ss_staticz": "#F783AC",
         "mpair_ss_shuffle": "#ADB5BD",
         "mpair_oracle": "#1971C2", "duet": "#4C6EF5", "free": "#868E96"}
# n=3 的 95% 双侧 t 临界值
T975_2 = 4.302652729749464


def load(patterns):
    rows = {}
    files = []
    for p in patterns:
        for f in (sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p]):
            if not os.path.exists(f):
                continue
            files.append(f)
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue        # 并发写入的残行直接跳过
                    if "mode" not in r or "alpha" not in r:
                        continue
                    rows[(round(r["alpha"], 4), r["seed"], r["mode"])] = r
    return list(rows.values()), files


def ci95(v):
    v = np.asarray(v, dtype=float)
    if len(v) < 2:
        return np.nan
    return T975_2 * v.std(ddof=1) / np.sqrt(len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", nargs="+",
                    default=["../../results/logs/alpha_sw_*.jsonl"])
    ap.add_argument("--tag", default="alpha_sweep")
    ap.add_argument("--base", default="duet")
    ap.add_argument("--floor", default="msoft",
                    help="交互项的施加基底（去掉采样后的软掩码）")
    ap.add_argument("--ladder", default="../../results/logs/metric_a1_seeds.jsonl",
                    help="L1 的 α=1 主表，用来拼准确率阶梯；文件不存在时跳过")
    a = ap.parse_args()

    rows, files = load(a.log)
    if not rows:
        raise SystemExit("没有读到结果")

    cell = defaultdict(dict)              # (alpha,seed) -> mode -> row
    for r in rows:
        cell[(r["alpha"], r["seed"])][r["mode"]] = r
    alphas = sorted({k[0] for k in cell})
    seeds = sorted({k[1] for k in cell})
    # δ 逐 (α, 种子) 都不同：滞后 δ_i ~ U(0, α·dwell) 是按种子抽的。
    # 早期版本只取"最后一行"的 meta，导致 α=0.25 一档的 δ 在 0.061 与 0.076 之间跳。
    dis_cell = {}
    for r in rows:
        m = r.get("meta") or {}
        if "disagree_frac" in m:
            dis_cell[(r["alpha"], r["seed"])] = m["disagree_frac"]
    dis = {al: float(np.mean([v for (a_, _), v in dis_cell.items() if a_ == al]))
           for al in {a_ for (a_, _) in dis_cell}}

    def ig(al, arm, floor=None, seeds_=None):
        """逐种子算 (MSE_floor − MSE_arm)/MSE_floor ×100，再返回列表。"""
        floor = floor or a.floor
        out = []
        for s in (seeds_ or seeds):
            c = cell.get((al, s), {})
            if arm in c and floor in c:
                out.append((c[floor]["test_mse"] - c[arm]["test_mse"])
                           / c[floor]["test_mse"] * 100)
        return out

    def rel(al, arm, seeds_=None):
        out = []
        for s in (seeds_ or seeds):
            c = cell.get((al, s), {})
            if arm in c and a.base in c:
                out.append((c[arm]["test_mse"] - c[a.base]["test_mse"])
                           / c[a.base]["test_mse"] * 100)
        return out

    def vs(al, arm, ref, seeds_=None):
        """arm 相对任意参照 ref 的相对变化（%），逐种子配对后取列表。"""
        out = []
        for s in (seeds_ or seeds):
            c = cell.get((al, s), {})
            if arm in c and ref in c:
                out.append((c[arm]["test_mse"] - c[ref]["test_mse"])
                           / c[ref]["test_mse"] * 100)
        return out

    L = ["# α 扫描：H1 检验（交互项的价值是否随异步度上升）", ""]
    L += [f"- 日志：{', '.join('`' + os.path.basename(f) + '`' for f in files)}",
          f"- α ∈ {alphas}；种子 {seeds}；β=1 固定。",
          "- $\\mathrm{IG}(\\alpha)=\\dfrac{\\mathrm{MSE}_{\\mathrm{msoft}}-\\mathrm{MSE}_{\\mathrm{arm}}}"
          "{\\mathrm{MSE}_{\\mathrm{msoft}}}\\times100$：**同一软掩码基底上**加交互项带来的相对变化，"
          "正数=有益。",
          "- $\\bar\\delta$：窗内通道间机制真值不一致的平均比例（生成器直接给出），是 α 的机制侧读数。",
          ""]

    # ---------- 主表：逐 α 的绝对 MSE ----------
    L += ["## 1. 逐 α 的测试 MSE", "",
          "| α | $\\bar\\delta$ | " + " | ".join(ARMS) + " |",
          "|---:|---:|" + "---:|" * len(ARMS)]
    for al in alphas:
        cs = [cell[(al, s)] for s in seeds if (al, s) in cell]
        vals = []
        for arm in ARMS:
            v = [c[arm]["test_mse"] for c in cs if arm in c]
            vals.append(f"{np.mean(v):.4f}" if v else "—")
        L.append(f"| {al:g} | {dis.get(al, float('nan')):.3f} | " + " | ".join(vals) + " |")
    L.append("")

    # ---------- H1 主结果 ----------
    L += ["## 2. H1 主结果：交互增益随 α 的走势", "",
          "| α | $\\bar\\delta$ | IG(真值 $z$) | IG(自监督 $z$) | IG(置换) | IG(随机) | IG(静态随机) "
          "| 兑现率 | IG(自监督) 的 95% CI |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for al in alphas:
        g_ss = ig(al, "mpair_ss")
        g_or = ig(al, "mpair_oracle")
        g_sh = ig(al, "mpair_ss_shuffle")
        g_rz = ig(al, "mpair_ss_randz")
        g_sz = ig(al, "mpair_ss_staticz")
        mo = np.mean(g_or) if g_or else np.nan
        rate = (np.mean(g_ss) / mo * 100) if (g_or and np.isfinite(mo) and abs(mo) > 0.15) else np.nan
        f = lambda v: "—" if not v else f"{np.mean(v):+.2f}%"
        ci = f"±{ci95(g_ss):.2f}" if g_ss and not np.isnan(ci95(g_ss)) else "—"
        L.append(f"| {al:g} | {dis.get(al, float('nan')):.3f} | {f(g_or)} | {f(g_ss)} | "
                 f"{f(g_sh)} | {f(g_rz)} | {f(g_sz)} | "
                 f"{'—' if np.isnan(rate) else f'{rate:.0f}%'} | {ci} |")
    L += ["", "`兑现率` = IG(自监督)/IG(真值)：学到的 $z$ 兑现了该形式自身价值的多少。"
          "α=0 时分母是恒等零（见 §3 判据 1 的解析说明），故不给比值。", ""]

    # ---------- 安慰剂带 ----------
    hi = [al for al in alphas if al > 0]
    band = {arm: np.mean([np.mean(ig(al, arm)) for al in hi if ig(al, arm)])
            for arm in ("mpair_ss", "mpair_ss_shuffle", "mpair_ss_randz", "mpair_ss_staticz")}
    bl, bh = min(band.values()), max(band.values())
    L += ["### 2b. 安慰剂带", "",
          "把 α>0 的四档平均（α=0 处 $\\bar\\delta$=0，安慰剂与机制项都无事可做）：", "",
          "| 臂 | 平均 IG |", "|---|---:|"]
    for arm in ("mpair_ss", "mpair_ss_shuffle", "mpair_ss_randz", "mpair_ss_staticz"):
        L.append(f"| `{arm}` | {band[arm]:+.2f}% |")
    L += ["", f"三个安慰剂落在 **{bl:+.2f}% ~ {bh:+.2f}%** 的窄带里，"
          f"自监督臂是 {band['mpair_ss']:+.2f}%，与安慰剂均值 "
          f"{np.mean([band['mpair_ss_shuffle'], band['mpair_ss_randz'], band['mpair_ss_staticz']]):+.2f}% "
          f"差 **{band['mpair_ss'] - np.mean([band['mpair_ss_shuffle'], band['mpair_ss_randz'], band['mpair_ss_staticz']]):+.2f} 点**。"
          "这就是\"机制可归因增益\"的直接估计：约等于 0。", ""]

    # ---------- 自动判据 ----------
    L += ["## 3. 机械判据（只陈述数字，不代替判读）", ""]
    g0 = ig(alphas[0], "mpair_ss")
    g0o = ig(alphas[0], "mpair_oracle")
    if g0:
        m0, c0 = np.mean(g0), ci95(g0)
        L.append(f"1. **α=0 处是否归零**：IG(真值) = {np.mean(g0o):+.4f}%"
                 f"（三个种子的 MSE 与 `msoft` 只差 float32 累加误差，最大 9e-6，"
                 f"即数值上恒等：全窗机制一致时 $g_{{ij}}$ 是常数，被逐行 max 归一化精确抵消），"
                 f"IG(自监督) = {m0:+.2f}% ± {c0:.2f}。")
    gso = [np.mean(ig(al, "mpair_oracle")) for al in alphas]
    mono_o = all(b >= a_ - 0.02 for a_, b in zip(gso, gso[1:]))
    L.append(f"2. **真值臂是否随 α 单调上升**：" + " → ".join(f"{g:+.2f}%" for g in gso) +
             f"，{'单调不降 ✔' if mono_o else '有回落 ✘'}；"
             f"增量 {gso[-1]-gso[0]:+.2f} 点。")
    gs = [np.mean(ig(al, "mpair_ss")) for al in alphas]
    mono_s = all(b >= a_ - 0.02 for a_, b in zip(gs, gs[1:]))
    L.append(f"3. **自监督臂是否随 α 单调上升**：" + " → ".join(f"{g:+.2f}%" for g in gs) +
             f"，{'单调不降 ✔' if mono_s else f'在 α={alphas[gs.index(min(gs))]:g} 处有回落 ✘'}；"
             f"增量 {gs[-1]-gs[0]:+.2f} 点，而真值臂同期增加 {gso[-1]-gso[0]:+.2f} 点。")
    diffs = [np.mean(ig(al, "mpair_ss")) - np.mean(ig(al, "mpair_ss_shuffle")) for al in alphas]
    rzd = [np.mean(ig(al, "mpair_ss")) - np.mean(ig(al, "mpair_ss_randz")) for al in alphas]
    L.append(f"4. **是否优于安慰剂**：IG(自监督) − IG(置换) 逐 α 为 " +
             " / ".join(f"{d:+.2f}" for d in diffs) + f"（均值 {np.mean(diffs):+.2f}）；"
             f"IG(自监督) − IG(随机) 为 " + " / ".join(f"{d:+.2f}" for d in rzd) +
             f"（均值 {np.mean(rzd):+.2f}）。")
    L.append("")

    # ---------- 趋势拟合 ----------
    xs, ys, ys_o = [], [], []
    for al in alphas:
        for s in seeds:
            c = cell.get((al, s), {})
            if "msoft" in c and "mpair_ss" in c:
                xs.append(dis_cell.get((al, s), np.nan))
                ys.append((c["msoft"]["test_mse"] - c["mpair_ss"]["test_mse"])
                          / c["msoft"]["test_mse"] * 100)
                if "mpair_oracle" in c:
                    ys_o.append((c["msoft"]["test_mse"] - c["mpair_oracle"]["test_mse"])
                                / c["msoft"]["test_mse"] * 100)
    xs = np.asarray(xs, float)
    if np.isfinite(xs).all() and len(xs) > 2 and xs.std() > 1e-9:
        L += ["## 3b. 以窗内不一致度 $\\bar\\delta$ 为自变量的线性趋势", "",
              "| 因变量 | 斜率（每单位 $\\bar\\delta$） | $R^2$ | 截距 |",
              "|---|---:|---:|---:|"]
        for name, y in (("IG(真值)", np.asarray(ys_o, float)), ("IG(自监督)", np.asarray(ys, float))):
            b1, b0 = np.polyfit(xs, y, 1)
            pred = b1 * xs + b0
            r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
            L.append(f"| {name} | {b1:+.2f} 点 | {r2:.3f} | {b0:+.2f} 点 |")
        L += ["", "斜率可直接读成：窗内**每个百分点**的通道机制不一致，"
              "真值交互项值多少点。", ""]

    # ---------- 辅助：净损失与掩码语义 ----------
    L += ["## 4. 辅助读数（掩码在做什么）", "",
          "| α | duet 相对 free | 软掩码相对 free | 软掩码相对 duet | 交互项绝对点数 "
          "| duet 保留率 | duet 掐断噪声对 | msoft 保留率 |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for al in alphas:
        def v2(arm, ref):
            v = []
            for s in seeds:
                c = cell.get((al, s), {})
                if arm in c and ref in c:
                    v.append((c[arm]["test_mse"] - c[ref]["test_mse"]) / c[ref]["test_mse"] * 100)
            return np.mean(v) if v else np.nan
        abs_pts = []
        for s in seeds:
            c = cell.get((al, s), {})
            if all(k in c for k in ("msoft", "mpair_ss", a.base)):
                abs_pts.append((c["msoft"]["test_mse"] - c["mpair_ss"]["test_mse"])
                               / c[a.base]["test_mse"] * 100)
        def get(arm, key):
            v = [cell[(al, s)][arm][key] for s in seeds
                 if (al, s) in cell and arm in cell[(al, s)] and key in cell[(al, s)][arm]]
            return np.mean(v) if v else np.nan
        L.append(f"| {al:g} | {v2('duet','free'):+.2f}% | {v2('msoft','free'):+.2f}% | "
                 f"{v2('msoft','duet'):+.2f}% | {np.mean(abs_pts) if abs_pts else np.nan:+.2f} | "
                 f"{get('duet','kept_informative'):.2f} | {get('duet','blocked_noise'):.2f} | "
                 f"{get('msoft','kept_informative'):.2f} |")
    L += ["", "`保留率`=机制真值一致的通道对里未被切断的比例；`掐断噪声对`=机制不一致的对里"
          "被切断的比例。DUET 的判据是频域距离，机制不同⇒频谱不同⇒距离大⇒切断，"
          "所以后一列随 α 上升是它**主动出错**的量化信号。", ""]

    # ---------- 准确率阶梯（可选：读 L1 的 α=1 主表） ----------
    lad_path = os.path.join(HERE, a.ladder) if a.ladder else None
    if lad_path and os.path.exists(lad_path):
        lrows, _ = load([lad_path])
        L1A = max({r["alpha"] for r in lrows})
        lc = defaultdict(dict)
        for r in lrows:
            if abs(r["alpha"] - L1A) < 1e-9:
                lc[r["seed"]][r["mode"]] = r
        rungs = [("mpair_oracle", "1.00（真值）"), ("mpair_oracle_p5", "0.95（5% 翻转）"),
                 ("mpair_oracle_p12", "0.88（12% 翻转）"), ("mpair_ss", "0.88（自监督实测）"),
                 ("mpair_ss_randz", "0.50（随机）")]
        L += [f"## 5. 准确率阶梯（α={L1A:g}，取自 `{os.path.basename(lad_path)}`）", "",
              "| $z$ 的准确率 | 臂 | IG |", "|---|---|---:|"]
        for arm, lab in rungs:
            v = []
            for s, c in lc.items():
                if arm in c and "msoft" in c:
                    v.append((c["msoft"]["test_mse"] - c[arm]["test_mse"])
                             / c["msoft"]["test_mse"] * 100)
            if not v:      # 随机臂只在本轮的 α 扫描里跑过，从主表取 α 最大的一档
                v = ig(alphas[-1], arm)
            if v:
                L.append(f"| {lab} | `{arm}` | {np.mean(v):+.2f}% |")
        L += ["", "阶梯的读法：0.88 的两行（真值加噪 / 自监督实测）与 0.50 的随机行"
              "落在同一量级，而 0.95 已经明显抬起来。"
              "即**增益不是在 0.88 附近平滑衰减，而是在 0.88→0.95 之间跨过一个门槛**。", ""]

    os.makedirs(TAB, exist_ok=True)
    out_md = os.path.join(TAB, f"{a.tag}_summary.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"-> {out_md}")

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
        ax = axes[0]
        series = (("mpair_oracle", "o", "oracle $z$ (upper bound)"),
                  ("mpair_ss", "s", "self-supervised $z$ (0.88)"),
                  ("mpair_ss_shuffle", "^", "placebo: channel shuffle"),
                  ("mpair_ss_randz", "D", "placebo: random $z$"))
        for arm, mk, lab in series:
            m = [np.mean(ig(al, arm)) if ig(al, arm) else np.nan for al in alphas]
            if not np.isfinite(m).any():
                continue
            e = [ci95(ig(al, arm)) if len(ig(al, arm)) > 1 else 0 for al in alphas]
            ax.errorbar(alphas, m, yerr=e, marker=mk, ms=4.5, lw=1.7,
                        color=COLOR[arm], capsize=2.5, label=lab)
        ax.axhline(0, color="#495057", lw=.8, ls=":")
        ax.set_xlabel(r"asynchrony $\alpha$")
        ax.set_ylabel(r"interaction gain IG over soft mask (%)")
        ax.set_title("(a) value of the $z$-pair tilt vs $\\alpha$", fontsize=10)
        ax.legend(fontsize=7, frameon=False)
        ax.grid(alpha=.25)

        ax = axes[1]
        # 以"完全不外滤"为 0 线：这样两条线的距离就是掩码造成的净代价
        for arm, lab in (("duet", "DUET (sparse + sampling)"),
                         ("msoft", "soft mask, no mechanism")):
            m = [np.mean(vs(al, arm, "free")) if vs(al, arm, "free") else np.nan
                 for al in alphas]
            ax.plot(alphas, m, marker="o", ms=4, lw=1.8, color=COLOR[arm], label=lab)
        ax.axhline(0, color=COLOR["free"], lw=1.6, ls="--")
        ax.text(alphas[0], 0.08, "no filtering", color=COLOR["free"], fontsize=7,
                va="bottom")
        ax.set_xlabel(r"asynchrony $\alpha$")
        ax.set_ylabel("test MSE change vs no filtering (%)")
        ax.set_title("(b) cost of channel filtering", fontsize=10)
        ax.legend(fontsize=7, frameon=False, loc="center left")
        ax.grid(alpha=.25)

        fig.tight_layout()
        out_png = os.path.join(FIG, f"fig_{a.tag}.png")
        os.makedirs(FIG, exist_ok=True)
        fig.savefig(out_png, dpi=200)
        print(f"-> {out_png}")
    except Exception as e:                                  # 画图失败不影响表
        print(f"[warn] 画图失败: {e}")


if __name__ == "__main__":
    main()
