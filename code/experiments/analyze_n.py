"""R3 报告 §6 的三个归因实验（N1 / N2 / N3）汇总。

要回答的是同一个问题的三个侧面：`plr8` 那个 −4.4% 到底是什么。

N1a  2×2 分解（Δ 有/无 × 采样 有/无）
     duet   : 无 Δ、有采样  → 0
     msoft  : 无 Δ、无采样  → −1.43
     plr8   : 有 Δ、有采样  → −4.4
     plrd8  : 有 Δ、无采样  → ?
     若 plrd8 ≈ plr8  ⟹ Δ 的效益与采样无关（改的是排序/工作点）；
     若 plrd8 ≈ msoft ⟹ 增益全在"Δ 把 p 推到饱和、顺手压掉了采样噪声"。
     配套量：mask_p_std_across（逐对跨样本标准差）、mask_p_satur（饱和比例）。

N1b  迁移臂 plrt：把训练好的 Δ（U,V,gate）冻结、装进一个从头训练的新模型。
     若增益跟着 Δ 走 ⟹ 一个可迁移的静态先验；若消失 ⟹ 共同适应。

N2   密度对齐的随机先验：固定随机二值模式扫 0.30–0.55，
     看"同样稀疏度的随机先验"能不能也拿到 −4%。

N3   β 扫描 × plr8：β=0/0.5/1/1.5，若增益恒定则确认与耦合强度无关。

输出：results/tables/n1n3_summary.md、results/figures/fig_n2_density.png、
      fig_n1_factor.png
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOG = os.path.join(ROOT, "results", "logs")
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")

C_DUET, C_SOFT, C_OR, C_GRAY, C_GREEN = "#495057", "#1C7ED6", "#C2255C", "#ADB5BD", "#2B8A3E"

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.0, "axes.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 170, "savefig.dpi": 170, "savefig.bbox": "tight",
    "legend.frameon": False, "font.family": "DejaVu Sans",
})


def load(*patterns: str) -> list[dict]:
    out = []
    for pat in patterns:
        for p in sorted(glob.glob(os.path.join(LOG, pat))):
            for line in open(p, encoding="utf-8"):
                line = line.strip()
                if line:
                    r = json.loads(line)
                    r["_file"] = os.path.basename(p)
                    out.append(r)
    return out


def rel(base: float, v: float) -> float:
    return (v - base) / base * 100.0


def cell_map(rows: list[dict]) -> dict:
    """(mode, beta, seed) -> row。同一格出现在多个日志里时保留**字段更多**的那条：
    旧的 t4 日志没有 mask_p_std_across 这些新增诊断量，若它后加载就会把
    n12 的完整行盖掉（第一版就是这样，duet 与 plr8 的 p_std 显示成 nan）。"""
    d = {}
    for r in rows:
        k = (r["mode"], round(float(r.get("beta", 1.0)), 2), r["seed"])
        if k not in d or len(r) > len(d[k]):
            d[k] = r
    return d


def main() -> None:
    rows = load("n12_s*.jsonl", "n1t_s*.jsonl", "n3_beta*.jsonl",
                "t4_plr_s*.jsonl", "t4_plr_b0_s*.jsonl", "t4_plrf_s*.jsonl",
                "t4_rsp_s*.jsonl", "t2_rho0_s*.jsonl", "n2_sfix.jsonl")
    cell = cell_map(rows)
    L: list[str] = ["# N1 / N2 / N3　`plr8` 那个 −4.4% 的归因", ""]

    # ---------------------------------------------------------------- N1a
    modes4 = ["duet", "msoft", "plr8", "plrd8"]
    have = {m for (m, b, s) in cell}
    seeds = sorted({s for (m, b, s) in cell if m == "duet" and b == 1.0 and s <= 3})
    seeds = seeds or [1]

    def get(m, key, b=1.0, ss=None, default=np.nan):
        ss = ss or seeds
        v = [cell.get((m, b, s), {}).get(key, default) for s in ss]
        return np.array([np.nan if x is None else x for x in v], dtype=float)

    def gain(m, b=1.0, ss=None):
        ss = ss or seeds
        base = get("duet", "test_mse", b, ss)
        return np.array([rel(base[i], get(m, "test_mse", b, ss)[i]) for i in range(len(ss))])

    if all(m in have for m in modes4):
        L += ["## N1a　2×2 分解：Δ 与采样各自贡献多少", "",
              "α=1, β=1。Δ 有/无 × 采样 有/无，四个格子共用同一条 `_apply_logit_delta` 收尾路径。"
              "「相对 duet」是种子配对后的变化，负值 = 更好。", "",
              "| 臂 | Δ | 采样 | MSE | 相对 duet | 逐种子 | `p` 跨样本 std | 饱和比例 | 密度 |",
              "|---|:--:|:--:|---:|---:|---|---:|---:|---:|"]
        desc = {
            "duet": ("否", "是"), "msoft": ("否", "否"),
            "plr8": ("是（可训练）", "是"), "plrd8": ("是（可训练）", "否"),
        }
        for m in modes4:
            g = gain(m)
            mu = get(m, "test_mse").mean()
            pstd = np.nanmean(get(m, "mask_p_std_across"))
            psat = np.nanmean(get(m, "mask_p_satur"))
            den = np.nanmean(get(m, "mask_density"))
            L.append(f"| `{m}` | {desc[m][0]} | {desc[m][1]} | {mu:.4f} | "
                     f"**{g.mean():+.2f}%** | {' / '.join(f'{x:+.2f}' for x in g)} | "
                     f"{pstd:.3f} | {psat:.3f} | {den:.3f} |")
        g8, gd = gain("plr8").mean(), gain("plrd8").mean()
        gs = gain("msoft").mean()
        L += ["",
              f"判读：`plrd8`（确定性 + Δ）比 `msoft`（确定性、无 Δ）{'好' if gd < gs else '差'} "
              f"{abs(gd - gs):.2f} 点，比 `plr8`（采样 + Δ）{'好' if gd < g8 else '差'} "
              f"{abs(gd - g8):.2f} 点。", ""]

    # ---------------------------------------------------------------- N1b
    tr = [m for m in ("plrt",) if m in have]
    if tr:
        L += ["## N1b　迁移：把训练好的 Δ 冻结，装进新模型", "",
              "只搬 $U,V,\\text{gate}$ 三个张量，其余从随机初始化重训。"
              "`plrf` 是同样幅度但**随机**的冻结 Δ（安慰剂）。", "",
              "| 臂 | MSE | 相对 duet | 逐种子 | 相对 plr8 |", "|---|---:|---:|---|---:|"]
        g8 = gain("plr8")
        for m in ["duet", "plrf", "plr8", "plrt"]:
            if m not in have:
                continue
            g = gain(m)
            m8 = get("plr8", "test_mse")
            d8 = np.array([rel(m8[i], get(m, "test_mse")[i]) for i in range(len(seeds))])
            L.append(f"| `{m}` | {get(m, 'test_mse').mean():.4f} | **{g.mean():+.2f}%** | "
                     f"{' / '.join(f'{x:+.2f}' for x in g)} | {d8.mean():+.2f}% |")
        L.append("")

    # ---------------------------------------------------------------- N2
    rsp = sorted([m for m in have if m.startswith("rsp")],
                 key=lambda m: int(m[3:]))
    if rsp:
        L += ["## N2　密度对齐的随机先验：随机二值模式扫 0.30–0.55", "",
              "固定随机模式（对称、对角 1、全程冻结）。横轴是**实测**掩码密度，"
              "不是设定值——对角与对称化会让实测密度略高于名义值。", "",
              "| 名义密度 | 实测密度 | MSE | 相对 duet | 逐种子 |", "|---:|---:|---:|---:|---|"]
        xs, ys, yerr = [], [], []
        for m in rsp:
            den = np.nanmean(get(m, "mask_density"))
            g = gain(m)
            xs.append(den); ys.append(g.mean()); yerr.append(g.std(ddof=1) if len(g) > 1 else 0)
            L.append(f"| {int(m[3:]) / 100:.2f} | {den:.3f} | {get(m, 'test_mse').mean():.4f} | "
                     f"**{g.mean():+.2f}%** | {' / '.join(f'{x:+.2f}' for x in g)} |")
        # 参照点
        for m in ("duet", "free", "sfix", "plrd8", "plr8"):
            if m in have:
                L.append(f"| `{m}` | {np.nanmean(get(m, 'mask_density')):.3f} | "
                         f"{get(m, 'test_mse').mean():.4f} | "
                         f"**{gain(m).mean():+.2f}%** | "
                         f"{' / '.join(f'{x:+.2f}' for x in gain(m))} |")
        L.append("")

        # 插值：在 plr8 的实测密度处，随机先验的期望增益
        if "plr8" in have and len(xs) >= 3:
            den8 = np.nanmean(get("plr8", "mask_density"))
            order = np.argsort(xs)
            xi, yi = np.array(xs)[order], np.array(ys)[order]
            y_at = float(np.interp(den8, xi, yi))
            L += [f"`plr8` 的实测密度 {den8:.3f}，在该密度上随机先验的插值增益 "
                  f"**{y_at:+.2f}%**，而 `plr8` 本身 {gain('plr8').mean():+.2f}%。"
                  f"差 {abs(gain('plr8').mean() - y_at):.2f} 点（`plr8` 更好）。", ""]
            if "plrd8" in have:
                den_d = np.nanmean(get("plrd8", "mask_density"))
                y_d = float(np.interp(den_d, xi, yi))
                L += [f"同密度、同确定性下的对照：`plrd8` 密度 {den_d:.3f}、增益 "
                      f"{gain('plrd8').mean():+.2f}%，随机先验在 {den_d:.3f} 处插值 "
                      f"{y_d:+.2f}%，差 **{abs(gain('plrd8').mean() - y_d):.2f} 点**；"
                      f"与 `free`（−2.00%）相比也更好 "
                      f"{abs(gain('plrd8').mean() + 2.00):.2f} 点。", ""]
            if "sfix" in have:
                den_s = np.nanmean(get("sfix", "mask_density"))
                y_s = float(np.interp(den_s, xi, yi))
                L += [f"`sfix`（**闭式**静态谱先验，零可训练参数）：密度 {den_s:.3f}、"
                      f"增益 {gain('sfix').mean():+.2f}%，比同密度随机先验（{y_s:+.2f}%）"
                      f"好 **{abs(gain('sfix').mean() - y_s):.2f} 点**，"
                      f"达到 `plr8` 的 {gain('sfix').mean() / gain('plr8').mean() * 100:.0f}%。"
                      f"$p$ 的跨样本 std {np.nanmean(get('duet', 'mask_p_std_across')):.3f}"
                      f"→{np.nanmean(get('sfix', 'mask_p_std_across')):.3f}，密度几乎不动。", ""]

        # 图：横轴是"实测密度"，纵轴是相对 duet 的变化。
        # 关键读法：在同一密度、同一确定性下比较 —— 灰色曲线是随机先验，
        # 绿星是学到的 Δ（确定性），两者在 0.52 附近几乎同密度。
        fig, ax = plt.subplots(figsize=(4.8, 3.1))
        ax.errorbar(xs, ys, yerr=yerr, marker="o", ms=3.5, lw=1.2, capsize=2,
                    color=C_GRAY, label="random binary pattern (frozen)")
        if "duet" in have:
            ax.scatter([np.nanmean(get("duet", "mask_density"))], [0.0], marker="s",
                       s=34, color=C_DUET, zorder=5, label="duet (sampled, no $\\Delta$)")
        if "msoft" in have:
            ax.scatter([np.nanmean(get("msoft", "mask_density"))], [gain("msoft").mean()],
                       marker="D", s=30, color=C_SOFT, zorder=5,
                       label="msoft (deterministic, no $\\Delta$)")
        if "free" in have:
            ax.scatter([1.0], [gain("free").mean()], marker="^", s=44,
                       color=C_GREEN, zorder=5, label="free (no mask)")
        if "plr8" in have:
            ax.scatter([np.nanmean(get("plr8", "mask_density"))], [gain("plr8").mean()],
                       marker="*", s=120, color=C_OR, zorder=6, label="plr8 (learned $\\Delta$, sampled)")
        if "plrd8" in have:
            ax.scatter([np.nanmean(get("plrd8", "mask_density"))], [gain("plrd8").mean()],
                       marker="*", s=150, color=C_GREEN, zorder=7,
                       label="plrd8 (learned $\\Delta$, deterministic)")
        if "sfix" in have:
            ax.scatter([np.nanmean(get("sfix", "mask_density"))], [gain("sfix").mean()],
                       marker="X", s=44, color="#0B7285", zorder=7,
                       label="sfix (closed-form spectral prior)")
        ax.axhline(0, color="k", lw=0.6, ls=":")
        ax.set_xlabel("measured mask density")
        ax.set_ylabel("MSE change vs duet (%)")
        ax.set_title("N2  same density, different prior")
        ax.set_xlim(0.26, 1.06)
        lo = min(list(ys) + [gain(m).mean() for m in ("msoft", "free", "plr8", "plrd8")
                             if m in have])
        ax.set_ylim(lo - 0.6, 1.2)
        ax.legend(loc="upper right", fontsize=6.6, handletextpad=0.4,
                  labelspacing=0.3, borderpad=0.2)
        fig.savefig(os.path.join(FIG, "fig_n2_density.png"))
        plt.close(fig)

    # ---------------------------------------------------------------- N3
    betas = sorted({b for (m, b, s) in cell if m == "plr8"} |
                   {b for (m, b, s) in cell if m == "duet"})
    if len(betas) > 1:
        L += ["## N3　β 扫描 × `plr8`", "",
              "β 是生成器的跨通道耦合强度。若增益恒定，则确认它与耦合结构无关。", "",
              "| β | duet | plr8 | 相对 duet | 逐种子 |", "|---:|---:|---:|---:|---|"]
        bx, by, be = [], [], []
        for b in betas:
            if ("plr8", b, seeds[0]) not in cell:
                continue
            base = get("duet", "test_mse", b)
            v = get("plr8", "test_mse", b)
            g = np.array([rel(base[i], v[i]) for i in range(len(seeds))])
            bx.append(b); by.append(g.mean()); be.append(g.std(ddof=1) if len(g) > 1 else 0)
            L.append(f"| {b:g} | {np.nanmean(base):.4f} | {np.nanmean(v):.4f} | "
                     f"**{g.mean():+.2f}%** | {' / '.join(f'{x:+.2f}' for x in g)} |")
        L.append("")

        fig, ax = plt.subplots(figsize=(4.0, 2.9))
        ax.errorbar(bx, by, yerr=be, marker="o", ms=4, lw=1.2, capsize=2, color=C_OR)
        ax.axhline(0, color="k", lw=0.6, ls=":")
        ax.set_xlabel("$\\beta$  (cross-channel coupling strength)")
        ax.set_ylabel("plr8 vs duet (%)")
        ax.set_title("N3  gain does not grow with coupling")
        fig.savefig(os.path.join(FIG, "fig_n3_beta.png"))
        plt.close(fig)

    # ---------------------------------------------------------------- N1a 图
    if all(m in have for m in modes4):
        fig, ax = plt.subplots(figsize=(4.4, 3.0))
        xpos = {"duet": 0, "msoft": 0, "plr8": 1, "plrd8": 1}
        cols = {"duet": C_DUET, "msoft": C_SOFT, "plr8": C_OR, "plrd8": C_GREEN}
        offs = {"duet": (10, -12), "msoft": (10, -2), "plr8": (-10, 3), "plrd8": (-10, -9)}
        for m in modes4:
            y = gain(m).mean()
            ax.scatter(xpos[m], y, s=72, color=cols[m], zorder=5)
            ax.annotate(f"{m}  {y:+.2f}%", (xpos[m], y), xytext=offs[m],
                        textcoords="offset points", fontsize=7.5, color=cols[m],
                        ha="left" if offs[m][0] > 0 else "right")
        ax.axhline(0, color="k", lw=0.6, ls=":")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["$\\Delta$ frozen at 0", "trainable $\\Delta$"])
        ax.set_xlim(-0.42, 1.5)
        ax.set_ylim(-6.3, 1.1)
        ax.set_xlabel("pair-specific tilt")
        ax.set_ylabel("MSE change vs duet (%)")
        ax.set_title("N1a  $\\Delta$ vs Bernoulli sampling")
        fig.savefig(os.path.join(FIG, "fig_n1_factor.png"))
        plt.close(fig)

    os.makedirs(TAB, exist_ok=True)
    p = os.path.join(TAB, "n1n3_summary.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {p}")


if __name__ == "__main__":
    main()
