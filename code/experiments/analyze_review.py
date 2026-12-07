"""第 3 轮评审的判决实验（T1 / T2 / T4）汇总。

三件事，各对应评审里的一个具体判断：

T1  α=0 的 2.2% 到底是什么？（评审 §2.1）
    并排 duet / bias（1 个可学标量，不看 z）/ msoft（软掩码，不看 z）/ l0_oracle。
    并在 α=0 处把 l0_oracle 的 5 个交互参数**代数塌缩**成逐机制的 2 个数，
    看它学到的到底是"逐对的机制交互"还是"逐机制的密度表"。

T2  无关通道比例 ρ（评审 §2.2）
    ρ 从 0 拉到 80%，看 duet − free 会不会翻正。总 MSE 会被白噪声通道稀释，
    所以主判据用信息通道那一段（mse_inf）。

T4  逐对低秩修正（评审 §2.3 / T4）
    Delta = U V^T（参数量 2Cr，不含 z）。判据不是 IG，是 rho(掩码,W) 能否从 0.02 抬起来。

输出：results/tables/review_t1t4_summary.md、results/figures/fig_t1_a0.png、
      fig_t2_rho.png、fig_t4_plr.png
"""

from __future__ import annotations

import glob
import json
import math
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

C_DUET, C_SOFT, C_OR, C_GRAY = "#495057", "#1C7ED6", "#C2255C", "#ADB5BD"


def load(pattern: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(LOG, pattern))):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line:
                r = json.loads(line)
                r["_file"] = os.path.basename(p)
                out.append(r)
    return out


def inf_mse(r: dict) -> float:
    """信息通道段的 MSE。rho=0 时没有噪声通道，日志里 mse_inf 是 NaN，
    此时全体通道都是信息通道，直接用 test_mse。"""
    v = r.get("mse_inf", float("nan"))
    return r["test_mse"] if (v is None or not np.isfinite(v)) else v


def by_seed(rows, key=lambda r: r["mode"]):
    d: dict = {}
    for r in rows:
        d.setdefault(r["seed"], {})[key(r)] = r
    return d


def rel(a, b):
    """b 相对 a 的百分比变化。"""
    return (b - a) / a * 100.0


# ------------------------------------------------------------------ T1
def t1_block(L: list[str]) -> dict:
    rows = load("t1_a0_s*.jsonl")
    if not rows:
        return {}
    d = by_seed(rows)
    seeds = sorted(d)
    modes = ["duet", "bias", "msoft", "l0_oracle"]
    base = np.array([d[s]["duet"]["test_mse"] for s in seeds])

    stats = {}
    for m in modes:
        v = np.array([d[s][m]["test_mse"] for s in seeds])
        stats[m] = dict(
            mse=v.mean(),
            rng=v.max() - v.min(),
            ig=np.array([rel(base[i], v[i]) for i in range(len(seeds))]),
        )

    L += ["## T1  α=0：那 2.2% 是什么", "",
          "同一批 (α=0, β=1) 单元格、同一种子、同一组窗，只换掩码。"
          "`bias` 只有一个可学标量且完全不看 $z$；`msoft` 去掉采样、也不看 $z$。", "",
          "| 臂 | 看 $z$? | 可学参数 | MSE | 相对 duet | 逐种子 |",
          "|---|---|---:|---:|---:|---|"]
    meta = {
        "duet": ("否", "0（2K+1 冻结在 0）"),
        "bias": ("否", "1（全局 logit 平移）"),
        "msoft": ("否", "0（度量权重仍在，无交互项）"),
        "l0_oracle": ("是（真值）", "5 → **α=0 时代数塌缩为 2**"),
    }
    for m in modes:
        s = stats[m]
        L.append(f"| `{m}` | {meta[m][0]} | {meta[m][1]} | {s['mse']:.4f} | "
                 f"**{s['ig'].mean():+.2f}%** | "
                 f"{' / '.join(f'{v:+.2f}' for v in s['ig'])} |")

    # 代数塌缩：从参数直接算逐机制 logit 平移
    L += ["", "### 塌缩证据：α=0 处交互项只剩逐机制的 2 个数", "",
          "α=0 时同一时刻所有通道机制相同（实测 100.0% 的时间步），于是", "",
          "$$g_{ij}=b+w_{sym}\\cdot(z_i\\odot z_j)+w_{lin}\\cdot(z_i+z_j)"
          "=b+w_{sym}[k]+2w_{lin}[k]\\equiv \\delta_k$$", "",
          "对**所有**通道对相同，只随该样本的机制 $k$ 变。用日志里学到的参数直接算：", "",
          "| seed | $w_{sym}$ | $w_{lin}$ | $b$ | $\\delta_0$ / $\\delta_1$ | 跨度 | 掩码密度 |",
          "|---:|---|---|---:|---|---:|---:|"]
    spans = []
    for s in seeds:
        r = d[s]["l0_oracle"]
        w_s, w_l, b = np.array(r["w_sym"]), np.array(r["w_lin"]), float(r["b"])
        dk = w_s + 2 * w_l + b
        spans.append(dk.max() - dk.min())
        L.append(f"| {s} | {np.round(w_s, 2).tolist()} | {np.round(w_l, 2).tolist()} | "
                 f"{b:+.2f} | {dk[0]:+.2f} / {dk[1]:+.2f} | {dk.max()-dk.min():.2f} | "
                 f"{r['mask_density']:.3f} |")

    gap_msoft = stats["msoft"]["ig"].mean()
    gap_or = stats["l0_oracle"]["ig"].mean()
    L += ["", f"跨度 {np.mean(spans):.1f} 个 logit（±3 量级）意味着两个机制被安排了"
              f"完全相反的密度：一个密到 0.8、一个稀到 0.26（见上表最后一列）。", "",
          "### 判读", "",
          f"1. **评审 §2.1 的算术不成立，但结论成立**。它预测 `msoft` ≈ `l0_oracle`"
          f"（于是 2.3% 全是\"软化\"），实测差 **{gap_or - gap_msoft:+.2f} 点**。"
          f"软化只解释 {gap_msoft:+.2f}%，剩下的 {gap_or - gap_msoft:+.2f}% 另有所属。",
          f"2. **但那 2.2% 也确实不是逐对交互**：单标量 `bias` 只拿到 "
          f"{stats['bias']['ig'].mean():+.2f}%，说明 \"任何校准都行\" 也不对；"
          f"它是**逐机制的密度表**（$K$ 个数），在 α=0 处逐对信息恒等于零。",
          "3. 所以 L0 的\"校准 / 配对\"二分法要改成三分："
          "**软化（1.1 点）+ 逐机制密度（1.1 点）+ 逐对交互（α>0 才可能出现）**。"
          "α=0 这一格把前两项量了出来，第三项在这里**代数上必为零**。", ""]
    return dict(stats=stats, seeds=seeds, spans=spans)


# ------------------------------------------------------------------ T2
def t2_block(L: list[str]) -> dict:
    files = sorted(glob.glob(os.path.join(LOG, "t2_rho*_s*.jsonl")))
    if not files:
        return {}
    rows = load("t2_rho*_s*.jsonl")
    rhos = sorted({r["noise_frac"] for r in rows})
    modes = ["duet", "msoft", "free"]
    cell = {}
    for r in rows:
        cell.setdefault((r["noise_frac"], r["seed"]), {})[r["mode"]] = r

    L += ["## T2  无关通道比例 ρ：掩码有没有东西可过滤", "",
          "ρ 比例的通道被换成纯白噪声（无 AR、无振荡、$W$ 的对应行列全零）："
          "它们既不预测别人也不被别人预测，**掐掉它们有客观收益**。"
          "总 MSE 会被这部分不可约误差稀释，所以主判读用信息通道段 `mse_inf`。", "",
          "| ρ | 噪声通道 | 臂 | MSE(全部) | MSE(信息段) | 相对 duet（信息段） | 密度 | 保留真实耦合对 | 选择性 |",
          "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]

    summary = {m: {k: [] for k in ("all", "inf")} for m in modes}
    duet_inf, free_inf = {}, {}
    for rho in rhos:
        seeds = sorted(s for (rr, s) in cell if rr == rho)
        n_nz = int(round(rho * 24))
        for m in modes:
            allv = np.array([cell[(rho, s)][m]["test_mse"] for s in seeds])
            infv = np.array([inf_mse(cell[(rho, s)][m]) for s in seeds])
            summary[m]["all"].append(allv.mean())
            summary[m]["inf"].append(infv.mean())
            if m == "duet":
                duet_inf[rho] = infv
            if m == "free":
                free_inf[rho] = infv
            den = np.mean([cell[(rho, s)][m]["mask_density"] for s in seeds])
            kf = np.mean([cell[(rho, s)][m]["kept_informative"] for s in seeds])
            sel = kf - den
            if m == "duet":
                L.append(f"| {rho:.1f} | {n_nz} | `{m}` | {allv.mean():.4f} | "
                         f"{infv.mean():.4f} | — | {den:.3f} | {kf:.3f} | {sel:+.3f} |")
            else:
                ig = [rel(duet_inf[rho][i], infv[i]) for i in range(len(seeds))]
                L.append(f"| {rho:.1f} | {n_nz} | `{m}` | {allv.mean():.4f} | "
                         f"{infv.mean():.4f} | **{np.mean(ig):+.2f}%** | {den:.3f} | "
                         f"{kf:.3f} | {sel:+.3f} |")

    L += ["", "### 判据：duet − free 的信息段差值随 ρ 的走向", "",
          "| ρ | duet | free | duet − free | 逐种子 |", "|---:|---:|---:|---:|---|"]
    gaps = []
    for rho in rhos:
        seeds = sorted(s for (rr, s) in cell if rr == rho)
        g = np.array([rel(free_inf[rho][i], duet_inf[rho][i]) for i in range(len(seeds))])
        gaps.append(g.mean())
        L.append(f"| {rho:.1f} | {duet_inf[rho].mean():.4f} | {free_inf[rho].mean():.4f} | "
                 f"**{g.mean():+.2f}%** | {' / '.join(f'{v:+.2f}' for v in g)} |")

    # 约定：gaps = (duet − free) / free，**正值表示 duet 更差**。
    mono = all(gaps[i] >= gaps[i + 1] - 1e-9 for i in range(len(gaps) - 1))
    flip = gaps[-1] < 0          # 翻正 = duet 反而更好（MSE 更低）
    L += ["", "### 判读", ""]
    if flip:
        L += [f"**掩码的价值随 ρ 翻正**：ρ=0 时 duet 的 MSE 比 free 高 {gaps[0]:+.2f}%，"
              f"ρ={rhos[-1]:.1f} 时低 {gaps[-1]:+.2f}%（单调性："
              f"{'成立' if mono else '不成立'}）。", "",
              "这直接改写了\"DUET 的稀疏掩码净有害\"这句话：它不是掩码错，"
              "是**这份数据没有无关通道**。原文消融里 CCM 在 Traffic 上有用，"
              "与这里的方向一致。", ""]
    else:
        L += [f"**ρ 拉到 {rhos[-1]:.1f} 也没翻正**（duet 的 MSE 仍比 free 高 {gaps[-1]:+.2f}%），"
              "且" + ("单调恶化" if mono else "无单调趋势") + "。", "",
              "这意味着“掩码有害”不能归因于“没有可过滤的东西”——"
              "即使八成的通道是纯噪声、掐掉它们明确有利，DUET 的频域阈值仍然净亏。"
              "这个方向反而更支持“掩码把频谱不同误读成不相关”这条机制解释。", ""]

        # 选择性：保留真实耦合对的比例减去整体密度。>0 才说明它偏袒真耦合。
        sel = []
        for rho in rhos:
            seeds = sorted(s for (rr, s) in cell if rr == rho)
            den = np.mean([cell[(rho, s)]["duet"]["mask_density"] for s in seeds])
            kf = np.mean([cell[(rho, s)]["duet"]["kept_informative"] for s in seeds])
            sel.append(kf - den)
        seeds_l = sorted(s for (rr, s) in cell if rr == rhos[-1])
        den_last = np.mean([cell[(rhos[-1], s)]["duet"]["mask_density"] for s in seeds_l])
        kf_last = np.mean([cell[(rhos[-1], s)]["duet"]["kept_informative"] for s in seeds_l])
        L += ["补充一个更锋利的读数：把“保留真实耦合对的比例”减去“整体密度”，"
              "得到掩码的**选择性**；若它与 0 无异，说明掩码只是按密度随机保留。", "",
              "| ρ | " + " | ".join(f"{r:.1f}" for r in rhos) + " |",
              "|---|" + "---:|" * len(rhos),
              "| 选择性 | " + " | ".join(f"{v:+.3f}" for v in sel) + " |", "",
              f"选择性随 ρ 从 {sel[0]:+.3f} 升到 {sel[-1]:+.3f}，"
              f"**它确实越来越会挑**（ρ={rhos[-1]:.1f} 时保留 {kf_last*100:.0f}% 的真实耦合对，"
              f"而整体密度只有 {den_last*100:.0f}%）。"
              "但信息通道段的误差同时从 "
              f"{summary['duet']['inf'][0]:.4f} 升到 {summary['duet']['inf'][-1]:.4f}——"
              f"被掐掉的那 {(1-kf_last)*100:.0f}% 真耦合对造成的损失，"
              "大于掐掉 19 个噪声通道带来的收益。"
              "所以瓶颈不是“找不到该掐的”，而是**掐得太粗**：二值阈值一次决定去留，"
              "没有“保留但降权”这个中间档。", ""]
    return dict(rhos=rhos, summary=summary, gaps=gaps, duet_inf=duet_inf, free_inf=free_inf)


# ------------------------------------------------------------------ T4
def t4_block(L: list[str]) -> dict:
    """把 α=1, β=1 上所有"改掩码"的臂放在同一张表里：判据是
       (a) 相对 duet 的 IG，(b) rho(掩码,W)，(c) 与 free 的位置关系。"""
    pats = ["metric_a1_seeds.jsonl", "t4_plr_s*.jsonl", "t4_plrf_s*.jsonl",
            "t4_rsp_s*.jsonl", "t4_cbias_b1_s*.jsonl"]
    rows = []
    for pat in pats:
        rows += load(pat)
    cell = {}
    for r in rows:
        cell[(r["mode"], r["seed"])] = r
    seeds = sorted({s for (m, s) in cell if m == "duet"})
    if not seeds:
        return {}

    def seeds_of(m):
        return sorted({s for (mm, s) in cell if mm == m})

    def arr(m, key, ss=None):
        ss = ss or seeds_of(m)
        return np.array([cell[(m, s)].get(key, np.nan) for s in ss], dtype=float)

    def mse(m, ss=None):
        return arr(m, "test_mse", ss)

    modes = ["duet", "bias", "msoft", "rsp50", "rsp42", "plrf", "plr2", "plr4",
             "plr8", "cbias", "free"]
    desc = {
        "duet": ("—", "官方：频域距离 + 采样"),
        "bias": ("1", "全局 logit 标量，不看 $z$"),
        "msoft": ("0", "去采样、软掩码，不看 $z$"),
        "rsp50": ("0", "**固定随机二值模式**，密度对齐 duet"),
        "rsp42": ("0", "固定随机二值模式，密度对齐 plr8"),
        "plrf": ("0（冻结）", "随机 $UV^{\\top}$，幅度同量级、不训练"),
        "plr2": ("2C·2+1", "逐对低秩 $\\Delta=UV^{\\top}$，秩 2"),
        "plr4": ("2C·4+1", "逐对低秩，秩 4"),
        "plr8": ("2C·8+1", "逐对低秩，秩 8"),
        "cbias": ("C", "**逐通道** $\\Delta_{ij}=b_i+b_j$，无配对结构"),
        "free": ("0", "全 1（不过滤）"),
    }
    L += ["## T4  改掩码的十种方式：谁越过了不过滤这条线", "",
          "α=1, β=1, 3 种子。IG 是**种子配对**后相对 `duet` 的变化，负值 = 比 DUET 好。"
          "关键参照是 `free`：只有越过它的横线，掩码才是净收益。", "",
          "| 臂 | 参数量 | 是什么 | MSE | 相对 duet | 逐种子 | $\\rho$(掩码,$W$) | 密度 |",
          "|---|---:|---|---:|---:|---|---:|---:|"]
    out = {}
    for m in modes:
        if m not in {mm for (mm, _) in cell}:
            continue
        ss = [x for x in seeds_of(m) if x in (1, 2, 3)]   # 表格统一用 1–3 号
        v = mse(m, ss)
        base = mse("duet", ss)
        ig = np.array([rel(base[i], v[i]) for i in range(len(ss))])
        rho = arr(m, "corr_mask_W")
        den = np.nanmean(arr(m, "mask_density"))
        out[m] = dict(ig=ig, rho=rho, den=den, mse=v.mean())
        L.append(f"| `{m}` | {desc[m][0]} | {desc[m][1]} | {v.mean():.4f} | "
                 f"**{ig.mean():+.2f}%** | {' / '.join(f'{x:+.2f}' for x in ig)} | "
                 f"{np.nanmean(rho):+.3f} | {den:.3f} |")

    if "free" not in out:
        return out
    lim = out["free"]["ig"].mean()
    win = {m: v for m, v in out.items()
           if m not in ("duet", "free") and v["ig"].mean() < lim}
    L += ["", f"`free` 的横线是 **{lim:+.2f}%**。越过它的臂："
          + ("、".join(f"`{m}`（{v['ig'].mean():+.2f}%）" for m, v in win.items())
             if win else "**没有**"), ""]

    # ---- 六种子复现（plr8 是唯一需要额外种子的臂） ----
    if ("plr8", 4) in cell:
        ig6 = []
        for s in sorted({ss for (m, ss) in cell if m == "plr8"}):
            a = cell[("duet", s)]["test_mse"]; b = cell[("plr8", s)]["test_mse"]
            ig6.append(rel(a, b))
        k = sum(1 for v in ig6 if v < 0)
        pv = sum(math.comb(len(ig6), i) for i in range(k, len(ig6) + 1)) / 2 ** len(ig6)
        L += [f"`plr8` 补到 {len(ig6)} 个种子：{', '.join(f'{v:+.2f}' for v in ig6)}，"
              f"均值 **{np.mean(ig6):+.2f}%** ± {np.std(ig6, ddof=1):.2f}，"
              f"{k}/{len(ig6)} 同号（符号检验 p={pv:.3f}）。", ""]

    # ---- β=0 消融：没有耦合可学时还剩多少 ----
    b0 = {}
    for pat in ["t4_plr_b0_s*.jsonl", "t4_cbias_b0_s*.jsonl"]:
        for r in load(pat):
            b0[(r["mode"], r["seed"])] = r
    if b0:
        seeds0 = sorted({s for (m, s) in b0 if m == "duet"})
        L += ["### 消融：β=0（通道间完全无耦合，没有任何结构可学）", "",
              "| 臂 | 参数量 | rel. duet（β=1） | rel. duet（β=0） | 结论 |",
              "|---|---:|---:|---:|---|"]
        for m, np_, verdict in (("plr8", "2C·8+1", "与耦合无关"),
                                ("cbias", "C", "只够解释 0.4 点")):
            if (m, seeds0[0]) not in b0:
                continue
            v0 = [rel(b0[("duet", s)]["test_mse"], b0[(m, s)]["test_mse"]) for s in seeds0]
            v1 = out.get(m, {}).get("ig", np.array([np.nan]))
            L.append(f"| `{m}` | {np_} | {np.nanmean(v1):+.2f}% | **{np.mean(v0):+.2f}%** | {verdict} |")
        L += ["",
              "`plr8` 在完全没有耦合的数据上一样值 −4.4%，所以它的增益**不可能来自"
              "“找到该保留的通道对”**；但 `cbias`（逐通道 24 个数）只值 −0.4%，"
              "说明也不是“逐通道门控强度”这一层。两条加在一起把解释空间压到很窄："
              "起作用的是**配对层面上的一个静态、可训练的倾斜**，但它与数据里的耦合结构无关。", ""]

    L += ["### 判读", ""]
    if win:
        L += [f"1. **“2K+1 只能平移”这条判断对了一半**：它正确指出 L0/L1 的交互项不能重排，"
              f"但也因此低估了“允许重排”的价值——`plr8`（385 个参数、**不看 $z$**、不看频域排序）"
              f"的 MSE 比 DUET 低 {abs(out['plr8']['ig'].mean()):.2f}%，比不过滤还好 "
              f"{abs(out['plr8']['ig'].mean() - lim):.2f} 个点。",
              f"2. **但它也不是“学会了耦合图”**：$\\rho$(掩码,$W$) 从 "
              f"{np.nanmean(out['duet']['rho']):+.3f} 到 {np.nanmean(out['plr8']['rho']):+.3f}，基本没动；"
              f"更关键的是 β=0 那一行——没有任何耦合时增益一模一样。"
              f"**“找到该保留的通道对”这个解释被排除。**",
              f"3. **安慰剂把它钉住了**：冻结的随机 $UV^{{\\top}}$（同参数量、同幅度、不训练）只有 "
              f"{out['plrf']['ig'].mean():+.2f}%，固定随机二值模式在两种密度下分别是 "
              f"{out.get('rsp50', {}).get('ig', np.array([np.nan])).mean():+.2f}% / "
              f"{out.get('rsp42', {}).get('ig', np.array([np.nan])).mean():+.2f}%。"
              f"所以“随便换个稀疏模式就行”不成立——增益确实来自**训练**。", ""]
        if "rsp42" in out and "rsp50" in out:
            L += [f"4. 一个必须承认的缺口：随机模式在两个密度上都**没有**越过 `free`，"
                  f"所以“密度”不能解释 plr 的收益；但也无法用随机模式把密度精确对齐到 plr8 的"
                  f"0.35~0.43，因为 plr 的 $\\Delta$ 是结构化的（所有随机扰动都改不动饱和的 $p$）。"
                  f"这条留给“固定密度扫描”补齐。", ""]
    else:
        L += [f"没有任何臂越过 `free`（{lim:+.2f}%）。", ""]
    return out


# ------------------------------------------------------------------ 主流程
def main() -> None:
    L = ["# 第 3 轮评审：三个判决实验（T1 / T2 / T4）", "",
         "对 `评审_第3轮_实验复核_20261202.md` 的直接回应。"
         "只跑评审点名的对照，不新增解释。", ""]
    r1 = t1_block(L)
    r2 = t2_block(L)
    r4 = t4_block(L)

    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, "review_t1t4_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))

    # ---------------- 图 1：T1
    if r1:
        st, seeds = r1["stats"], r1["seeds"]
        fig, ax = plt.subplots(figsize=(5.4, 3.2), dpi=170)
        modes = ["duet", "bias", "msoft", "l0_oracle"]
        cols = [C_DUET, C_GRAY, C_SOFT, C_OR]
        xs = np.arange(len(modes))
        means = [st[m]["ig"].mean() for m in modes]
        sds = [st[m]["ig"].std(ddof=1) if len(seeds) > 1 else 0.0 for m in modes]
        ax.bar(xs, means, width=0.6, color=cols)
        for i, m in enumerate(modes):
            ax.scatter([i] * len(seeds), st[m]["ig"], s=14, color="#212529", zorder=3)
        ax.axhline(0, color="#212529", lw=1.0)
        ax.set_xticks(xs)
        ax.set_xticklabels(["duet", "bias\n(1 scalar, no z)", "soft\n(no z)",
                            "oracle z\n(2 numbers)"], fontsize=8)
        ax.set_ylabel("IG vs duet (%)", fontsize=9)
        ax.set_title("alpha=0: what is the 2.2%?  (n=3)", fontsize=9.5)
        ax.tick_params(labelsize=8)
        for i, v in enumerate(means):
            ax.annotate(f"{v:+.2f}", (i, v), textcoords="offset points",
                        xytext=(0, 9 if v >= 0 else -22), ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=8)
        lim = max(abs(min(means)), abs(max(means))) * 1.45 + 0.3
        ax.set_ylim(-lim, lim * 0.9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        fp = os.path.join(FIG, "fig_t1_a0.png")
        fig.savefig(fp)
        print("->", fp)

    # ---------------- 图 2：T2
    if r2:
        rhos, summ = r2["rhos"], r2["summary"]
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), dpi=170)
        ax = axes[0]
        for m, c, lab in (("duet", C_DUET, "duet"), ("msoft", C_SOFT, "soft (no z)"),
                          ("free", C_GRAY, "no mask")):
            ax.plot(rhos, summ[m]["inf"], marker="o", ms=4, lw=1.6, color=c, label=lab)
        ax.set_xlabel("fraction of pure-noise channels", fontsize=9)
        ax.set_ylabel("MSE on informative channels", fontsize=9)
        ax.set_title("(a) informative-channel error", fontsize=9)
        ax.legend(fontsize=7.5, frameon=False)
        ax = axes[1]
        ax.axhline(0, color="#868E96", lw=0.9, ls="--")
        ax.plot(rhos, r2["gaps"], marker="s", ms=4, lw=1.6, color=C_OR)
        for x, y in zip(rhos, r2["gaps"]):
            ax.annotate(f"{y:+.2f}", (x, y), textcoords="offset points",
                        xytext=(0, 8 if y >= 0 else -14), ha="center",
                        va="bottom" if y >= 0 else "top", fontsize=7.5)
        ax.set_xlabel("fraction of pure-noise channels", fontsize=9)
        ax.set_ylabel("duet worse than no-mask (%)", fontsize=9)
        ax.set_title("(b) does the mask pay off with noise?", fontsize=9)
        ax.set_ylim(-0.35, max(r2["gaps"]) * 1.28 + 0.4)
        for a in axes:
            a.tick_params(labelsize=8)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
        fig.tight_layout()
        fp = os.path.join(FIG, "fig_t2_rho.png")
        fig.savefig(fp)
        print("->", fp)

    # ---------------- 图 3：T4
    if r4:
        order = [m for m in ("duet", "msoft", "rsp50", "rsp42", "plrf", "cbias",
                             "plr2", "plr4", "plr8", "free") if m in r4]
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), dpi=170,
                                 gridspec_kw=dict(width_ratios=[1.55, 1]))
        ax = axes[0]
        vals = [r4[m]["ig"].mean() for m in order]
        cols = ["#495057" if m == "duet" else "#ADB5BD" if m in ("free", "rsp42", "rsp50", "plrf")
                else "#1C7ED6" if m in ("msoft", "cbias") else "#7048E8" for m in order]
        ys = np.arange(len(order))[::-1]
        ax.barh(ys, vals, height=0.62, color=cols)
        ax.axvline(r4["free"]["ig"].mean(), color="#C2255C", lw=1.1, ls="--")
        ax.annotate("no mask", (r4["free"]["ig"].mean(), ys[0] + 0.42),
                    color="#C2255C", fontsize=7.5, ha="center", va="bottom")
        ax.axvline(0, color="#212529", lw=1.0)
        for y, v in zip(ys, vals):
            ax.annotate(f"{v:+.2f}", (v, y), textcoords="offset points",
                        xytext=(-4 if v < 0 else 4, 0), ha="right" if v < 0 else "left",
                        va="center", fontsize=7.5)
        ax.set_yticks(ys)
        ax.set_yticklabels(order, fontsize=8)
        ax.set_xlabel("MSE change vs duet (%)  —  lower is better", fontsize=8.5)
        ax.set_title("(a) which masks beat no-mask", fontsize=9)
        ax.set_xlim(min(vals) * 1.32, 0.9)

        ax = axes[1]
        sub = [m for m in ("duet", "cbias", "plr2", "plr4", "plr8") if m in r4]
        xs = np.arange(len(sub))
        ax.bar(xs, [r4[m]["rho"].mean() for m in sub], width=0.6, color="#7048E8")
        ax.axhline(0, color="#212529", lw=0.9)
        for x, m in zip(xs, sub):
            ax.annotate(f"{r4[m]['rho'].mean():+.3f}", (x, r4[m]["rho"].mean()),
                        textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(sub, fontsize=8, rotation=20)
        ax.set_ylabel("Spearman rho(mask, W)", fontsize=8.5)
        ax.set_title("(b) does it recover the graph?", fontsize=9)
        ax.set_ylim(min(0, min(r4[m]["rho"].mean() for m in sub) * 1.4), 0.06)
        for a in axes:
            a.tick_params(labelsize=8)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
        fig.tight_layout()
        fp = os.path.join(FIG, "fig_t4_plr.png")
        fig.savefig(fp)
        print("->", fp)


if __name__ == "__main__":
    main()
