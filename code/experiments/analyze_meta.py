"""§3.3 池化：把四个数据集的 `free` / `nop` 合成一个 random-effects 估计。

为什么要池化：四个数据集各自都没越过 MDE，于是每一条都只能写"不可分辨"。
但四条都同向、且量级都在 1 点内——如果把它们合成一个 pooled 估计，CI 收到 ±0.6，
就可以写"**在该协议下 pooled 等价于 ±0.6%**"，比"四个都判不了"强一档。

方法：DerSimonian–Laird（随机效应）。每个数据集给 (效应, se)，se 由配对差的 sd/√n 得；
`τ²` 估计研究间异质，`μ_RE` 与 95% CI 一起报。同时报固定效应，便于看清 τ² 的影响。

判据（评审 §五 第 3 行）：pooled 95% CI 落在 ±0.6 内 → "pooled 等价"。

    python -m experiments.analyze_meta
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from experiments.analyze_r7 import FILES, free_of, load, seeds_of   # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(HERE))
TAB = os.path.join(PROJECT, "results", "tables")
DS = ["ETTh1", "ETTm1", "Weather", "ETTh2"]


def collect(arm: str) -> list[dict]:
    """每个数据集一行：均值、sd、n、se。"""
    out = []
    for ds in DS:
        rr = load(FILES[ds])
        du = seeds_of(rr, "duet")
        if arm == "free":
            ref = next((r for r in rr if r["mode"] == "duet"), None)
            fr, _, _, _ = free_of(ds, ref)
            s = sorted(set(du) & set(fr))
            g = np.array([(fr[k] - du[k]) / du[k] * 100 for k in s])
        else:                                   # nop
            nop = seeds_of(rr, "nop")
            s = sorted(set(du) & set(nop))
            g = np.array([(nop[k] - du[k]) / du[k] * 100 for k in s])
        if len(g) < 2:
            continue
        out.append(dict(dataset=ds, mean=float(g.mean()), sd=float(g.std(ddof=1)),
                        n=len(g), se=float(g.std(ddof=1) / np.sqrt(len(g))),
                        g=g.tolist()))
    return out


def dl(rows: list[dict]) -> dict:
    """DerSimonian–Laird 随机效应。"""
    y = np.array([r["mean"] for r in rows])
    se = np.array([r["se"] for r in rows])
    w = 1.0 / se ** 2
    mu_fe = float((w * y).sum() / w.sum())
    Q = float((w * (y - mu_fe) ** 2).sum())
    df = len(y) - 1
    C = float(w.sum() - (w ** 2).sum() / w.sum())
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    ws = 1.0 / (se ** 2 + tau2)
    mu = float((ws * y).sum() / ws.sum())
    se_mu = float(np.sqrt(1.0 / ws.sum()))
    I2 = max(0.0, (Q - df) / Q) * 100 if Q > 0 else 0.0
    return dict(mu=mu, se=se_mu, lo=mu - 1.96 * se_mu, hi=mu + 1.96 * se_mu,
                tau2=tau2, Q=Q, df=df, I2=I2, mu_fe=mu_fe, se_fe=float(np.sqrt(1.0 / w.sum())))


def nop_density() -> list[dict]:
    """`nop` 与 `duet` 的**实际边数**（评审 §2.2 末段）。

    `nop` 是 `A=I` 冻结、掩码全参数清零的臂，但采样器还在，所以它的实际密度是
    `q(p)` 而不是 `½Σp̄`；duet 的 `A` 训练后会变，密度又不同。若两者差 >10%，
    「零参数等价」那句话要加「在密度略有差异的前提下」。边数直接取日志里的
    `mask_edges`（= `½·Σ_{i≠j} M̄`，测试段逐批累加后除以窗数），不需要重训。
    """
    out = []
    for ds in DS:
        rr = load(FILES[ds])
        du = {r["seed"]: r["mask_edges"] for r in rr
              if r["mode"] == "duet" and r.get("mask_edges")}
        nop = {r["seed"]: r["mask_edges"] for r in rr
               if r["mode"] == "nop" and r.get("mask_edges")}
        s = sorted(set(du) & set(nop))
        if not s:
            continue
        d = np.array([du[k] for k in s])
        m = np.array([nop[k] for k in s])
        rel = (m - d) / d * 100
        out.append(dict(dataset=ds, n=len(s), duet=float(d.mean()), nop=float(m.mean()),
                        rel=float(rel.mean()), rel_max_abs=float(np.abs(rel).max())))
    return out


def main() -> int:
    L = ["# §3.3 池化：`free` / `nop` 的 random-effects 合成\n",
         "配对量 `(臂 − duet)/duet×100`，单位 %。`free` 为正 = 掩码有用；"
         "`nop` 为正 = 零参数掩码更差。\n"]
    res = {}
    for arm in ("free", "nop"):
        rows = collect(arm)
        m = dl(rows)
        res[arm] = dict(rows=rows, meta=m)
        L += [f"## {arm}\n",
              "| 数据集 | 种子 | 效应 % | sd | se | 权重(RE) | 权重占比 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        wsum = sum(1 / (r["se"] ** 2 + m["tau2"]) for r in rows)
        for r in rows:
            w = 1 / (r["se"] ** 2 + m["tau2"])
            L.append(f"| {r['dataset']} | {r['n']} | {r['mean']:+.2f} | "
                     f"{r['sd']:.2f} | {r['se']:.2f} | {w:.2f} | {w/wsum*100:.1f}% |")
        L += ["",
              f"**pooled（RE）μ = {m['mu']:+.2f}%（95% CI {m['lo']:+.2f} … {m['hi']:+.2f}）**；"
              f"固定效应 μ = {m['mu_fe']:+.2f}%（±{1.96*m['se_fe']:.2f}）；"
              f"τ² = {m['tau2']:.2f}，I² = {m['I2']:.0f}%，Q = {m['Q']:.2f}（df={m['df']}）。",
              ""]
        inside = abs(m["lo"]) <= 0.6 and abs(m["hi"]) <= 0.6
        L += [f"判据（CI 落在 ±0.6 内）：**{'成立' if inside else '不成立'}**。", ""]
        # 权重集中度：CI 是不是某一个数据集撑出来的
        dom = max(rows, key=lambda r: 1 / (r["se"] ** 2 + m["tau2"]))
        dsh = 1 / (dom["se"] ** 2 + m["tau2"]) / wsum * 100
        eq = float(np.mean([r["mean"] for r in rows]))
        L += [f"- 权重最集中的是 **{dom['dataset']}（{dsh:.1f}%）**；等权平均 "
              f"{eq:+.2f}%，点估计范围 {min(r['mean'] for r in rows):+.2f} … "
              f"{max(r['mean'] for r in rows):+.2f}。", ""]
        if dsh >= 80:
            L += [f"> **这个 CI 是 {dom['dataset']} 的 CI，不是跨数据集的。** "
                  f"τ²=0 时随机效应退化成逆方差加权，而 {dom['dataset']} 的 se 比第二大权重的"
                  "小一个量级，于是合并结果几乎只反映它一个。写作时只能说「四个点估计落在"
                  f"±0.6% 内、合并值由 {dom['dataset']} 主导」，不能说「跨数据集 pooled 等价」。"
                  "要让 pooled 真正跨数据集，需要 hierarchical/Bayesian 模型或等权 + "
                  "prediction interval；对这个量级的数据不值得，报四个数就够。\n"]

    L += ["## 判读\n",
          "池化不改变每个数据集内的 `p` 值，它改变的是**能主张什么**：",
          "- 只能写「四个数据集的点估计全部落在 ±0.6% 内」+「合并值及其 CI」，"
          "并同时标出权重占比；把 CI 当作跨数据集精度是过度声明（ETTh1 一类只占三五个种子的"
          "数据集 se 小，会把别的数据集压成背景）；",
          "- τ² 的大小说明四个数据集能不能被当作同一总体。τ² 大 ⟹ 合并本身也不该被信任，"
          "此时应直接报四个数而不是一个 pooled 数（`free` 就是这种情形：I²=68%）。",
          ""]

    # ---- 附：nop 的实际密度（评审 §2.2）
    dr = nop_density()
    res["nop_density"] = dr
    L += ["## 附：`nop` 与 `duet` 的实际边数（为什么等价句要交代密度）\n",
          "`nop` 冻结 `A=I`、掩码参数为 0，但采样器仍在，因此它的实际密度是 `q(p)`；"
          "duet 的 `A` 训练后会变，密度又是另一个值。取日志里的 `mask_edges`，逐种子配对。\n",
          "| 数据集 | 种子 | duet 边数 | nop 边数 | 差 % | 最大单点差 % |",
          "|---|---:|---:|---:|---:|---:|"]
    for r in dr:
        L.append(f"| {r['dataset']} | {r['n']} | {r['duet']:.2f} | {r['nop']:.2f} | "
                 f"{r['rel']:+.1f} | {r['rel_max_abs']:.1f} |")
    L.append("")
    if dr:
        worst = max(dr, key=lambda r: abs(r["rel"]))
        big = [r["dataset"] for r in dr if abs(r["rel"]) > 10]
        L.append(f"最大失配在 **{worst['dataset']}（{worst['rel']:+.1f}%）**。"
                 + ("差 >10% 的有 " + "、".join(big) + " ⟹ 「零参数等价」那句必须加"
                    "「在密度略有差异的前提下」。"
                    if big else
                    "全部 <10% ⟹ 等价句不必加密度限定，但仍应报出这一列（读者会问）。"))
        L.append("")
    p = os.path.join(TAB, "meta_pooled.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(TAB, "meta_pooled.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("\n".join(L))
    print(f"落盘 -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
