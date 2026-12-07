"""谱异质度剂量-响应汇总：结构贡献是否随 H 单调。

因变量必须用**相对量**：绝对 mse 随 H 显著上升（主频变高 → 更难预测），
那是任务难度不是结构价值。所以报
    Δ(H) = (mse_rspd(H) − mse_duet(H)) / mse_duet(H) × 100
即"把边身份打乱要付多少代价"。

判据（评审 §4.2）：Δ 随 H 单调 ⟹ 符号翻转（历史 ETTm1 +1.24 vs Weather −2.97）
有机制；非单调 ⟹ 结构价值与谱异质度无关，仍按"谱几何的通道间相对性"写。

    python -m experiments.analyze_spread
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOG = next((p for p in (
    os.path.join(ROOT, "results", "logs", "spread_sweep.jsonl"),
    os.path.join(HERE, "..", "results", "logs", "spread_sweep.jsonl"),
) if os.path.exists(p)), os.path.join(ROOT, "results", "logs", "spread_sweep.jsonl"))


def spearman(a, b) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    if not os.path.exists(LOG):
        print(f"缺 {LOG}")
        return 1
    rows = [json.loads(l) for l in open(LOG, encoding="utf-8")]
    # (H, mode) -> 逐种子 mse
    agg = collections.defaultdict(dict)
    for r in rows:
        H = r.get("freq_spread", 0.0)
        agg[(H, r["mode"])][r["seed"]] = r["test_mse"]

    Hs = sorted({H for H, _ in agg})
    modes = sorted({m for _, m in agg})
    print(f"档位 H = {Hs}\n臂 = {modes}\n")

    lines = ["# 谱异质度剂量-响应（合成，freq_by=channel）", "",
             "Δ(H) = (mse_rspd − mse_duet)/mse_duet × 100，正 = duet 更好（结构有价值）。",
             "free 作参考（取消稀疏的代价）。", "",
             "| H | duet mse | rspd mse | free mse | Δ(duet−rspd) % | Δ(duet−free) % |",
             "|---:|---:|---:|---:|---:|---:|"]

    delta = []
    for H in Hs:
        d = agg.get((H, "duet"), {})
        rp = agg.get((H, "rspd"), {})
        fr = agg.get((H, "free"), {})
        seeds = sorted(set(d) & set(rp))
        if not seeds:
            continue
        dm = float(np.mean([d[s] for s in seeds]))
        rm = float(np.mean([rp[s] for s in seeds]))
        fm = float(np.mean([fr[s] for s in seeds])) if fr else float("nan")
        diffs = [(rp[s] - d[s]) / d[s] * 100 for s in seeds]
        dfree = ([(fr[s] - d[s]) / d[s] * 100 for s in seeds if s in fr]
                 if fr else [float("nan")])
        delta.append((H, float(np.mean(diffs))))
        lines.append(f"| {H:.2f} | {dm:.4f} | {rm:.4f} | {fm:.4f} | "
                     f"**{np.mean(diffs):+.2f}** | {np.mean(dfree):+.2f} |")
        print(f"H={H:.2f} duet {dm:.4f} rspd {rm:.4f} free {fm:.4f} "
              f"Δ {np.mean(diffs):+.2f}% ±{np.std(diffs, ddof=1):.2f} n={len(seeds)}")

    if len(delta) >= 3:
        hs = np.array([d[0] for d in delta])
        ds = np.array([d[1] for d in delta])
        rho = spearman(hs, ds)
        mono = all(np.diff(ds) > 0) or all(np.diff(ds) < 0)
        print(f"\nSpearman(H, Δ) = {rho:+.3f}；严格单调 = {mono}")
        lines += ["", f"**Spearman(H, Δ) = {rho:+.3f}**；严格单调 = {mono}。", ""]
        if mono and rho > 0.9:
            lines.append("判决：**单调** ⟹ 结构贡献随谱异质度上升，符号翻转有机制。")
        else:
            lines.append("判决：**不单调** ⟹ 结构价值与谱异质度无单调关系；"
                         "主张仍按「谱几何隐含的通道间相对性」写，不引机制解释。")

    out = os.path.join(ROOT, "results", "tables", "spread_dose_response.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n落盘 -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
