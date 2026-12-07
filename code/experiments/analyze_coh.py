"""相干掩码对照汇总：coh / plv / 同密度随机 vs duet（逐种子配对）。

输出 Markdown 表（`results/tables/coh_mask.md`）+ 控制台摘要。

判据（第 5 轮评审 §4.1）：
  Weather 上 ≥1 点（mse 相对改善 ≥1%）且 ETTm1 不输（差 ≤0.3%）
  → 论文从"解剖"升级为"诊断 + 修复"
  否则解剖照样成立，并多一条"相位信息也不值钱"的边界。

    python -m experiments.analyze_coh
"""
from __future__ import annotations

import collections
import glob
import json
import os
import sys
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# 各数据集的 duet 官方基线文件（同种子配对用）
DUET_FILES = {
    "ETTh1": "real_ETTh1_official",
    "ETTh2": "pre_reg_official_dfree_ETTh2",
    "ETTm1": "official_sfix_ETTm1",
    "Weather": "official_sfix_Weather",
    "Electricity": "elec321_official",
}


def _load(name: str) -> list[dict]:
    p = os.path.join(ROOT, "results", "logs", f"{name}.jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def _seed_map(rows: list[dict], mode: str) -> dict[int, float]:
    d = {}
    for r in rows:
        if r.get("mode") == mode:
            d[r["seed"]] = r["test_mse"]
    return d


def _sign_p(diffs: list[float]) -> float:
    """双侧符号检验：2·min(P(X≥pos), P(X≤pos))，X~Bin(n,1/2)。"""
    n = len(diffs)
    if n == 0:
        return float("nan")
    pos = sum(d > 0 for d in diffs)
    p_hi = sum(comb(n, k) for k in range(pos, n + 1)) / 2 ** n
    p_lo = sum(comb(n, k) for k in range(0, pos + 1)) / 2 ** n
    return min(2 * min(p_hi, p_lo), 1.0)


def main() -> int:
    files = sorted(glob.glob(os.path.join(ROOT, "results", "logs", "coh_*.jsonl")))
    datasets = sorted({os.path.basename(f)[4:-6] for f in files})
    # 同密度随机补充实验（rsp43_ETTm1 / rsp15_Weather）一并并入
    for extra in glob.glob(os.path.join(ROOT, "results", "logs", "rsp*_*.jsonl")):
        base = os.path.basename(extra)[:-6]
        if base.startswith(("rsp43_", "rsp15_")):
            ds = base.split("_", 1)[1]
            if ds not in datasets:
                datasets.append(ds)
    datasets = sorted(datasets)
    lines = ["# 相干性掩码对照（coh / plv / 同密度随机 vs duet）", ""]
    lines += [
        "配对量：`(臂 − duet)/duet×100`，正 = duet 更好（臂更差）。",
        "coh = 跨谱相干 γ²；plv = 相位锁定值；后缀 d = 密度对齐到 duet 的 p̄。",
        "",
        "| 数据集 | 臂 | 密度 p̄ | mse | 配对差 % | sd | 正号 | 符号 p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in datasets:
        rows = _load(f"coh_{ds}") + _load(f"rsp43_{ds}") + _load(f"rsp15_{ds}")
        duet = _seed_map(_load(DUET_FILES.get(ds, "")), "duet")
        if not duet:
            lines.append(f"| {ds} | — | | | | | | （缺 duet 基线）|")
            continue
        agg = collections.defaultdict(list)
        for r in rows:
            agg[r["mode"]].append(r)
        dmean = float(np.mean(list(duet.values())))
        for mode in sorted(agg):
            rs = [r for r in agg[mode] if r["seed"] in duet]
            if not rs:
                continue
            diffs = [(r["test_mse"] - duet[r["seed"]]) / duet[r["seed"]] * 100 for r in rs]
            dens = float(np.mean([r.get("mask_density", np.nan) for r in rs]))
            lines.append(
                f"| {ds} | `{mode}` | {dens:.3f} | "
                f"{np.mean([r['test_mse'] for r in rs]):.4f} | "
                f"**{np.mean(diffs):+.2f}** | {np.std(diffs, ddof=1):.2f} | "
                f"{sum(d > 0 for d in diffs)}/{len(diffs)} | {_sign_p(diffs):.3f} |")
        lines.append(
            f"| {ds} | `duet`（基线） | — | {dmean:.4f} | — | — | — | — |")

    out = os.path.join(ROOT, "results", "tables", "coh_mask.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n落盘 -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
