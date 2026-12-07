"""2×2 的设计强度：谱二值图与度保持随机图到底差多少。

为什么必须先报这个
------------------
评审 §2.1 要 `duet-hf − rspd` 来隔离"边身份"。但如果两张图在**边层面**本来
就有三到五成重叠，那么"边身份"这个变量的操纵强度本身很弱——负结果可能只是
"没操纵动"，不是"边身份不值钱"。这跟"合成 benchmark 无裁决力"是同一类问题，
只不过发生在真实数据这一侧。

两把尺子
--------
1. **边重叠率**：谱图与每张随机图的公共边 / 谱图边数；零假设是纯随机的
   `k / C(C−1)·2`（期望重叠）。重叠远高于期望 ⟹ 两张图几乎一样，对比无意义。
2. **度序列差异**：度保持对照把度钉死了，所以度分布差应为 0；这一列是自检。

用法
----
    python -m experiments.probe_design_power
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
PROJECT = os.path.dirname(os.path.dirname(HERE))
TAB = os.path.join(PROJECT, "results", "tables")

from data.tfb_loader import LoadSpec, load                             # noqa: E402
import experiments.run_real as R                                       # noqa: E402
from coblock.deg_null import (degree_preserving_pattern,               # noqa: E402
                              degrees_from_p, spectral_binary_pattern)

SETS = [("ETTh1", 0), ("ETTm1", 0), ("Weather", 0), ("Electricity", 64)]


def main() -> int:
    L = ["# 2×2 的设计强度：谱图 vs 度保持随机图（自动生成）\n",
         "`重叠` = 谱二值图与随机图的公共边 / 谱图边数；`随机期望` = 纯随机图的期望重叠。",
         "**两者越接近，`duet-hf − rspd` 这个对照越没有裁决力。**\n",
         "| 数据集 | C | 边数 | 密度 | 谱图度 sd | 随机图度 sd | 重叠（6 张） | 随机期望 | 裁决力 |",
         "|---|---:|---:|---:|---:|---:|---|---:|---|"]
    for ds, fc in SETS:
        win = load(LoadSpec(ds, seq_len=512, pred_len=96, max_train=None,
                            max_eval=3000, first_channels=(fc or None)))
        pb = R._duet_pbar_matrix(win)
        C = pb.shape[0]
        ne = int(round(0.5 * pb.sum()))
        hf_pat = spectral_binary_pattern(pb, ne)
        hf = hf_pat["pattern"] > 0.5
        # 靶子是**谱二值图的实际度**，不是 p̄ 的期望度（见 run_real._deg_pattern）
        d = hf_pat["degrees"].astype(int)
        hfe = set(map(tuple, np.argwhere(np.triu(hf, 1))))
        ov = []
        for s in range(1, 7):
            r = degree_preserving_pattern(d, seed=s)["pattern"] > 0.5
            re_ = set(map(tuple, np.argwhere(np.triu(r, 1))))
            ov.append(len(hfe & re_) / max(len(hfe), 1))
            ds_ = r.sum(1) - 1
        exp = ne / (C * (C - 1) / 2)
        margin = float(np.mean(ov)) - exp
        # 重叠越接近随机期望，两张图越分不开，这个对照越没有裁决力
        power = "弱" if margin < 0.10 else ("中" if margin < 0.25 else "强")
        L.append(f"| {ds}{'(前 64 通道)' if fc else ''} | {C} | {ne} | "
                 f"{ne / (C * (C - 1) / 2):.2f} | {np.std(hf.sum(1) - 1):.1f} | "
                 f"{ds_.std():.1f} | {min(ov):.2f}–{max(ov):.2f}（{np.mean(ov):.2f}） | "
                 f"{exp:.2f} | {power} |")
    L.append("\n判读：`弱` 的数据集上，`duet-hf ≈ rspd` 不能读成「边身份不值钱」，"
             "只能读成「在这个密度下两种边本来就分不开」。")
    txt = "\n".join(L) + "\n"
    with open(os.path.join(TAB, "design_power.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
