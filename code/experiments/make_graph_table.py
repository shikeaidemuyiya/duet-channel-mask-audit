"""把 probe_graph_vs_spectrum.py 的 JSON 排成论文用的表。"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
TAB = os.path.join(PROJECT, "results", "tables")


def main() -> int:
    rows = json.load(open(os.path.join(TAB, "graph_vs_spectrum.json"), encoding="utf-8"))
    out = ["# CCM 掩码对齐的是依赖图还是边际谱？", "",
           "不训练、纯前向。`p̄` = 300 个训练窗上采样前概率的平均（A=I）。",
           "零分布 = 通道标签置换 1000 次（保留依赖图的全部边权分布，只打乱它与掩码的对齐）。", "",
           "| 数据集 | C | 掩码密度 | ρ(p̄, 谱距离) | ρ(p̄, \\|corr\\|) | z | ρ(p̄, \\|偏相关\\|) | z | "
           "残差 ρ(p̄, \\|corr\\|) | z | 分层偏 ρ | top-k 重合 (corr) | 零分布 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        b = r.get("rho_corr_binned", {}).get("value", float("nan"))
        bs = "—" if not (b == b) else f"{b:+.3f}"
        out.append(
            f"| {r['dataset']} | {r['channels']} | {r['density']:.3f} | {r['rho_p_spec']:+.3f} | "
            f"{r['rho_corr']['obs']:+.3f} | {r['rho_corr']['z']:+.1f} | "
            f"{r['rho_pcorr']['obs']:+.3f} | {r['rho_pcorr']['z']:+.1f} | "
            f"{r['rho_corr_resid']['obs']:+.3f} | {r['rho_corr_resid']['z']:+.1f} | {bs} | "
            f"{r['topk_corr']['obs']:.2f} | {r['topk_corr']['null_mean']:.2f}±{r['topk_corr']['null_sd']:.2f} |"
        )
    out += ["", "读法见 `paper/N4e_图与谱与321通道_20261203.md`。"]
    p = os.path.join(TAB, "graph_vs_spectrum.md")
    open(p, "w", encoding="utf-8", newline="").write("\n".join(out) + "\n")
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
