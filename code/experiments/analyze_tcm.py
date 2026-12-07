"""把 TCM 竞争回归 / 等效滤波器的结果写成表（评审第 6 轮 §4.3 + §4.2）。

用法
----
    python -m experiments.analyze_tcm
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
PROJECT = os.path.dirname(os.path.dirname(HERE))
TAB = os.path.join(PROJECT, "results", "tables")


def main() -> int:
    p = os.path.join(TAB, "tcm_compete.json")
    rows = json.load(open(p, encoding="utf-8"))
    L = ["# TCM 在读什么：竞争回归 + 门控等效滤波器（自动生成）\n",
         "两种问法并列，因为它们的**失效方式不同**：",
         "- 回归问「我准备的特征字典解释了多少」，留出 R²（前 70% 窗拟合、后 30% 评估）。",
         "  门控是 `W₂·ReLU(W₁x)`，分段线性且非全局线性，所以全局线性拟合天然偏低——",
         "  `raw512(参照)` 一列就是这个偏低的量级，它不高时 R² 不能当「无关」的证据。",
         "- 等效滤波器 `v_k = W₂[k]·W₁` 直接读权重，无拟合、无自由度，是**主证据**。\n",
         "## 一、留出 R²（各特征组分别回归同一个门控 logit）\n",
         "| 数据集 | spec(9) | level(6) | cal(31) | spec+level | rand(spec维) | rand(cal维) | raw512(参照) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        z = r["r2_holdout"]
        L.append(f"| {r['dataset']} | {z['spec']:+.3f} | {z['level']:+.3f} | {z['cal']:+.3f} | "
                 f"{z['spec+level']:+.3f} | {z['rand(spec维)']:+.3f} | "
                 f"{z['rand(cal维)']:+.3f} | {z['raw512(参照)']:+.3f} |")

    L += ["\n## 二、单特征秩相关（不依赖拟合）\n",
          "| 数据集 | 最强特征 | ρ | 窗均值 | 窗标准差 | 斜率 | 谱质心 | 主频位置 | 谱熵 | 高频占比 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        s = r["spearman"]
        k = max(s, key=lambda q: abs(s[q]))
        L.append(f"| {r['dataset']} | {k} | {s[k]:+.3f} | {s['窗均值']:+.3f} | "
                 f"{s['窗标准差']:+.3f} | {s['斜率']:+.3f} | {s['谱质心']:+.3f} | "
                 f"{s['主频位置']:+.3f} | {s['谱熵']:+.3f} | {s['高频占比']:+.3f} |")

    L += ["\n## 三、门控等效滤波器的频率响应（主证据）\n",
          "`v_k = W₂[k]·W₁`：门控 logit 在激活区域内的等效线性滤波器。",
          "随机高斯权重的质心零分布为 ~0.5（平坦）。\n",
          "| 数据集 | 专家 | 谱质心 | 零分布 | 峰值频点(占比) | DC | 极低 | 低 | 中 | 高(≥1/4) |",
          "|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        gf = r.get("gate_filter") or {}
        if not gf:
            continue
        for k, v in gf["expert_filter"].items():
            b = v["bands"]
            L.append(f"| {r['dataset']} | e{k} | {v['centroid']:.3f} | "
                     f"{gf['null_centroid_mean']:.3f}±{gf['null_centroid_sd']:.3f} | "
                     f"{v['peak_freq']:.3f}（{v['peak_share']:.2f}） | {b['dc']:.2f} | "
                     f"{b['vlow']:.2f} | {b['low']:.2f} | {b['mid']:.2f} | {b['high']:.2f} |")

    L += ["\n## 四、门控随窗口变化的幅度（分母）\n",
          "| 数据集 | 专家数 | logit 差 sd | 通道内 sd | 逐窗翻转率 | 专家—主频 eta² |",
          "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['dataset']} | {r['experts']} | {r['logit_std']:.3f} | "
                 f"{r['logit_within_ch_std']:.3f} | {r['assign_flip']:.3f} | "
                 f"{r['expert_band_eta2']:.3f} |")
    txt = "\n".join(L) + "\n"
    out = os.path.join(TAB, "tcm_compete.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
