"""探针：duet 的 `p̄` 与"实际采样到的边数"是不是一回事。

为什么必须查
------------
第 10 轮要把 `cohd`（同密度、相干度排序）和 `rspd`（同密度、随机换边）当作
"只差边怎么选"的对照。这个读法成立的前提是**两臂与 duet 的密度相同**。
但两份记录打架：

  - `_target_edges(win) = round(½·Σ_{i≠j} p̄)`，ETTh1 得 8（p̄≈0.398）；
  - 训练时累计的 `mask_edges = ½·Σ_{i≠j} M̄` 却只有 6.42。

差 23%。三种可能，后果完全不同：
  (a) 采样器不保持均值  ⟹ "同密度"从未成立，§3 整段失效；
  (b) `p̄` 估计偏大      ⟹ 所有密度对齐靶都建错了，`cohd`/`rspd` 都偏密；
  (c) `mask_edges` 记账错 ⟹ 数字只是记录 bug，对照本身是好的。

本探针不训练，只把 `Mahalanobis_mask` 接在真实窗口上跑前向与采样，
所以能把 (a)(b)(c) 分开。

用法：python -m experiments.probe_mask_density
"""
from __future__ import annotations

import os

import numpy as np
import torch

from data.tfb_loader import LoadSpec, load
from experiments.probe_graph_vs_spectrum import p_matrix
from coblock.vendor.masked_attention import Mahalanobis_mask

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "results", "tables")
N_WIN = 300
N_DRAW = 60


def edges_from(mean_mat: np.ndarray) -> float:
    off = ~np.eye(mean_mat.shape[0], dtype=bool)
    return float(0.5 * mean_mat[off].sum())


def one(ds: str, seq_len: int, a_mode: str) -> dict:
    win = load(LoadSpec(ds, seq_len=seq_len, pred_len=96,
                        max_train=N_WIN, max_eval=8))
    C = win["meta"]["channels"]
    x = np.asarray(win["train"]["x"][:N_WIN], dtype=np.float64)   # (n, L, C)
    X = torch.from_numpy(x).permute(0, 2, 1).float()              # (n, C, L)

    mh = Mahalanobis_mask(seq_len)
    with torch.no_grad():
        if a_mode == "identity":
            mh.A.copy_(torch.eye(seq_len // 2 + 1))
        else:
            torch.manual_seed(0)
            mh.A.copy_(torch.randn_like(mh.A))

    with torch.no_grad():
        p = mh.calculate_prob_distance(X).double()                # (n, C, C)
        pm = p.mean(0).numpy()
        draw = torch.zeros(C, C, dtype=torch.float64)
        for _ in range(N_DRAW):
            draw += mh.bernoulli_gumbel_rsample(p.float()).double().mean(0)
        draw /= N_DRAW
        md = draw.numpy()

    # 我们的 numpy 复现（A=I）。注意它是 Gram 形式 `n_i+n_j-2g_ij`，在近邻处
    # 有消去误差，`p̄` 会略高于模型的 `diff` 形式——这正是要并排列出来的原因。
    pn = np.mean([p_matrix(x[i].T) for i in range(min(N_WIN, 120))], axis=0)

    off = ~np.eye(C, dtype=bool)
    # 采样器的有效概率 q(p) = p²/(p²+(1−p)²)，见标量验证。必须**逐窗**算再平均：
    # q 是非线性的，先平均 p 再变换会低估约 5%，那样就没法和采样均值对上了。
    arr = p.numpy()
    q = np.where(off, arr * arr / (arr * arr + (1 - arr) ** 2), 0.0)   # (n,C,C)
    row = q.sum(2)                                                     # (n,C)
    top1_share = float((q.max(2) / np.maximum(row, 1e-12)).mean())
    return dict(dataset=ds, a_mode=a_mode, C=C,
                p_model=float(pm[off].mean()),
                p_numpy=float(pn[off].mean()),
                p_max_abs_diff=float(np.abs(pm - pn)[off].max()),
                mask_mean=float(md[off].mean()),
                q_mean=float(q[:, off].mean()),
                out_deg=float(row.mean()),
                top1_share=top1_share,
                edges_target=edges_from(pm),
                edges_sampled=edges_from(md))


def main() -> int:
    rows = []
    plan = [("ETTh1", 96, "identity"), ("ETTh1", 96, "randn"),
            ("ETTh2", 96, "identity"),
            ("Weather", 96, "identity"), ("ETTm1", 96, "identity")]
    for ds, L, am in plan:
        r = one(ds, L, am)
        rows.append(r)
        print(f"{ds:8s} A={am:8s} C={r['C']:3d} "
              f"p̄={r['p_model']:.4f} q̄={r['q_mean']:.4f} "
              f"(numpy p̄={r['p_numpy']:.4f}, max|Δp|={r['p_max_abs_diff']:.3f}) "
              f"采样={r['mask_mean']:.4f} 出度={r['out_deg']:.2f} "
              f"top1占比={r['top1_share']:.3f} "
              f"边数 名义={r['edges_target']:.2f} 实际={r['edges_sampled']:.2f}",
              flush=True)

    L = ["# 探针：`p̄` 不是实际采样概率\n",
         f"实时窗口 {N_WIN} 个、采样 {N_DRAW} 次的均值；`q(p)=p²/(p²+(1−p)²)`。\n",
         "| 数据集 | A | C | p̄(模型) | p̄(numpy) | max\\|Δp\\| | q̄ | 采样均值 | 期望出度 | top1 占比 | 边数 ½Σp̄ | 边数 采样 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['dataset']} | {r['a_mode']} | {r['C']} | {r['p_model']:.4f} | "
                 f"{r['p_numpy']:.4f} | {r['p_max_abs_diff']:.3f} | {r['q_mean']:.4f} | "
                 f"{r['mask_mean']:.4f} | {r['out_deg']:.2f} | {r['top1_share']:.3f} | "
                 f"{r['edges_target']:.2f} | {r['edges_sampled']:.2f} |")
    L += ["",
          "读法：",
          "",
          "- **`q̄ ≈ 采样均值 < p̄`**：`bernoulli_gumbel_rsample` 把 `p` 送进 "
          "`gumbel_softmax([logit p, −logit p])`，等价于把 logit **翻倍**，"
          "所以真实连边概率是 `q(p)=sigmoid(2·logit p)=p²/(p²+(1−p)²)`，不是 `p`。"
          "标量网格上逐点吻合到 ±0.004，逐数据集 `q̄` 与采样均值差 ≤0.0003。",
          "- **后果一**：`½Σp̄` 不是实际边数，高估 8–17%。按名义边数构造的确定性图"
          "（`rspd`）不经过这一步变换，因此比 duet 的实际图密；"
          "而走同一采样器的臂（`cohd`）在训练后也会失配（训练改变了 `A`）。"
          "**「同密度对照」在严格意义上不存在，只有「同名义密度」。**",
          "- **后果二（top1 占比 0.59–0.66）**：每个通道的出边概率质量有六成以上压在"
          "**最近的那一个**通道上，期望出度只有 1.9–2.8。也就是说采样后的图近乎是"
          "\"每通道一个最近邻\"，`p` 的连续结构只决定剩下的零头——"
          "这才是 `A` 换掉也不影响结果的直接原因。", ""]
    os.makedirs(TAB, exist_ok=True)
    out = os.path.join(TAB, "mask_density_check.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"\n落盘：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
