"""探针：训练出来的静态配对倾斜 Δ 到底和什么结构相关？

背景（N1–N3 已排除的解释）
--------------------------
`plr8`/`plrd8` 比 DUET 好 4~5 个点，但这个增益
  - 不是稀疏度（N2：同密度随机先验只有 −0.4%）
  - 不是采样噪声（N1a：去掉采样反而更好）
  - 不是共同适应（N1b：Δ 冻结进新模型仍 −4.3%）
  - 不随耦合强度变化（N3：β=0/0.5/1 三个点几乎重合）

于是只剩下一个问题：**一个 C×C 的自由配对表，在没有 W 耦合时学到了什么？**

三个候选结构，都能在数据里直接量出来：

  1. `W`        真值耦合矩阵（生成器的 β·W·s(·)）
  2. `C_regime` 机制共现：P(r_i(t) = r_j(t))，即两通道有多少时间处在同一机制
  3. `S_spec`   频谱相似：两通道平均 |FFT| 的余弦相似度（DUET 距离的原料）

判读：
  Δ ~ C_regime 显著、Δ ~ W 不显著 ⟹ 自由配对表**自己找回了机制共现结构**，
      即原假设的直觉是对的，只是 2K+1 个标签参数表达不了它；
  Δ ~ 三者都不显著           ⟹ 它只是架构层的静态先验（与数据无关的形状偏好），
      那么"双聚类增强"这条线在本文的意义上确实是关闭的。

用法
----
python probe_delta_structure.py --beta 1 --seeds 1 2 3
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from synth.generator import MechDataConfig, generate  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
CKPT = os.path.join(ROOT, "results", "ckpt")
OUT = os.path.join(ROOT, "results", "tables")


def load_delta(path: str, C: int) -> np.ndarray:
    sd = torch.load(path, map_location="cpu")
    U, V, g = sd["U"].double(), sd["V"].double(), sd["gate"].double()
    D = (g * (U @ V.t())).numpy()
    D = 0.5 * (D + D.T)
    assert D.shape == (C, C), D.shape
    return D


def _rank(x: np.ndarray) -> np.ndarray:
    """带并列取平均的秩（scipy 在本环境里没有，自己实现，避免并列把 ρ 抬高）。"""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(len(x), dtype=float)
    xs = x[order]
    i = 0
    n = len(xs)
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i : j + 1]] = 0.5 * (i + j)
        i = j + 1
    return r


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = _rank(a), _rank(b)
    ra -= ra.mean(); rb -= rb.mean()
    den = np.linalg.norm(ra) * np.linalg.norm(rb)
    return float(ra @ rb / den) if den > 0 else float("nan")


def offdiag(M: np.ndarray) -> np.ndarray:
    return M[~np.eye(len(M), dtype=bool)]


def structures(d: dict, L: int, K: int) -> dict:
    """从同一份生成数据里量出三种通道对结构。"""
    W = d["W"].astype(float)
    reg = d["regime"]                       # [T, C]
    C = reg.shape[1]
    # 机制共现：两通道处于同一机制的时间比例
    onehot = np.stack([(reg == k) for k in range(K)], axis=-1)  # T C K
    co = np.einsum("tik,tjk->ij", onehot.astype(float), onehot.astype(float))
    co /= reg.shape[0]
    # 频谱相似：逐通道平均 |FFT| 的余弦相似度
    x = d["x"]
    n = (len(x) // L) * L
    seg = x[:n].reshape(-1, L, C)
    amp = np.abs(np.fft.rfft(seg, axis=1)).mean(axis=0)      # [F, C]
    amp = amp / (np.linalg.norm(amp, axis=0, keepdims=True) + 1e-12)
    S = amp.T @ amp
    # DUET 的代理距离：**逐窗**频谱余弦相似度，再对窗取平均。
    # 这是"频域距离排序"在通道对层面上的等价物（A 只是一个全局线性变换，
    # 不改变"两通道频谱形状是否接近"这件事的次序），用来检验一个关键问题：
    # DUET 的距离排序，与机制共现矩阵到底有没有关系？
    a_seg = np.abs(np.fft.rfft(seg, axis=1))                 # [S, F, C]
    a_seg = a_seg / (np.linalg.norm(a_seg, axis=1, keepdims=True) + 1e-12)
    S_win = np.einsum("sfc,sfd->scd", a_seg, a_seg).mean(axis=0)
    return {"W": W, "C_regime": co, "S_spec": S, "S_win": S_win}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, nargs="+", default=[1.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--C", type=int, default=24)
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--L", type=int, default=96)
    ap.add_argument("--H", type=int, default=12)
    a = ap.parse_args()

    lines = ["# 探针：Δ 与四种通道对结构的相关", "",
             "Spearman 相关，只取非对角元素。`C_regime` = P(两通道同机制)；"
             "`S_spec` = **边际**频谱（整段平均 |FFT|）的余弦相似度；"
             "`S_win` = **逐窗**频谱余弦相似度再对窗平均（DUET 距离在配对层面的等价物）；"
             "`W` = 生成器真值耦合。", ""]
    rows = []
    for beta in a.beta:
        for seed in a.seeds:
            p = os.path.join(CKPT, f"plr8_s{seed}_a{a.alpha}_b{beta}.pt")
            if not os.path.exists(p):
                print(f"[skip] 缺 {p}")
                continue
            d = generate(MechDataConfig(T=30000, C=a.C, K=a.K, L=a.L, H=a.H,
                                        alpha=a.alpha, beta=beta, dwell=192, seed=seed))
            st = structures(d, a.L, a.K)
            D = load_delta(p, a.C)
            r = {"beta": beta, "seed": seed,
                 "dens": float((D > 0).mean()),
                 "absmean": float(np.abs(offdiag(D)).mean())}
            for k, M in st.items():
                r[f"rho_{k}"] = spearman(offdiag(D), offdiag(M.astype(float)))
            # 基准：三种结构彼此的相关（说明它们本来就可分）
            if seed == a.seeds[0]:
                r_ws = spearman(offdiag(st["W"]), offdiag(st["C_regime"]))
                r_ss = spearman(offdiag(st["S_spec"]), offdiag(st["C_regime"]))
                r_sw = spearman(offdiag(st["S_win"]), offdiag(st["C_regime"]))
                lines += [f"基准（β={beta}，seed={seed}）：ρ(W, C_regime)={r_ws:+.3f}，"
                          f"ρ(S_spec, C_regime)={r_ss:+.3f}，"
                          f"ρ(S_win, C_regime)={r_sw:+.3f}", ""]
            rows.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)

    if rows:
        lines += ["| β | seed | 密度($\\Delta>0$) | 平均 $|\\Delta|$ | ρ(Δ,W) | ρ(Δ,$C_{regime}$) "
                  "| ρ(Δ,$S_{spec}$) | ρ(Δ,$S_{win}$) |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['beta']:g} | {r['seed']} | {r['dens']:.2f} | {r['absmean']:.3f} | "
                         f"{r['rho_W']:+.3f} | {r['rho_C_regime']:+.3f} | {r['rho_S_spec']:+.3f} | "
                         f"{r['rho_S_win']:+.3f} |")
        lines.append("")
        # 汇总：按 β 求均值
        for beta in sorted({r["beta"] for r in rows}):
            sub = [r for r in rows if r["beta"] == beta]
            lines.append(f"β={beta:g} 均值：ρ(Δ,W)={np.mean([x['rho_W'] for x in sub]):+.3f}，"
                         f"ρ(Δ,C_regime)={np.mean([x['rho_C_regime'] for x in sub]):+.3f}，"
                         f"ρ(Δ,S_spec)={np.mean([x['rho_S_spec'] for x in sub]):+.3f}，"
                         f"ρ(Δ,S_win)={np.mean([x['rho_S_win'] for x in sub]):+.3f}")
        os.makedirs(OUT, exist_ok=True)
        p = os.path.join(OUT, "delta_structure_probe.md")
        open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print("\n".join(lines))
        print(f"\n-> {p}")


if __name__ == "__main__":
    main()
