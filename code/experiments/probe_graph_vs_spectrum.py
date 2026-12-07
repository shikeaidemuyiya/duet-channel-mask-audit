"""图 vs 谱：DUET 的 CCM 掩码到底对齐的是"通道依赖"还是"边际幅度谱"

第 4 轮评审 §4.1 要求"用真值通道图检验通道聚类"。R4 指出原问法是稻草人
（DUET 从未声称恢复物理邻接），并给了三条修正。本脚本执行的是它的**内部参照系版**：

  - 参照系不是路网，是**同数据上最强的依赖图**（|Pearson| 与 |偏相关|）；
  - 对照不是 0，是**通道标签置换零分布**（保留 D 的全部边权分布，只打乱它与掩码的对齐）；
  - 再加一步**残差化**：把 D 与 p 都对"边际谱距离"回归后，再看剩下的相关——
    这才是"掩码是否携带超出谱之外的依赖信息"。

四个量
------
p̄        : 训练窗上 CCM 采样前概率的平均（A=I，即"边际幅度谱之间的欧氏距离"的单调变换）
D_corr   : |Pearson| 相关图（训练段整段）
D_pcorr  : |偏相关| 图（协方差加岭后求逆）
D_spec   : 窗内 ‖XF_i − XF_j‖ 的平均（p 的字面定义量）

判据
----
1. ρ(p̄, D_spec) 应 ≈ −1（自洽性检查：p 就是谱距离的单调函数）；
2. ρ(p̄, D_corr) 与 ρ(p̄, D_pcorr) 相对标签置换零分布是否显著；
3. **残差化后**（去掉谱距离能解释的部分）是否还剩相关——这一步回答
   "掩码有没有携带超出边际谱的依赖信息"。

    python probe_graph_vs_spectrum.py --datasets ETTh1 ETTm1 Weather Electricity
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from data.tfb_loader import LoadSpec, load          # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(HERE))
TAB = os.path.join(PROJECT, "results", "tables")


def p_matrix(x: np.ndarray, clip: float = 0.99) -> np.ndarray:
    """DUET `calculate_prob_distance` 的 numpy 版（A=I）。

    x: (C, L) 单窗。返回 (C, C)，p_ij = d_min,i / d_ij * 0.99，对角 0.99。
    """
    XF = np.abs(np.fft.rfft(x, axis=-1)).astype(np.float64)      # (C, F)
    g = XF @ XF.T
    n = np.diag(g).copy()
    d2 = n[:, None] + n[None, :] - 2.0 * g
    np.fill_diagonal(d2, np.inf)
    dmin = d2.min(axis=1, keepdims=True)
    p = dmin / np.maximum(d2, 1e-12)
    np.fill_diagonal(p, 1.0)
    return p * clip


def rank(a: np.ndarray) -> np.ndarray:
    """平均秩（处理并列），输入二维。"""
    flat = a.ravel()
    order = flat.argsort(kind="mergesort")
    r = np.empty(len(flat), float)
    r[order] = np.arange(1, len(flat) + 1, dtype=float)
    # 并列取平均秩
    s = flat[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[order[i : j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return r.reshape(a.shape)


def offdiag(a: np.ndarray) -> np.ndarray:
    return a[~np.eye(a.shape[0], dtype=bool)]


def spearman_from_ranks(rp: np.ndarray, rd: np.ndarray) -> float:
    """两个已排序秩矩阵在非对角元上的 Pearson 相关。"""
    a, b = offdiag(rp), offdiag(rd)
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def perm_null(rp: np.ndarray, rd: np.ndarray, n: int, rng) -> dict:
    """通道标签置换零分布：rd[π][:,π]，统计量不变、对齐被破坏。"""
    obs = spearman_from_ranks(rp, rd)
    C = rd.shape[0]
    vals = np.empty(n)
    for k in range(n):
        pi = rng.permutation(C)
        vals[k] = spearman_from_ranks(rp, rd[np.ix_(pi, pi)])
    sd = float(vals.std(ddof=1))
    p_two = float((np.abs(vals - vals.mean()) >= abs(obs - vals.mean())).mean())
    return dict(obs=obs, null_mean=float(vals.mean()), null_sd=sd,
                z=float((obs - vals.mean()) / sd) if sd > 1e-12 else float("nan"),
                p_two=p_two)


def _sp(a: np.ndarray, b: np.ndarray) -> float:
    """一维 Spearman（平均秩 + Pearson）。"""
    ra = rank(a.reshape(-1, 1)).ravel()
    rb = rank(b.reshape(-1, 1)).ravel()
    ra -= ra.mean()
    rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def binned_partial(p: np.ndarray, y: np.ndarray, z: np.ndarray,
                   nbin: int = 10, min_per: int = 8) -> dict:
    """非参偏相关：按控制变量 z（谱距离）分箱，箱内算 Spearman(p, y)，按箱样本量加权平均。

    比"秩上线性残差化"稳，因为它不假设 p 与 z 的关系是线性的——p 是 1/d 型，
    秩关系明显非线性，线性残差会过度校正。
    """
    pi, yi, zi = offdiag(p), offdiag(y), offdiag(z)
    if len(pi) < nbin * min_per:
        return dict(value=float("nan"), bins=[])
    qs = np.quantile(zi, np.linspace(0.0, 1.0, nbin + 1))
    qs[0] -= 1e-9
    qs[-1] += 1e-9
    b = np.clip(np.searchsorted(qs, zi) - 1, 0, nbin - 1)
    tot = w = 0.0
    per = []
    for k in range(nbin):
        m = b == k
        if m.sum() < min_per:
            continue
        r = _sp(pi[m], yi[m])
        per.append((k, int(m.sum()), round(float(r), 3)))
        tot += r * m.sum()
        w += m.sum()
    return dict(value=float(tot / w) if w else float("nan"), bins=per)


def residualise(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """在非对角元上把 y 对 x 做线性回归，返回残差矩阵（对角置 0）。"""
    m = ~np.eye(y.shape[0], dtype=bool)
    a, b = x[m], y[m]
    A = np.c_[np.ones_like(a), a]
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    r = np.zeros_like(y)
    r[m] = b - A @ coef
    return r


def topk_overlap(p: np.ndarray, d: np.ndarray, k: int, rng, n_null: int = 200) -> dict:
    C = p.shape[0]
    iu = np.triu_indices(C, 1)
    pv, dv = p[iu], d[iu]
    k = int(min(k, len(pv)))
    sp = set(np.argsort(-pv, kind="mergesort")[:k].tolist())
    sd = set(np.argsort(-dv, kind="mergesort")[:k].tolist())
    obs = len(sp & sd) / k
    vals = np.empty(n_null)
    for t in range(n_null):
        pi = rng.permutation(C)
        dp = d[np.ix_(pi, pi)][iu]
        s2 = set(np.argsort(-dp, kind="mergesort")[:k].tolist())
        vals[t] = len(sp & s2) / k
    return dict(k=k, obs=float(obs), null_mean=float(vals.mean()),
                null_sd=float(vals.std(ddof=1)))


def run(dataset: str, n_win: int, n_perm: int, seed: int = 0) -> dict:
    win = load(LoadSpec(dataset, seq_len=512, pred_len=96))
    meta = win["meta"]
    C = meta["channels"]
    n_tr = meta["n_train_rows"]
    arr = win["train"]["x"].arr[:n_tr]                 # (n_tr, C) 标准化后整段
    rng = np.random.default_rng(seed)

    # ---- 依赖图 ----
    Z = (arr - arr.mean(0)) / np.maximum(arr.std(0), 1e-8)
    D = np.abs(np.corrcoef(Z, rowvar=False))
    np.fill_diagonal(D, 0.0)
    cov = np.cov(Z, rowvar=False) + 1e-3 * np.eye(C)
    P = np.linalg.inv(cov)
    dg = np.sqrt(np.maximum(np.diag(P), 1e-12))
    Dp = np.abs(-P / np.outer(dg, dg))
    np.fill_diagonal(Dp, 0.0)

    # ---- 掩码概率与谱距离 ----
    idx = np.linspace(0, len(win["train"]["idx"]) - 1, min(n_win, len(win["train"]["idx"])))
    idx = np.unique(idx.astype(int))
    X = win["train"]["x"][idx]                          # (n, L, C)
    p_sum = np.zeros((C, C))
    d_sum = np.zeros((C, C))
    for b in range(len(idx)):
        xw = X[b].T.astype(np.float64)                  # (C, L)
        XF = np.abs(np.fft.rfft(xw, axis=-1))
        g = XF @ XF.T
        n = np.diag(g).copy()
        d2 = n[:, None] + n[None, :] - 2.0 * g
        np.fill_diagonal(d2, 0.0)
        d_sum += np.sqrt(np.maximum(d2, 0.0))
        p_sum += p_matrix(xw)
    p_bar = p_sum / len(idx)
    d_spec = d_sum / len(idx)
    np.fill_diagonal(p_bar, 0.0)
    np.fill_diagonal(d_spec, 0.0)

    density = float(offdiag(p_bar).mean())
    k = int(round(density * C * (C - 1) / 2))

    rp = rank(p_bar)
    res = dict(dataset=dataset, channels=C, n_windows=int(len(idx)),
               density=density, k_topk=k)

    # 1) 自洽性：p 是否就是谱距离的单调函数
    rs = rank(d_spec)
    res["rho_p_spec"] = spearman_from_ranks(rp, rs)

    # 2) 依赖图：观测 vs 标签置换零分布
    for name, M in (("corr", D), ("pcorr", Dp)):
        rM = rank(M)
        res[f"rho_{name}"] = perm_null(rp, rM, n_perm, rng)
        res[f"topk_{name}"] = topk_overlap(p_bar, M, k, rng, 100)

    # 3) 残差化：去掉谱距离能解释的部分后再看
    p_res = residualise(p_bar, d_spec)
    for name, M in (("corr", D), ("pcorr", Dp)):
        d_res = residualise(M, d_spec)
        res[f"rho_{name}_resid"] = perm_null(rank(p_res), rank(d_res), n_perm, rng)
        # 非参版：按谱距离分箱后再算（只在大 C 上可靠）
        res[f"rho_{name}_binned"] = binned_partial(p_bar, M, d_spec)

    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity"])
    ap.add_argument("--windows", type=int, default=300)
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(TAB, "graph_vs_spectrum.json"))
    a = ap.parse_args()

    rows = []
    for ds in a.datasets:
        r = run(ds, a.windows, a.perm)
        rows.append(r)
        print(f"{ds:12} C={r['channels']:3d} dens={r['density']:.3f} "
              f"ρ(p,spec)={r['rho_p_spec']:+.3f} | "
              f"ρ(p,corr)={r['rho_corr']['obs']:+.3f} (z={r['rho_corr']['z']:+.1f}) "
              f"ρ(p,pcorr)={r['rho_pcorr']['obs']:+.3f} (z={r['rho_pcorr']['z']:+.1f}) | "
              f"resid corr {r['rho_corr_resid']['obs']:+.3f} (z={r['rho_corr_resid']['z']:+.1f}) "
              f"binned {r['rho_corr_binned']['value']:+.3f}",
              flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
