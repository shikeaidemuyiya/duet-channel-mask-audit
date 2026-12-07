"""相干掩码是否真的读到了 DUET 读不到的东西？——两个免训练探针。

训练对比只能回答"哪个更好"，回答不了"它读的是什么"。这里给两条直接证据：

**证据 A：相位反事实**
对真实数据做逐通道独立相位随机化（`|rfft|` 逐点不变、跨通道时序关系清零，
与 `probe_phase_counterfactual` 同一构造）：
  - DUET 的 `p` 应当**逐点不变**（相位盲的闭式结论）；
  - `coh`/`plv` 的 `p` 应当**大幅改变**（否则它们也是相位盲，实验白做）。
同一个干预，一个不动一个动，才说明"换了度量"这件事真的换掉了信息源。

**证据 B：与真依赖图的一致性**
用跨通道线性依赖（把其余通道做岭回归后取残差相关，`|ρ|` 的逐窗平均）作为
"真依赖"的代理，看哪种掩码与它更一致：
  ρ_spearman(p̄_ij, |partial corr_ij|)
DUET 的 `p` 只依赖边际幅度谱，若它与真依赖的相关明显低于 `coh`，则"相干性度量
更接近耦合估计器"这句话就有了逐对的定量支持（而不是只靠"ρ(mask,W)≈0"的历史
叙述——那条已被 N4e 判定为合成构造的产物）。

    python -m experiments.probe_coh_phase --datasets ETTh1 Weather ETTm1 Electricity
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.tfb_loader import LoadSpec, load  # noqa: E402
from coblock.coherence_mask import CoherenceMask  # noqa: E402
from coblock.vendor.masked_attention import Mahalanobis_mask  # noqa: E402


def phase_randomize(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """逐通道独立相位随机化；`|rfft|` 逐元素不变（与 probe_phase_counterfactual 同）。"""
    F = np.fft.rfft(x, axis=-1)
    ph = np.exp(2j * np.pi * rng.random(F.shape))
    ph[..., 0] = 1.0
    if x.shape[-1] % 2 == 0:
        ph[..., -1] = 1.0
    return np.fft.irfft(F * ph, n=x.shape[-1], axis=-1).astype(np.float32)


def partial_corr(X: np.ndarray) -> np.ndarray:
    """跨通道偏相关的绝对值（逐窗平均后返回 [C,C]）。

    X: [n, C, L]。对每个窗：先把每个通道用其余通道的同期值做岭回归，取残差
    相关——等价于偏相关，但对共线更稳（C=321 时闭式求逆会病态）。
    """
    n, C, L = X.shape
    if C < 3:
        return np.full((C, C), np.nan)
    acc = np.zeros((C, C))
    lam = 1e-3 * L
    for i in range(n):
        Z = X[i].T                                  # [L, C]
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
        G = Z.T @ Z + lam * np.eye(C)
        P = np.linalg.solve(G, Z.T).T               # [L, C] 投影系数应用后的拟合值
        R = Z - P
        sd = R.std(0) + 1e-8
        acc += np.abs(np.corrcoef((R / sd).T))
    m = acc / n
    np.fill_diagonal(m, 0.0)
    return m


def offdiag(a: np.ndarray) -> np.ndarray:
    """取最后两维的 off-diagonal（支持 [C,C] 与 [n,C,C]）。"""
    return a[..., ~np.eye(a.shape[-1], dtype=bool)]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """秩相关（避免 scipy 依赖）。"""
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def run_dataset(ds: str, n_win: int, L: int, seed: int = 0) -> dict:
    win = load(LoadSpec(ds, seq_len=L, pred_len=96))
    n_all = len(win["train"]["idx"])
    idx = np.unique(np.linspace(0, n_all - 1, min(n_win, n_all)).astype(int))
    X = win["train"]["x"][idx].transpose(0, 2, 1).astype(np.float32)   # [n,C,L]
    C = X.shape[1]
    rng = np.random.default_rng(seed)
    Xr = np.stack([phase_randomize(X[i], rng) for i in range(len(X))])

    duet = Mahalanobis_mask(L)
    coh = CoherenceMask(L, mode="coh")
    plv = CoherenceMask(L, mode="plv")

    out = dict(dataset=ds, channels=C, n_windows=len(X), L=L)

    def probs(mg, arr, bs: int | None = None):
        # C=321 时 B=40 的掩码中间态要 4 GB+，按 C² 自动分块
        bs = bs or max(1, int(2e8 / max(C * C * (L // 2 + 1), 1)))
        outs = []
        with torch.no_grad():
            for i in range(0, len(arr), bs):
                t = torch.from_numpy(np.ascontiguousarray(arr[i:i + bs])).float()
                outs.append(mg.calculate_prob_distance(t).numpy())
        return np.concatenate(outs, axis=0)

    res = {}
    for name, mg in (("duet", duet), ("coh", coh), ("plv", plv)):
        p0 = probs(mg, X)
        p1 = probs(mg, Xr)
        res[name] = dict(
            p_mean=float(offdiag(p0).mean()),
            # 相位随机化前后的逐点相关与最大差
            rho_after_phase=float(np.corrcoef(offdiag(p0).ravel(), offdiag(p1).ravel())[0, 1]),
            maxdp_after_phase=float(np.abs(p0 - p1).max()),
            madp_after_phase=float(np.abs(p0 - p1).mean()),
        )
        # 与真依赖（偏相关）的一致性：逐窗 p 平均后的跨对秩相关。
        # C>64 时两侧同时截到前 64 通道（否则形状不匹配，且 321 通道的偏相关
        # 闭式求逆病态）。
        keep = min(C, 64)
        pc = partial_corr(X[:, :keep])
        pbar = p0.mean(0)[:keep, :keep]
        res[name]["rho_vs_partialcorr"] = spearman(
            offdiag(pbar), offdiag(np.nan_to_num(pc, nan=0.0)))
        if name == "duet":
            out["partial_corr_mean"] = float(np.nanmean(offdiag(pc)))
    out["probes"] = res
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["ETTh1", "Weather", "ETTm1", "Electricity"])
    ap.add_argument("--windows", type=int, default=120)
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--out", default="../results/tables/coh_phase.json")
    a = ap.parse_args()

    rows = []
    for ds in a.datasets:
        r = run_dataset(ds, a.windows, a.L)
        rows.append(r)
        pr = r["probes"]
        print(f"{ds:12} C={r['channels']:3d} | "
              f"duet: ρ_相位前后={pr['duet']['rho_after_phase']:.6f} "
              f"maxΔp={pr['duet']['maxdp_after_phase']:.2e} "
              f"|coh: ρ={pr['coh']['rho_after_phase']:.3f} "
              f"maxΔp={pr['coh']['maxdp_after_phase']:.3f} "
              f"|plv: ρ={pr['plv']['rho_after_phase']:.3f} "
              f"maxΔp={pr['plv']['maxdp_after_phase']:.3f} | "
              f"vs 偏相关: duet {pr['duet']['rho_vs_partialcorr']:+.3f} "
              f"coh {pr['coh']['rho_vs_partialcorr']:+.3f} "
              f"plv {pr['plv']['rho_vs_partialcorr']:+.3f}", flush=True)

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), a.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"\n落盘 -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
