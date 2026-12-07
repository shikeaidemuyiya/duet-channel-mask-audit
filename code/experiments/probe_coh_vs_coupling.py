"""两种掩码分别在「读谱带」还是「读耦合」？——合成数据上有真值。

真实数据上只能拿偏相关当"真依赖"的代理。合成数据里 `W` 是真耦合、`fch` 是真主频，
于是可以把两个掩码的 `p̄` 分别对**两个已知量**做秩相关：

  ρ(p̄, |W_ij|)      —— 掩码是否在读耦合
  ρ(p̄, −|f_i − f_j|) —— 掩码是否在读谱带（主频接近 → p 大）

预期（也是本探针要检验的）：
  - DUET 的 `p` 只依赖边际幅度谱 ⟹ 与 |Δf| 强、与 |W| 弱；
  - `coh` 读互谱相干 ⟹ 与 |W| 的关系应当明显更强。
若成立，"相干性度量更接近耦合估计器"就有了合成真值下的定量支持（第三条独立证据，
前两条是 `coh_phase.md` 的相位反事实与真实数据偏相关）。

    python -m experiments.probe_coh_vs_coupling --spreads 0.0 0.4 0.8
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from synth.generator import MechDataConfig, generate  # noqa: E402
from coblock.coherence_mask import CoherenceMask  # noqa: E402
from coblock.vendor.masked_attention import Mahalanobis_mask  # noqa: E402


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def run(H: float, C: int = 24, n_win: int = 200, L: int = 96, seed: int = 1) -> dict:
    cfg = MechDataConfig(T=20000, C=C, K=2, L=L, H=12, alpha=1.0, beta=1.0,
                         freq_by="channel", freq_spread=H, seed=seed)
    d = generate(cfg)
    x = d["x"]                                     # [T, C]
    # 取 n_win 个不重叠窗
    starts = np.linspace(0, len(x) - L - 1, n_win).astype(int)
    X = np.stack([x[s:s + L].T for s in starts]).astype(np.float32)   # [n,C,L]
    W = np.abs(d["W"])
    np.fill_diagonal(W, 0.0)
    # 真主频（通道属性；freq_by=channel 且 spread>0 时由生成器内部决定）
    r2 = np.random.default_rng(cfg.seed + 991)
    u = np.linspace(0.0, 1.0, C)[r2.permutation(C)]
    fch = cfg.freq_lo * (cfg.freq_hi / cfg.freq_lo) ** (H * u) if H > 0 else None
    df = np.abs(fch[:, None] - fch[None, :]) if fch is not None else None

    off = ~np.eye(C, dtype=bool)
    out = dict(spread=H, channels=C, n_windows=n_win)
    for name, mg in (("duet", Mahalanobis_mask(L)),
                     ("coh", CoherenceMask(L, mode="coh")),
                     ("plv", CoherenceMask(L, mode="plv"))):
        t = torch.from_numpy(np.ascontiguousarray(X)).float()
        with torch.no_grad():
            p = mg.calculate_prob_distance(t).numpy()
        pbar = p.mean(0)
        out[name] = dict(
            p_mean=float(pbar[off].mean()),
            rho_W=spearman(pbar[off], W[off]),
            rho_delf=(spearman(pbar[off], -df[off]) if df is not None
                      else float("nan")),
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spreads", type=float, nargs="+", default=[0.0, 0.4, 0.8])
    ap.add_argument("--out", default="../results/tables/coh_vs_coupling.json")
    a = ap.parse_args()
    rows = []
    for H in a.spreads:
        r = run(H)
        rows.append(r)
        print(f"H={H:.1f} | duet: ρ(W)={r['duet']['rho_W']:+.3f} "
              f"ρ(−|Δf|)={r['duet']['rho_delf']:+.3f} | "
              f"coh: ρ(W)={r['coh']['rho_W']:+.3f} ρ(−|Δf|)={r['coh']['rho_delf']:+.3f} | "
              f"plv: ρ(W)={r['plv']['rho_W']:+.3f} ρ(−|Δf|)={r['plv']['rho_delf']:+.3f}",
              flush=True)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), a.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"\n落盘 -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
