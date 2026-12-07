"""`A` 到底被用了吗？——第 5 轮评审 §2.2 的接线核查

评审的质疑很具体：换单位阵 ρ=0.999、换随机阵 0.997、缩放 7× 1.0000，
ρ 太接近 1，"更像接线问题，不像科学发现"。要求做 step-0 干预并定位 `A`
在前向里的位置。本脚本给三个层级的答案：

1. **接线（正向对照）**。`A=0` 时 `dist≡0` ⟹ `p` 全部饱和到 0.99。
   若连这个都测不出来，探针本身没接上。
2. **位置**。`dist_ij = ‖A·Δ_ij‖² = Δ_ijᵀ(AᵀA)Δ_ij`，而 `p = d_min/d`。
   **任何全局尺度都精确约掉**（`A=cI` 对任意 c 给出逐位相同的 p），
   所以 `A` 在前向里只以"二次型"的身份出现，可辨识的自由度只剩
   `AᵀA` 的**各向异性**。缩放 7× 给出 ρ=1.0000 不是 bug，是这条恒等式的必然。
3. **各向异性的量级**。把 `log d_ij` 对"只含全局尺度"的模型回归，残差即
   各向异性。初始 `A ~ N(0,1)` 时 `AᵀA = F·I + E`，`‖E‖/F ≈ √(2/F)`，
   F=257 时约 6%；这就是 0.999 的来源——不是"没接上"，是"只剩这么点自由度"。
4. **训练后**。`--train` 时训一版 DUET，比较 `A_0/A_t` 的距离与 `p` 的变化：
   若 `A` 被训练改掉一大截而 `p` 不动，则该方向在损失里是平的（与
   `frozen`（冻结掩码）臂 −0.003% 的精度结果互相印证）。

用法：
    python -m experiments.probe_a_forward                 # 纯前向（秒级）
    python -m experiments.probe_a_forward --train --datasets ETTh1 ETTm1
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from data.tfb_loader import LoadSpec, load                       # noqa: E402
from experiments.run_l0_diagnosis import build_config, train_one  # noqa: E402
from coblock.l0_patch import DUETL0Model                         # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(HERE))
TAB = os.path.join(PROJECT, "results", "tables")

# 与 run_real / probe_ccm_structure 一致的官方配置
OFFICIAL = {
    "ETTh1": dict(d_model=512, d_ff=512, n_heads=1, e_layers=1, dropout=0.5,
                  fc_dropout=0.1, experts=2, k=1, batch=32),
    "ETTh2": dict(d_model=256, d_ff=512, n_heads=1, e_layers=1, dropout=0.15,
                  fc_dropout=0.1, experts=2, k=1, batch=32),
    "ETTm1": dict(d_model=512, d_ff=512, n_heads=1, e_layers=1, dropout=0.5,
                  fc_dropout=0.2, experts=4, k=2, batch=64),
    "ETTm2": dict(d_model=512, d_ff=512, n_heads=1, e_layers=1, dropout=0.1,
                  fc_dropout=0.1, experts=2, k=1, batch=32),
    "Weather": dict(d_model=256, d_ff=256, n_heads=1, e_layers=2, dropout=0.2,
                    fc_dropout=0.1, experts=4, k=2, batch=32),
    "Electricity": dict(d_model=512, d_ff=512, n_heads=1, e_layers=1, dropout=0.5,
                        fc_dropout=0.1, experts=2, k=1, batch=32),
}


def build(dataset: str, seed: int = 1, C: int | None = None,
          L: int = 512, H: int = 96):
    """C=None 时用该数据集的官方通道数；run() 里会在 load 后显式传入真实 C。"""
    torch.manual_seed(seed)
    o = OFFICIAL[dataset]
    if C is None:
        C = {"ETTh1": 7, "ETTh2": 7, "ETTm1": 7, "ETTm2": 7,
             "Weather": 21, "Electricity": 321}[dataset]
    cfg = build_config(C, L, H, o["experts"])
    cfg.d_model, cfg.d_ff = o["d_model"], o["d_ff"]
    cfg.n_heads, cfg.e_layers = o["n_heads"], o["e_layers"]
    cfg.dropout, cfg.fc_dropout = o["dropout"], o["fc_dropout"]
    cfg.k, cfg.factor, cfg.lradj = o["k"], 3, "type1"
    cfg.hidden_size = max(32, cfg.d_model // 4)
    cfg.seed = seed
    return cfg


def probs(mg, X: np.ndarray, bs: int = 16) -> np.ndarray:
    """批量算采样前概率（用模型自己的 calculate_prob_distance，保证口径一致）。"""
    out = []
    dev = mg.A.device
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs].transpose(0, 2, 1))).float().to(dev)
            out.append(mg.calculate_prob_distance(xb).cpu().numpy())
    return np.concatenate(out, 0)


def off(a):
    return a[..., ~np.eye(a.shape[-1], dtype=bool)]


def rho(a, b):
    """元素级相关（全体摊平）。"""
    x, y = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def rho_per_window(a, b):
    """逐窗相关再平均：只问"同一窗内哪些对被保留"的排序变了多少。"""
    rs = [rho(a[i], b[i]) for i in range(len(a))]
    rs = [r for r in rs if np.isfinite(r)]
    return float(np.mean(rs)) if rs else float("nan")


def rho_pbar(a, b):
    """窗平均后的 p̄ 的相关：这才是"掩码在平均意义上长什么样"。"""
    return rho(np.nanmean(a, 0), np.nanmean(b, 0))


def scale_only_r2(d: np.ndarray, d_ref: np.ndarray) -> dict:
    """log d = log s + log d_ref 的拟合：R² 与残差（= 各向异性）。"""
    m = np.isfinite(d) & np.isfinite(d_ref) & (d > 0) & (d_ref > 0)
    y, x = np.log(d[m]), np.log(d_ref[m])
    xs = x - x.mean()
    ys = y - y.mean()
    r = float((xs * ys).sum() / np.sqrt((xs ** 2).sum() * (ys ** 2).sum()))
    resid = ys - r * xs
    return dict(r=r, r2=r * r, resid_sd=float(resid.std()),
                resid_p99=float(np.quantile(np.abs(resid), 0.99)))


def run(dataset: str, seed: int, n_win: int, do_train: bool, epochs: int) -> dict:
    win = load(LoadSpec(dataset, seq_len=512, pred_len=96, max_train=8000,
                        max_eval=600))
    C = win["meta"]["channels"]
    idx = np.unique(np.linspace(0, len(win["train"]["idx"]) - 1,
                                min(n_win, len(win["train"]["idx"]))).astype(int))
    X = win["train"]["x"][idx].astype(np.float32)
    cfg = build(dataset, seed, C=C)
    model = DUETL0Model(cfg, mask_mode="duet").eval()
    mg = model.mask_generator
    A0 = mg.A.detach().clone()
    F = A0.shape[0]

    p0 = probs(mg, X)
    res = dict(dataset=dataset, channels=C, freq_size=F, n_windows=int(len(idx)),
               dataset_seed=seed)

    # ---- 干预：同一份数据，只换 A ----
    g = torch.Generator().manual_seed(seed + 777)
    variants = {
        "I": torch.eye(F),
        "0": torch.zeros(F, F),
        "0.1I": 0.1 * torch.eye(F),
        "10I": 10.0 * torch.eye(F),
        "7*A_init": 7.0 * A0,
        "diag(A_init)": torch.diag(torch.diag(A0)),
        "rand": torch.randn(F, F, generator=g),
        "rand_orthscale": None,
    }
    res["interventions"] = {}
    with torch.no_grad():
        for name, M in variants.items():
            if M is None:
                continue
            mg.A.copy_(M.to(mg.A.dtype))
            p = probs(mg, X)
            pe0 = off(p0).ravel()
            pe = off(p).ravel()
            sd_bern = float(np.sqrt(np.mean(pe0 * (1 - pe0))))
            res["interventions"][name] = dict(
                maxdp=float(np.abs(p - p0).max()),
                rho=rho(p, p0),
                rho_win=rho_per_window(p, p0),
                rho_pbar=rho_pbar(p, p0),
                p_mean=float(off(p).mean()),
                dens=float((p > 0.5).mean()),
                # A 造成的扰动 vs 同一张掩码里伯努利采样的噪声
                sd_dp=float(np.std(pe - pe0)),
                sd_bern=sd_bern,
                snr_A=float(np.std(pe - pe0) / sd_bern) if sd_bern > 0 else float("nan"))
            # 距离侧：全局尺度能否解释掉全部差异
            if name in ("I", "rand", "diag(A_init)", "7*A_init"):
                d = dist_from_A(mg, A0 if name != "rand" else variants["rand"], X)
                dI = dist_from_A(mg, torch.eye(F), X)
                res["interventions"][name]["dist_scale_fit"] = scale_only_r2(d, dI)
        mg.A.copy_(A0)

    # ---- 各向异性：AᵀA 的谱 + 每对方向的乘性因子 ----
    with torch.no_grad():
        G = (A0.T @ A0).double().numpy()
    ev = np.linalg.eigvalsh(G)
    dI = dist_from_A(mg, torch.eye(F), X)
    dA = dist_from_A(mg, A0, X)
    rf = scale_only_r2(dA, dI)
    res["anisotropy_init"] = dict(
        F=F,
        eig_max_over_mean=float(ev.max() / ev.mean()),
        eig_min_over_mean=float(max(ev.min(), 0) / ev.mean()),
        # 逐对距离被 A 乘上的因子相对偏离：理论值 √(2/F)
        dist_scale_sd=float(rf["resid_sd"]),
        theory_sqrt2_over_F=float(np.sqrt(2.0 / F)))

    # ---- 训练后 ----
    if do_train:
        o = OFFICIAL[dataset]
        model2, val = train_one("duet", cfg, win, epochs, o["batch"], 5e-4, seed,
                                8, verbose=False, use_oracle=False, noise_p=0.0, warmup=0,
                                router_ckpt=None, oracle_key="regime", plr_from=None,
                                loss="mae", val_batch=128, lradj="type1", freeze_mask=False)
        At = model2.mask_generator.A.detach().cpu().clone()
        pt = probs(model2.mask_generator, X)
        with torch.no_grad():
            Gt = (At.cpu() @ At.cpu().T).double().numpy()
        evt = np.linalg.eigvalsh(Gt)
        dAt = dist_from_A(model2.mask_generator, At, X)
        rft = scale_only_r2(dAt, dI)
        res["trained"] = dict(
            val_mse=float(val),
            rel_dA=float((At - A0).norm() / A0.norm()),
            cosine_A=float(torch.nn.functional.cosine_similarity(
                At.flatten(), A0.flatten(), dim=0)),
            rho_p=rho(pt, p0),
            rho_pbar=rho_pbar(pt, p0),
            maxdp=float(np.abs(pt - p0).max()),
            p_mean=float(off(pt).mean()),
            dist_scale_sd=float(rft["resid_sd"]),
            eig_max_over_mean=float(evt.max() / evt.mean()))
    return res


def dist_from_A(mg, A: torch.Tensor, X: np.ndarray, bs: int = 16) -> np.ndarray:
    """给定 A，返回逐窗逐对的 dist（与 calculate_prob_distance 同一路径）。"""
    out = []
    old = mg.A.detach().clone()
    dev = mg.A.device
    with torch.no_grad():
        mg.A.copy_(A.to(device=dev, dtype=mg.A.dtype))
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs].transpose(0, 2, 1))).float().to(dev)
            XF = torch.abs(torch.fft.rfft(xb, dim=-1))     # B,C,F
            diff = XF.unsqueeze(2) - XF.unsqueeze(1)        # B,C,C,F
            temp = torch.einsum("dk,bxck->bxcd", mg.A, diff)
            d = torch.einsum("bxcd,bxcd->bxc", temp, temp)
            out.append(d.cpu().numpy())
        mg.A.copy_(old)
    return np.concatenate(out, 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["ETTh1", "ETTm1", "Weather", "Electricity"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--windows", type=int, default=200)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(TAB, "a_forward.json"))
    a = ap.parse_args()

    rows = []
    for ds in a.datasets:
        r = run(ds, a.seed, a.windows, a.train, a.epochs)
        rows.append(r)
        iv = r["interventions"]
        an = r["anisotropy_init"]
        print(f"{ds:12} F={r['freq_size']:3d} p̄={iv['I']['p_mean']:.3f} | "
              f"A=0: maxΔp={iv['0']['maxdp']:.3f} p̄→{iv['0']['p_mean']:.3f} | "
              f"7A: ρ={iv['7*A_init']['rho']:.4f} maxΔp={iv['7*A_init']['maxdp']:.1e} | "
              f"I: ρ_el={iv['I']['rho']:.3f} ρ_win={iv['I']['rho_win']:.3f} "
              f"ρ_p̄={iv['I']['rho_pbar']:.4f} | "
              f"rand: ρ_el={iv['rand']['rho']:.3f} ρ_p̄={iv['rand']['rho_pbar']:.4f} "
              f"SNR_A={iv['rand']['snr_A']:.2f} | "
              f"diag: ρ_p̄={iv['diag(A_init)']['rho_pbar']:.4f} | "
              f"乘性因子 sd={an['dist_scale_sd']:.3f} (√(2/F)={an['theory_sqrt2_over_F']:.3f})",
              flush=True)
        if "trained" in r:
            t = r["trained"]
            print(f"   训练后: ‖ΔA‖/‖A‖={t['rel_dA']:.3f} cos={t['cosine_A']:+.4f} "
                  f"ρ_el={t['rho_p']:.3f} ρ_p̄={t['rho_pbar']:.4f} p̄={t['p_mean']:.3f} "
                  f"乘法因子 sd={t['dist_scale_sd']:.3f}", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
