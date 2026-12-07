"""TCM 的门控到底在读什么？——竞争回归（第 6 轮评审 §4.3），附带专家—谱带诊断（§4.2）

评审的原话：你只证了 TCM"不是日历、尺度不变"，没证"是谱"。所以
"dual 是同一谱算子用两次"这句话还不能写死。要么证，要么改口。

可测的四个特征组（同一个因变量，四组自变量分别回归）
----------------------------------------------------
spec   : 纯**谱形状**，全部尺度不变——主频位置、谱质心、谱熵、谱平坦度、
         三个频带能量占比、季节强度。若 spec 赢，`dual 是同一谱算子用两次`成立。
level  : 窗内水平/斜率——均值、标准差、极差、OLS 斜率、首值、末值。
         若 level 赢，改口为"两个分支都在读窗口统计量，但都不是它声称的语义"。
cal    : 日历 one-hot（小时 24 + 星期 7）。零分布由同维度随机特征给出。
rand   : 与 spec 同维数的高斯噪声，纯粹的过拟合上界（应当接近 0）。

为什么用**留出 R²**而不是样本内 R²
----------------------------------
cal 有 31 个哑变量、样本是 N×C（ETTh1 上 1200×7 = 8400），样本内 R² 必然不低；
不过拟合就分不清"日历真的被读了"与"线性模型能吃下 31 个自由度"。所以
前 70% 窗口拟合、后 30% 窗口评估，只报**留出** R²。日历特征还额外与同维随机
特征对照——若 cal ≈ rand，说明那点 R² 全是自由度。

因变量
------
门控 logit（`cluster.gate` 的输出，softmax 之前）。K=2 时用 logit₁−logit₀，
K>2 时逐 logit 做并取平均。`argmax` 是同一 logit 的单调函数，所以这条链
"特征 → logit → expert 选择"是完整的，回归 logit 比回归 argmax 更有效。

用法
----
    python -m experiments.probe_tcm_compete --dataset ETTh1
    python -m experiments.probe_tcm_compete --dataset Electricity --max-train 4000 --first-channels 64
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from data.tfb_loader import DATASETS, LoadSpec, load                # noqa: E402
from experiments.probe_a_forward import OFFICIAL, build             # noqa: E402
from experiments.probe_tcm_calendar import read_dates               # noqa: E402
from experiments.run_l0_diagnosis import train_one                  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(HERE))
TAB = os.path.join(PROJECT, "results", "tables")


# ---------------------------------------------------------------- 特征
def _spec_feats(X: np.ndarray) -> np.ndarray:
    """X: (N, L, C) -> (N, C, 9)：全部尺度不变（比值/位置，不含幅度）。"""
    N, L, C = X.shape
    S = np.abs(np.fft.rfft(X, axis=1)) ** 2                    # (N, F, C)
    P = S[:, 1:, :]                                            # 丢 DC -> (N, F-1, C)
    nf = P.shape[1]
    tot = P.sum(1) + 1e-12                                     # (N, C)
    f = np.arange(1, nf + 1)[None, :, None] / max(nf, 1)        # (1, F-1, 1) 归一化频率
    out = []
    out.append((P.argmax(1) + 1) / max(nf, 1))                 # 1 主频位置
    out.append((f * P).sum(1) / tot)                           # 2 谱质心
    q = P / tot[:, None, :]
    out.append(-(q * np.log(q + 1e-12)).sum(1) / np.log(nf))   # 3 谱熵
    out.append(np.exp(np.log(P + 1e-12).mean(1)) / (P.mean(1) + 1e-12))  # 4 平坦度
    fn = f.reshape(-1)                                         # (F-1,)
    b1 = fn < 1 / 24.0                                         # 日周期以下
    b2 = (fn >= 1 / 24.0) & (fn < 1 / 8.0)
    b3 = fn >= 1 / 8.0
    out.append(P[:, b1, :].sum(1) / tot)                       # 5 低频占比
    out.append(P[:, b2, :].sum(1) / tot)                       # 6 中频占比
    out.append(P[:, b3, :].sum(1) / tot)                       # 7 高频占比
    out.append(P.max(1) / tot)                                 # 8 峰值占比
    A = np.abs(np.fft.rfft(X, axis=1))[:, 1:, :]               # 幅度谱 (N,F-1,C)
    out.append((A * f).sum(1) / (A.sum(1) + 1e-12))            # 9 幅度谱质心
    M = np.stack(out, -1)                                      # (N, C, 9)
    return np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)


def _level_feats(X: np.ndarray) -> np.ndarray:
    """水平/斜率：带量纲，用来检验"是不是只在读规模"。"""
    N, L, C = X.shape
    t = np.arange(L, dtype=np.float64)
    tc = t - t.mean()
    slope = (X * tc[None, :, None]).sum(1) / (tc ** 2).sum()    # (N, C)
    return np.stack([X.mean(1), X.std(1), X.max(1) - X.min(1), slope,
                     X[:, 0, :], X[:, -1, :]], -1)


def _cal_feats(dataset: str, stamps: np.ndarray) -> tuple[np.ndarray, list]:
    """(N, d_cal) 日历 one-hot：小时 24 + 星期 7（ETT 与 Elec 都有时间戳）。"""
    hours, wdays = [], []
    for s in stamps:
        s = s.strip().replace("/", "-")
        try:
            date, _, clock = s.partition(" ")
            hours.append(int(clock.split(":")[0]) if clock else 0)
            import datetime as dt
            wdays.append(dt.date.fromisoformat(date[:10]).weekday())
        except Exception:
            hours.append(0)
            wdays.append(0)
    H = np.zeros((len(stamps), 24))
    H[np.arange(len(stamps)), np.array(hours)] = 1.0
    W = np.zeros((len(stamps), 7))
    W[np.arange(len(stamps)), np.array(wdays)] = 1.0
    return np.concatenate([H, W], 1), ["hour"] * 24 + ["wday"] * 7


# ---------------------------------------------------------------- 回归
def _ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1))], 1)
    G = Z.T @ Z + alpha * np.eye(Z.shape[1])
    G[-1, -1] -= alpha                     # 不惩罚截距
    return np.linalg.solve(G, Z.T @ y), mu, sd


def _holdout_r2(F: np.ndarray, y: np.ndarray, frac: float = 0.7,
                alpha: float = 1.0) -> float:
    n = len(y)
    k = int(n * frac)
    (w, mu, sd) = _ridge_fit(F[:k], y[:k], alpha)
    Z = np.concatenate([(F[k:] - mu) / sd, np.ones((n - k, 1))], 1)
    pred = Z @ w
    sse = float(((y[k:] - pred) ** 2).sum())
    sst = float(((y[k:] - y[k:].mean()) ** 2).sum())
    return 1.0 - sse / max(sst, 1e-12)


def _effective_filter(model, seq_len: int) -> dict:
    """直接读门控的**等效线性滤波器**，而不是猜它读什么。

    为什么这条路比回归硬
    --------------------
    回归（本脚本上半段）只能问"我准备的特征字典解释了多少"。四组特征留出 R²
    全在 0 附近时，无法区分两种解释：门控读的东西不在字典里，或门控几乎不变。
    而门控的结构是确定的：

        logit = W₂ · ReLU(W₁ x)     W₁: (h, L)，W₂: (K, h)

    ReLU 只在 x 的某个锥内分段线性，但**等效滤波器** `v_k = W₂[k] · W₁` 是
    可数的对象：在激活区域里 logit ≈ v_k · x。于是：

      - `v_k` 的能量集中在 f=0 ⟹ 门控读的是**水平**（窗内均值）；
      - 集中在某个非零频点 ⟹ 读的是**周期/季节性**；
      - 分散 ⟹ 读的是宽带的**形状**。

    这一步把"dual 是不是同一谱算子用两次"变成一个可以逐位核对的量，
    而且不需要任何拟合。随机高斯权重的频响作为零分布（近似平坦的对照）。
    """
    import torch as _t
    gate = model.cluster.gate
    lin = None
    for m in gate.modules():
        if isinstance(m, _t.nn.Linear) and m.weight.shape[1] == seq_len:
            lin = m
            break
    if lin is None:
        return {}
    W1 = lin.weight.detach().float().cpu().numpy()          # (h, L)
    last = None
    for m in gate.modules():
        if isinstance(m, _t.nn.Linear):
            last = m
    W2 = last.weight.detach().float().cpu().numpy()          # (K, h)
    L = W1.shape[1]
    F = L // 2 + 1
    f = np.arange(F) / max(F - 1, 1)
    bands = {"dc": f < 1e-9,
             "vlow": (f > 0) & (f < 1 / 24),
             "low": (f >= 1 / 24) & (f < 1 / 8),
             "mid": (f >= 1 / 8) & (f < 1 / 4),
             "high": f >= 1 / 4}

    def resp(v):
        r = np.abs(np.fft.rfft(v))
        e = r ** 2
        tot = e.sum() + 1e-18
        cen = float((f * e).sum() / tot)
        sh = {k: float(e[m].sum() / tot) for k, m in bands.items()}
        # 峰值频点与主导度（单频占比）
        peak = int(e[1:].argmax()) + 1 if F > 1 else 0
        return dict(centroid=cen, bands=sh, peak_freq=float(f[peak]),
                    peak_share=float(e[peak] / tot))

    out = {"n_hidden": int(W1.shape[0]), "n_experts": int(W2.shape[0]),
           "expert_filter": {int(k): resp(W2[k] @ W1) for k in range(W2.shape[0])},
           "row_centroid_mean": float(np.mean([resp(w)["centroid"] for w in W1])),
           "row_dc_share_mean": float(np.mean([resp(w)["bands"]["dc"] for w in W1]))}
    rng = np.random.default_rng(0)
    null = []
    for _ in range(64):
        v = rng.standard_normal(L)
        r = np.abs(np.fft.rfft(v))
        e = r ** 2
        null.append(float((f * e).sum() / (e.sum() + 1e-18)))
    out["null_centroid_mean"] = float(np.mean(null))
    out["null_centroid_sd"] = float(np.std(null))
    return out


def run(dataset: str, epochs: int, max_train: int, seed: int, n_eval: int,
        first_channels: int, verbose: bool) -> dict:
    o = OFFICIAL[dataset]
    win = load(LoadSpec(dataset, seq_len=512, pred_len=96,
                        max_train=(max_train or None), max_eval=n_eval,
                        first_channels=(first_channels or None)))
    C = win["meta"]["channels"]
    cfg = build(dataset, seed, C=C)
    vb = min(128, max(8, int(2e9 / max(C * C * 257 * 4, 1))))
    model, val = train_one("duet", cfg, win, epochs, o["batch"], 5e-4, seed, 8,
                           verbose=verbose, use_oracle=False, noise_p=0.0, warmup=0,
                           router_ckpt=None, oracle_key="regime", plr_from=None,
                           loss="mae", val_batch=vb, lradj="type1", freeze_mask=False)
    model.eval()
    dev = next(model.parameters()).device

    idx = win["test"]["idx"]
    X = np.ascontiguousarray(win["test"]["x"][np.arange(len(idx))])   # (N, L, C)
    with torch.no_grad():
        xb = torch.from_numpy(X).to(dev)
        ci = xb.permute(0, 2, 1).reshape(-1, xb.shape[1], 1)
        logit = model.cluster.gate(ci).cpu().numpy().reshape(len(idx), C, -1)
    K = logit.shape[-1]
    y = logit[..., 1] - logit[..., 0] if K == 2 else logit.mean(-1)
    y = y.reshape(-1)

    Fs = _spec_feats(X).reshape(-1, 9)
    Fl = _level_feats(X).reshape(-1, 6)
    stamps = read_dates(dataset)[: win["meta"]["rows"]][idx - 1]
    Fc, _ = _cal_feats(dataset, stamps)
    Fc = np.repeat(Fc, C, axis=0)              # 同一窗内 C 个通道共享日历
    rng = np.random.default_rng(0)
    Fr = rng.standard_normal(Fs.shape)
    Frand_cal = rng.standard_normal(Fc.shape)

    groups = {"spec": Fs, "level": Fl, "cal": Fc, "rand(spec维)": Fr,
              "rand(cal维)": Frand_cal}
    r2 = {k: float(_holdout_r2(v, y)) for k, v in groups.items()}
    # 联合：spec+level（同一模型里谁解释得多）
    r2["spec+level"] = float(_holdout_r2(np.concatenate([Fs, Fl], 1), y))
    # 字典充分性的上界：直接把整窗 512 点送进同样强度的岭回归。
    # 它是"门控读的东西能不能被**任何**线性泛函抓住"的参照——
    # 若 raw 也 ≈ 0，则问题不在我的特征字典，而在门控本身几乎不随窗口变。
    Fr_raw = X.reshape(len(idx) * C, -1).astype(np.float64)
    r2["raw512(参照)"] = float(_holdout_r2(Fr_raw, y, alpha=50.0))

    # 单特征秩相关：不依赖任何拟合，是"它读不读这个量"最稳的形式。
    # 全局线性回归在这里失效（因变量是 ReLU 的分段线性泛函，拟合抓不到），
    # 所以这一列是本表的**主证据**，R² 只作为"线性可解释性"的旁证。
    def _sp(a):
        ra = np.argsort(np.argsort(a))
        rb = np.argsort(np.argsort(y))
        return float(np.corrcoef(ra, rb)[0, 1])

    names_s = ["主频位置", "谱质心", "谱熵", "平坦度", "低频占比", "中频占比",
               "高频占比", "峰值占比", "幅度质心"]
    names_l = ["窗均值", "窗标准差", "极差", "斜率", "首值", "末值"]
    spear = {n: _sp(Fs[:, i]) for i, n in enumerate(names_s)}
    spear.update({n: _sp(Fl[:, i]) for i, n in enumerate(names_l)})

    # 标准化系数（在 spec 组内看谁最重）
    w, mu, sd = _ridge_fit(Fs, y)
    coef = {n: float(c) for n, c in zip(names_s, w[:-1])}

    # 专家—谱带（§4.2 的廉价版）：assignment 与主频位置的关系
    assign = logit.argmax(-1)                                   # (N, C)
    dom = (np.abs(np.fft.rfft(X, axis=1)) ** 2)[:, 1:, :].argmax(1) / (X.shape[1] // 2)
    band = {int(k): dict(share=float((assign == k).mean()),
                         dom_mean=float(dom[assign == k].mean()) if (assign == k).any() else float("nan"),
                         dom_sd=float(dom[assign == k].std()) if (assign == k).sum() > 1 else float("nan"))
            for k in range(K)}
    # 专家之间的主频差异：eta²（组间方差/总方差）
    gmean = dom.mean()
    ssb = sum((assign == k).sum() * (dom[assign == k].mean() - gmean) ** 2
              for k in range(K) if (assign == k).any())
    eta2 = float(ssb / max(((dom - gmean) ** 2).sum(), 1e-12))

    return dict(dataset=dataset, channels=C, experts=int(K), k=int(cfg.k),
                val_mse=float(val), n_eval=int(len(idx)),
                r2_holdout=r2, spec_coef=coef, spearman=spear,
                spec_coef_absmean=float(np.abs(w[:-1]).mean()),
                expert_band=band, expert_band_eta2=eta2,
                gate_filter=_effective_filter(model, int(cfg.seq_len)),
                logit_std=float(y.std()),
                logit_within_ch_std=float(logit.std(0).mean()),
                assign_flip=float(np.mean([
                    1.0 - np.bincount(assign[:, c] - assign[:, c].min()).max() / len(assign)
                    for c in range(C)])),
                n_feat=dict(spec=9, level=6, cal=int(Fc.shape[1])))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ETTh1")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-eval", type=int, default=1200)
    ap.add_argument("--first-channels", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=os.path.join(TAB, "tcm_compete.json"))
    a = ap.parse_args()

    r = run(a.dataset, a.epochs, a.max_train, a.seed, a.max_eval,
            a.first_channels, a.verbose)
    print(f"{r['dataset']:12} C={r['channels']:3d} M={r['experts']} k={r['k']} "
          f"val={r['val_mse']:.4f}  n={r['n_eval']}")
    print("  留出 R²：" + "  ".join(f"{k}={v:+.3f}" for k, v in r["r2_holdout"].items()))
    print("  秩相关：" + "  ".join(f"{k}={v:+.3f}" for k, v in r["spearman"].items()))
    print(f"  专家—主频 eta²={r['expert_band_eta2']:.3f}  "
          + "  ".join(f"e{k}:share={v['share']:.2f},dom={v['dom_mean']:.3f}"
                      for k, v in r["expert_band"].items()))
    print(f"  logit sd={r['logit_std']:.3f} 通道内 sd={r['logit_within_ch_std']:.3f} "
          f"→ 逐窗翻转率 {r['assign_flip']:.3f}", flush=True)
    gf = r.get("gate_filter") or {}
    if gf:
        for k, v in gf["expert_filter"].items():
            print(f"  等效滤波器 e{k}: 质心={v['centroid']:.3f} 峰值f={v['peak_freq']:.3f}"
                  f"(占 {v['peak_share']:.2f}) 频带 "
                  + " ".join(f"{b}={s:.2f}" for b, s in v["bands"].items()))
        print(f"  零分布（随机高斯）质心 {gf['null_centroid_mean']:.3f}"
              f"±{gf['null_centroid_sd']:.3f}", flush=True)

    old = []
    if os.path.exists(a.out):
        try:
            old = json.load(open(a.out, encoding="utf-8"))
        except json.JSONDecodeError:
            old = []
    old = [q for q in old if q.get("dataset") != r["dataset"]] + [r]
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False, indent=1)
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
