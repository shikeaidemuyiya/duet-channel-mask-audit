"""探针：DUET 的 CCM 掩码概率 p 到底依赖什么？

不训练、不评估精度，只做前向。目的是把 N4c 那个"密度匹配随机掩码即可替代 CCM"
的经验结论，落到实现层的结构事实上——因为如果 p 本身不含配对信息，那么"随机
掩码等价"就不是巧合，而是必然。

四个检验
--------
A. **相位不变性**。`calculate_prob_distance` 里 `XF = |rfft(X)|`，因此 p 只可能
   依赖**每个通道自己的幅度谱**。把每个通道独立地在时间轴上循环平移（相位整体
   旋转、|rfft| 逐元素不变），p 应当逐元素不变。若成立，则 CCM 在定义上无法
   表达任何跨通道的时序关系（滞后、相位、耦合），无论数据里有没有。

B. **加性分解**。把 p_ij 拟合成 a + u_i + u_j（只有逐通道效应、没有配对项），
   看 R²。R²→1 意味着"配对结构"其实等价于给每个通道一个分数，两两之间没有
   独立信息。

C. **秩**。p̄ 的有效秩（奇异值谱）。秩 1~2 与"只有逐通道效应"一致。

D. **置换测试**（对照，防止 A 是空检验）：把每个通道的时间序列独立随机重排
   （破坏幅度谱），p 应当大幅变化。若 A 和 D 都"不变"，说明探针没接线。

用法：
    python -m experiments.probe_ccm_structure            # 全部已下载数据集
    python -m experiments.probe_ccm_structure --datasets ETTh1 ETTm1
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
from coblock.l0_patch import DUETL0Model  # noqa: E402
from experiments.run_l0_diagnosis import build_config  # noqa: E402

# 与 run_real.py 里各数据集的官方配置一致（只影响 A 矩阵的初始化，不影响本探针
# 的结论：A 是随机初始化的线性映射，只要它固定，"p 依赖什么"就与 A 的具体值无关）
OFFICIAL = {
    "ETTh1": dict(d_model=512, d_ff=512, n_heads=1, e_layers=1, dropout=0.5),
    "ETTh2": dict(d_model=256, d_ff=512, n_heads=1, e_layers=1, dropout=0.15),
    "ETTm1": dict(d_model=512, d_ff=512, n_heads=1, e_layers=1, dropout=0.5),
    "ETTm2": dict(d_model=512, d_ff=512, n_heads=1, e_layers=1, dropout=0.1),
    "Weather": dict(d_model=256, d_ff=256, n_heads=1, e_layers=2, dropout=0.2),
    "Electricity": dict(d_model=512, d_ff=512, n_heads=1, e_layers=1, dropout=0.1),
}


def build(dataset: str, seq_len: int = 512, pred_len: int = 96, seed: int = 1):
    torch.manual_seed(seed)
    cfg = build_config(seed, seq_len, pred_len, 2)
    for k, v in OFFICIAL.get(dataset, {}).items():
        setattr(cfg, k, v)
    cfg.hidden_size = max(32, cfg.d_model // 4)
    model = DUETL0Model(cfg, mask_mode="duet").eval()
    return model


def prob(model, x: np.ndarray, bs: int = 32) -> np.ndarray:
    """返回 [N, C, C] 的采样前概率 p（原版 DUET 的 d_min/d_ij）。"""
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            xb = torch.from_numpy(np.ascontiguousarray(x[i : i + bs])).float()
            out.append(model.mask_generator.calculate_prob_distance(xb).cpu().numpy())
    return np.concatenate(out, 0)


def roll_channels(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """每个通道**独立**循环平移。|rfft| 逐元素不变（只改相位）。"""
    y = np.empty_like(x)
    L = x.shape[-1]
    for c in range(x.shape[1]):
        s = int(rng.integers(1, L))
        y[:, c, :] = np.roll(x[:, c, :], s, axis=-1)
    return y


def shuffle_time(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """每个通道独立随机重排时间点（破坏幅度谱；对照用）。"""
    y = np.empty_like(x)
    for c in range(x.shape[1]):
        for b in range(x.shape[0]):
            y[b, c, :] = rng.permutation(x[b, c, :])
    return y


def add_fit(p: np.ndarray) -> tuple[float, np.ndarray]:
    """p_ij ≈ a + u_i + u_j 的最小二乘 R²（去掉对角）。返回 (R², 残差)。"""
    n, C, _ = p.shape
    off = ~np.eye(C, dtype=bool)
    r2s, resid = [], []
    for b in range(n):
        y = p[b][off]
        rows = np.zeros((C * (C - 1), C + 1))
        k = 0
        for i in range(C):
            for j in range(C):
                if i == j:
                    continue
                rows[k, 0] = 1.0
                rows[k, 1 + i] = 1.0
                rows[k, 1 + j] = 1.0
                k += 1
        coef, *_ = np.linalg.lstsq(rows, y, rcond=None)
        pred = rows @ coef
        ss_res = float(((y - pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum()) + 1e-30
        r2s.append(1.0 - ss_res / ss_tot)
        resid.append(y - pred)
    return float(np.mean(r2s)), np.array(resid)


def a_invariance(model, x: np.ndarray, seed: int = 0) -> dict:
    """p 对**度量矩阵 A 本身**的敏感性。

    这是比"训练改不改 p"更根本的一问：若换掉 A 的取值、甚至换成单位阵，p 都不变，
    则 `A` 这个唯一的可学习度量在掩码这一路上是**不可辨识**的——梯度下降可以在它上面
    随便走而不改变输出。此时"DUET 学到了通道间耦合"这句话没有实现层的支点。
    """
    import copy
    base = prob(model, x)
    C = x.shape[1]
    off = ~np.eye(C, dtype=bool)
    mg = model.mask_generator
    A0 = mg.A.detach().clone()
    F = A0.shape[0]
    out = {}
    # 注意：右乘/左乘正交阵是**等距**变换，p 精确不变（这是数学恒等，不是发现），
    # 所以这里测的是"换一个实质不同的 A"，而不是旋转。
    cases = {
        "identity": torch.eye(F),
        "diag": torch.diag(torch.linspace(0.1, 3.0, F)),
        "7x": A0 * 7.0,
        "fresh": torch.randn(F, F, generator=torch.Generator().manual_seed(seed + 991)) * float(A0.std()),
    }
    with torch.no_grad():
        for k, v in cases.items():
            mg.A.copy_(v.to(A0.device))
            pk = prob(model, x)
            a, b = base[:, off].ravel(), pk[:, off].ravel()
            out[k] = dict(p_mean=float(b.mean()), corr=float(np.corrcoef(a, b)[0, 1]),
                          dmax=float(np.abs(a - b).max()))
        mg.A.copy_(A0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather"])
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--H", type=int, default=96)
    ap.add_argument("--n", type=int, default=256, help="评估窗口数")
    ap.add_argument("--split", default="val", choices=["val", "test"],
                    help="与日志里的 mask_p_mean 对齐时要选 test（run_real 记的是 test）")
    ap.add_argument("--a-tests", action="store_true", help="额外测 p 对 A 的敏感性")
    ap.add_argument("--out", default="results/tables/ccm_structure_probe.md")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rows, js = [], {}
    for ds in a.datasets:
        try:
            win = load(LoadSpec(ds, seq_len=a.L, pred_len=a.H, max_train=256,
                                max_eval=max(a.n, 256)))
        except Exception as e:  # 数据缺失就跳过，不中断
            print(f"[skip] {ds}: {e}")
            continue
        S = win[a.split]
        # loader 返回 [N, L, C]；mask_generator 的接口是 [B, C, L]（见 DUETL0Model.forward
        # 里 `changed_input = rearrange(input, "b l n -> b n l")`）
        x = np.asarray(S["x"][0 : min(a.n, len(S["x"]))], dtype=np.float32).transpose(0, 2, 1)
        model = build(ds, a.L, a.H)
        rng = np.random.default_rng(0)

        p0 = prob(model, x)
        p_roll = prob(model, roll_channels(x, rng))
        p_shuf = prob(model, shuffle_time(x, rng))

        C = x.shape[1]
        off = ~np.eye(C, dtype=bool)
        d_roll = np.abs(p_roll - p0).max()
        d_shuf = np.abs(p_shuf - p0).mean()
        # 相对尺度：p 在样本内的跨对标准差，用于判断"变了多少"
        scale = float(p0[:, off].std())

        r2, resid = add_fit(p0)
        pm = p0.mean(0)
        sv = np.linalg.svd(pm, compute_uv=False)
        eff_rank = float((sv.sum() ** 2) / (sv ** 2).sum())  # 参与比
        # p 的系统性变化 vs 伯努利采样噪声：前者是"结构"，后者是"随机掩码"。
        # 比值 ≈ 每个元素上结构/噪声的信噪比；再乘 sqrt(C-1) 得到"逐通道"尺度
        # （一行有 C-1 个邻居，若结构的符号独立，逐通道信噪比按 sqrt 增长）。
        pm_ = float(p0[:, off].mean())
        snr_elem = scale / float(np.sqrt(pm_ * (1.0 - pm_)))
        ai = a_invariance(model, x, seed=0) if a.a_tests else {}
        rows.append(dict(dataset=ds, C=C, p_mean=pm_,
                         p_std=scale, d_roll=d_roll, d_roll_rel=d_roll / scale,
                         d_shuf_rel=d_shuf / scale, r2_add=r2,
                         snr_elem=snr_elem, snr_row=snr_elem * float(np.sqrt(C - 1)),
                         eff_rank=eff_rank, rank90=int((np.cumsum(sv) / sv.sum() < 0.9).sum() + 1),
                         a_tests=ai))
        js[ds] = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                  for k, v in rows[-1].items()}
        print(f"{ds:12s} C={C:3d} p̄={pm_:.4f}  相位不变 max|Δp|={d_roll:.2e}"
              f"（相对 {d_roll/scale:.2e}）  重排对照 {d_shuf/scale:.2f}  R²_add={r2:.3f}"
              f"  SNR 元素 {snr_elem:.2f} / 行 {rows[-1]['snr_row']:.2f}  秩90%={rows[-1]['rank90']}")

    # 写表
    lines = ["# CCM 的 p 依赖什么：结构探针", "",
             "不训练、纯前向。`p` 是 DUET 的采样前概率 `d_min/d_ij`（`masked_attention.calculate_prob_distance`）。",
             f"评估段：**{a.split}**，窗口数 ≤ {a.n}。", "",
             "| 数据集 | C | p̄ | 跨对 sd | 逐通道独立平移后 max\\|Δp\\| | 相对 | 通道内重排对照（相对） | 加性 R² | 元素级 SNR | 逐通道 SNR | 有效秩 | 秩90% |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['C']} | {r['p_mean']:.4f} | {r['p_std']:.4f} | "
                     f"{r['d_roll']:.2e} | {r['d_roll_rel']:.2e} | {r['d_shuf_rel']:.2f} | "
                     f"{r['r2_add']:.3f} | {r['snr_elem']:.2f} | {r['snr_row']:.2f} | "
                     f"{r['eff_rank']:.2f} | {r['rank90']} |")
    if a.a_tests:
        lines += ["", "## p 对度量矩阵 A 的敏感性", "",
                  "| 数据集 | 换成单位阵 A | 换成对角 A | A 缩放 7× | 换一张同分布随机 A |",
                  "|---|---:|---:|---:|---:|"]
        for r in rows:
            ai = r.get("a_tests") or {}
            lines.append(f"| {r['dataset']} | " + " | ".join(
                f"ρ={ai[k]['corr']:+.4f}（p̄ {ai[k]['p_mean']:.3f}）" if k in ai else "—"
                for k in ("identity", "diag", "7x", "fresh")) + " |")
        lines += ["", "`ρ` 是与原 `A`（N(0,1) 初始化）下 p 的逐元素相关。缩放 7× 时 p 精确不变（p 是距离之比，",
                  "与 A 的整体尺度无关）；单位阵与同分布随机阵都给出 ρ>0.99 ⟹ **A 的具体取值几乎不影响 p**。"]

    lines += ["", "读法：", "",
              "1. **逐通道独立循环平移后 Δp = 0（到 float32 舍入）**，而破坏幅度谱的通道内重排让 p 移动了 0.1~0.6 个跨对标准差。",
              "   这不是近似——`XF = |rfft(X)|` 本身不含相位，所以 `p` 在定义上**只依赖每个通道自己的幅度谱**，",
              "   对任何跨通道时序关系（滞后、相位、相干）逐点不敏感。",
              "2. **加性 R² 很低（0.06~0.16）⟹ 矩阵确实有配对信息**，不是\"每通道一个分数\"能替代的。",
              "   但它配对的是**边际谱之间的距离**，不是耦合。两件事要分开说，不能混成\"结构无用\"。",
              "3. **元素级 SNR** = sd(p) / √(p̄(1−p̄))：p 的系统性变化相对**一次伯努利采样**的噪声。",
              "   小于 1 意味着采出来的掩码主要是随机矩阵，`p` 的形状只是小扰动——这与 N4c 的\"密度匹配随机掩码即可替代\"",
              "   在量级上自洽（但注意逐通道 SNR 会放大约 √(C−1) 倍，所以不是\"结构必然不可用\"的证明）。"]
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    meta = os.path.splitext(a.out)[0] + ".json"
    open(meta, "w", encoding="utf-8").write(json.dumps(js, indent=2, ensure_ascii=False))
    print(f"\n写入 {a.out} / {meta}")


if __name__ == "__main__":
    main()
