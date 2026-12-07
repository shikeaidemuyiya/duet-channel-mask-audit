"""
L0 诊断实验：机制条件化通道门控是否只在"窗内机制不一致"时才有用？

核心可证伪预测（H1）
--------------------
L0 的交互因子只能通过 (z_i, z_j) 区分通道对。当一个窗口内所有通道机制一致时，
交互项退化为逐机制常数，无法区分通道对，因此：
    α = 0（完全同步）  → L0 与 DUET 的差距应 ≈ 0；
    α 增大（异步）     → 差距应随 α 上升。
若 α=0 时也出现大幅增益，说明增益来源不是"机制交互"，H1 被证伪。

对照组
------
duet  : 官方行为（掩码不吃 z）
l0    : 机制条件化门控（+2K+1 参数）
free  : 全 1 掩码（不过滤）。若 free 明显优于 duet，说明掩码本身在丢信息。

用法
----
python run_l0_diagnosis.py --quick                 # 冒烟：小数据 2 epoch
python run_l0_diagnosis.py --alpha 0 0.5 1 --beta 0 1 --seeds 1 2
"""

from __future__ import annotations

import argparse
import json
import re
import os
import sys
import time
import types
from itertools import permutations

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from coblock.l0_patch import DUETL0Model, count_params, attach_tail_router            # noqa: E402
from synth.generator import MechDataConfig, generate, make_windows  # noqa: E402


def _noisy_onehot(gb, num_experts, p: float):
    """oracle z + 逐通道标签翻转（p=0.12 模拟 88% 准确率的路由器）。

    用途：把"路由器准确率不够"与"路由器错在别处"分开。若 l0_ss 与
    l0_oracle_p12 落在同一水平，说明差距由准确率解释；若 ss 明显更差，
    说明误差结构（错在哪类样本上）才是关键。
    """
    z = F.one_hot(gb, num_experts).float()
    if p <= 0 or num_experts != 2:
        return z
    flip = torch.rand(z.shape[:2], device=z.device) < p
    idx = z.argmax(-1)
    idx = torch.where(flip, 1 - idx, idx)
    return F.one_hot(idx, num_experts).float()


def _noise_p(mode: str) -> float:
    m = re.search(r"_p(\d+)$", mode)
    return int(m.group(1)) / 100.0 if m else 0.0


def _spectral_prior(x, fit_n: int = 4000, seed: int = 0, chunk: int = 128) -> torch.Tensor:
    """数据集级静态谱先验：把逐窗频谱余弦相似度对训练窗取平均，z 标准化、对角置 0。

    只用训练窗（win["train"]），不看验证/测试，避免把评估信息提前喂进掩码。
    这一个矩阵就是 DUET 距离的"数据集平均版"——若它单独就能拿到 plr8 的增益，
    说明那 4~5 点来自"逐窗估计的方差"，而不是来自学习。

    分块累加：真实数据上 `Electricity` 是 321 通道，一次物化 4000 个窗是 2.6 GB，
    再加 rfft 的复数中间态会直接 OOM。分块后峰值只跟 chunk 有关。
    """
    n = len(x)
    idx = (np.arange(n) if n <= fit_n else
           np.sort(np.random.default_rng(seed).choice(n, fit_n, replace=False)))
    C = x.shape[2]
    S = np.zeros((C, C), np.float64)
    cnt = 0
    for i in range(0, len(idx), chunk):
        xb = np.asarray(x[idx[i : i + chunk]], dtype=np.float32)
        a = np.abs(np.fft.rfft(xb, axis=1))                  # [n, F, C]
        a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
        S += np.einsum("nfc,nfd->cd", a, a, dtype=np.float64)
        cnt += len(xb)
    S /= max(cnt, 1)
    off = ~np.eye(len(S), dtype=bool)
    Z = (S - S[off].mean()) / (S[off].std() + 1e-12)
    np.fill_diagonal(Z, 0.0)
    return torch.from_numpy(Z.astype(np.float32))


# ---------------------------------------------------------------- 配置
def build_config(C: int, L: int, H: int, num_experts: int) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        seq_len=L, enc_in=C, dec_in=C, c_out=C, pred_len=H,
        e_layers=1, d_layers=1, d_model=64, d_ff=128, hidden_size=32,
        freq="h", factor=1, n_heads=2, seg_len=6, win_size=2,
        activation="gelu", output_attention=0,
        patch_len=48, stride=24, period_len=4,
        dropout=0.1, fc_dropout=0.1, moving_avg=25,
        num_experts=num_experts, noisy_gating=True, k=1, CI=True,
    )


# ---------------------------------------------------------------- 训练
def train_one(mode: str, cfg, win: dict, epochs: int, batch: int,
              lr: float, seed: int, patience: int, verbose: bool = False,
              use_oracle: bool = False, noise_p: float = 0.0, warmup: int = 0,
              router_ckpt: str | None = None, oracle_key: str = "regime",
              plr_from: str | None = None, loss: str = "mse", val_batch: int = 256,
              lradj: str = "cosine", freeze_mask: bool = False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if use_oracle and oracle_key not in win["train"]:
        raise ValueError(f"数据里没有 `{oracle_key}` 标签，oracle 臂在真实数据上无定义")
    # 损失口径：合成数据一直用 MSE；真实数据允许 --loss mae 对齐 TSLib 的常见设定，
    # 但同一次对比里所有臂必须用同一个口径。
    def _loss_sum(o, t):
        return F.l1_loss(o, t, reduction="sum") if loss == "mae" else F.mse_loss(o, t, reduction="sum")
    # 臂名 -> 掩码模式：oracle 只影响 z 的来源，shuffle 只影响 z 的对齐，均复用 l0 掩码
    # 显式白名单映射。曾经用过 "非 duet 即 l0" 的简写，结果 free 被静默映射成 l0，
    # 密度 0.48 而不是 1.0——一个对照臂被悄悄换掉是最难发现的那类错误。
    if mode == "duet":
        mask_mode = "duet"
    elif mode == "free":
        mask_mode = "free"
    elif mode == "bias" or mode.startswith("bias_"):
        mask_mode = "bias"
    elif mode == "cbias":
        mask_mode = "cbias"
    elif mode.startswith("rsp"):
        # 固定随机稀疏模式对照（rsp42 / rsp50）；rspds = 度保持银行逐样本重采样
        mask_mode = mode
    elif mode in ("hf", "dur", "nop"):
        # 第 6 轮评审：hf = duet p̄ 二值化冻结；dur = DUET 距离 + 秩-指数尾；
        # nop = 零参数谱掩码（A=I 冻结）
        mask_mode = mode
    elif mode.startswith("sfix"):
        # 静态数据集级谱先验（先验不训练，下面从训练窗算好注入）
        mask_mode = "sfix"
    elif mode.startswith("bl"):
        # 静态/逐窗收缩混合臂（bl00..bl100），同样注入数据集级先验
        mask_mode = mode
    elif mode.startswith("plr"):
        # 逐对低秩修正臂（plr1/plr2/plr4 = 秩 1/2/4），参数量 2Cr，不含 z
        mask_mode = mode
    elif mode[:3] in ("coh", "plv"):
        # 相干性掩码臂：coh/plv（原始 p），cohd/plvd（密度对齐 duet），
        # 后缀 64 = Welch 段长 64。见 coblock/coherence_mask.py。
        mask_mode = mode
    elif mode == "dcc":
        mask_mode = "dcc"
    elif mode == "ddcc":
        mask_mode = "ddcc"
    elif mode.split("_")[0] in ("msoft", "mpair", "mlr", "mrat"):
        # L1 距离度量臂。后缀顺序与 DUETL0Model 的剥离顺序一致（先 _shuffle 后 _ss）
        toks = mode.split("_")
        mask_mode = toks[0]
        if "ss" in toks:
            mask_mode += "_ss"
        if "randz" in toks:
            mask_mode += "_randz"
        if "staticz" in toks:
            mask_mode += "_staticz"
        if "shuffle" in toks:
            mask_mode += "_shuffle"
    elif mode.startswith("l0_ss"):
        mask_mode = "l0_ss" + ("_shuffle" if "shuffle" in mode else "")
    elif mode.startswith("l0"):
        mask_mode = "l0" + ("_shuffle" if "shuffle" in mode else "")
    else:
        raise ValueError(f"未知臂名: {mode}")
    model = DUETL0Model(cfg, mask_mode=mask_mode)
    # freeze_mask：把掩码生成器的**全部**参数冻结在初始化值上（A、MLP、任何先验），
    # 只训练编码器/聚类/预测头。这是把探针（probe_ccm_structure）的统计结论变成
    # 因果结论的那一步：若"训练掩码"与"初始化时的随机掩码"精度相同，则 DUET 在
    # 通道耦合上学到的东西对预测没有贡献——不是"看起来差不多"，是"冻结它不掉点"。
    if freeze_mask:
        for _p in model.mask_generator.parameters():
            _p.requires_grad_(False)
        if verbose:
            print(f"    [freeze-mask] 冻结 {count_params(model.mask_generator)} 个掩码参数",
                  flush=True)
    # 训练期 z 抖动臂（如 mpair_ss_j5）：后缀不参与 mask_mode，避免与 _ss/_shuffle 的
    # 剥离顺序纠缠。抖动只在 train 模式生效，评估用干净 z。
    mj = re.search(r"_j(\d+)$", mode)
    if mj:
        model.z_jitter = int(mj.group(1)) / 100.0
    # 迁移臂 plrt：把一个**训练好的** Δ 装进新模型（随后冻结，只训其余部分）。
    # 只搬 U/V/gate 三个张量，不搬任何别的权重——否则就成了"热启动"，不是"换先验"。
    if plr_from:
        _mg = model.mask_generator
        if hasattr(_mg, "U"):
            _sd = torch.load(plr_from, map_location="cpu")
            _mg.U.data.copy_(_sd["U"].to(_mg.U.device))
            _mg.V.data.copy_(_sd["V"].to(_mg.V.device))
            _mg.gate.data.copy_(_sd["gate"].to(_mg.gate.device))
            if verbose:
                print(f"    [plrt] 装入 Δ: |gate|={float(_mg.gate.abs()):.3f} "
                      f"|Δ|_F={float(_mg.pair_delta().norm()):.3f}", flush=True)
    if mode.endswith("_tail"):
        attach_tail_router(model, tail=16)
    if mode.endswith("_hard"):
        model.ss_hard = True
    # 静态先验臂 sfix / 混合臂 bl*：先验从训练窗算出来（不训练），注入后保持冻结
    if mask_mode == "sfix" or mask_mode.startswith("bl"):
        model.mask_generator.set_prior(_spectral_prior(win["train"]["x"], seed=seed))
        # 标量门 gate 在 R3b 里是手选的 5.0（按 plr8 的 |Δ| 量级对齐），没扫过。
        # 真实数据上改用 `sfix_g2` 这样的后缀扫它——先验强度是"静态先验"论断的
        # 一个真实自由度，把它扫清楚比只报一个手选值更站得住。
        mg_gate = re.search(r"_g(\d+(?:\.\d+)?)$", mode)
        if mg_gate:
            model.mask_generator.gate = float(mg_gate.group(1))
        # sfix_perm：安慰剂对照。把先验矩阵的通道标签整体置换（同一个置换作用于
        # 行与列，保持对称与全部数值不变），于是偏置的**幅度分布完全一样**，但
        # 不再对齐真实谱结构。若 sfix_perm 与 sfix 同水平，说明"sfix 赢"不是因
        # 为静态谱结构对，而是因为"给 logit 加一个固定的、零均值的双向偏置"本身
        # 就降低了有效采样噪声——那么这条线就该关掉。
        if mode.endswith("_perm"):
            g = torch.Generator().manual_seed(seed)
            idx = torch.randperm(model.mask_generator.Z.shape[0], generator=g)
            Z = model.mask_generator.Z[idx][:, idx].clone()
            model.mask_generator.set_prior(Z)
        if verbose:
            print(f"    [sfix] 注入静态谱先验 |Z|_mean={float(model.mask_generator.Z.abs().mean()):.3f} "
                  f"gate={model.mask_generator.gate}", flush=True)
    # 固定偏置臂 bias_m2 / bias_p3：把偏置钉死，用来扫"只有密度、没有结构"的曲线
    mb = re.search(r"bias_([mp])(\d+)", mode)
    if mb:
        v = int(mb.group(2)) * (-1 if mb.group(1) == "m" else 1)
        model.mask_generator.b.data.fill_(float(v))
        model.mask_generator.b.requires_grad_(False)
    if mode.endswith("_frozen"):
        # 预热**之后**才冻结（预热需要梯度），见 train_one
        model._freeze_router = True
    model = model.to(dev)
    # 注入外部训练好的路由器（半监督微调过的那种），并冻结：
    # 这样掩码拿到的是 0.95 准确率的 z，而 DUET 侧的一切都是原样的。
    # 冻结是必要的——否则预测损失的梯度会把它拖回自监督解，实验就不再是
    # "同一路由器、只是更准"，而是"又训了一遍"。
    if router_ckpt and model.mech_router is not None:
        sd = torch.load(router_ckpt, map_location=dev)
        model.mech_router.load_state_dict(sd["state_dict"])
        for _p in model.mech_router.parameters():
            _p.requires_grad_(False)
        model._freeze_router = True
        model._frozen_router = True
        model.mech_router.eval()
    # 路由器预热：先用自监督目标把机制识别训到位，再让它条件化掩码。
    # 动因：oracle 臂的 z 从第 0 步就固定，而 ss 臂的 z 在训练中一直在变，
    # 掩码的交互权重追的是一个移动的目标。预热把这个目标先钉住。
    if warmup > 0 and model.mech_router is not None:
        ropt = torch.optim.Adam(model.mech_router.parameters(), lr=1e-2)
        for _ in range(warmup):
            idx = np.random.randint(0, len(win["train"]["x"]), batch)
            xb = torch.from_numpy(win["train"]["x"][idx]).to(dev)
            _, l = model.mech_router(xb)
            ropt.zero_grad(set_to_none=True)
            l.backward()
            ropt.step()
        if getattr(model, "_freeze_router", False):
            model.mech_router.requires_grad_(False)
        if verbose:
            print(f"    [warmup] router 预热 {warmup} 步完成", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # 学习率口径：官方 DUET 脚本用 TFB 的 lradj="type1"（每轮减半），
    # 本实验此前一律用 cosine。两者在 30 轮内差别不大，但复现官方配置时
    # 必须逐项对齐，否则"±2%"的判据会被调度器一个人吃掉。
    if lradj == "type1":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda e: 0.5 ** e)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def batches(split, bs, shuffle):
        x, y = split["x"], split["y"]
        # 真实数据没有机制标签：缺键时给 None，只有 oracle 臂会用到 g
        g = split[oracle_key] if oracle_key in split else None
        n = len(x)
        idx = np.random.permutation(n) if shuffle else np.arange(n)
        for i in range(0, n, bs):
            j = idx[i : i + bs]
            yield (torch.from_numpy(x[j]).to(dev),
                   torch.from_numpy(y[j]).to(dev),
                   None if g is None else torch.from_numpy(g[j]).to(dev))

    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        tot, cnt = 0.0, 0
        for xb, yb, gb in batches(win["train"], batch, True):
            if use_oracle:
                model.oracle_z = _noisy_onehot(gb, cfg.num_experts, noise_p)
            opt.zero_grad(set_to_none=True)
            out, aux = model(xb)
            loss_v = _loss_sum(out, yb) / yb.numel() + 1e-3 * aux
            if model.last_ss_loss is not None and model.last_ss_loss.requires_grad:
                # 机制识别的自监督目标：只塑形路由器参数（z 已与预测损失断开）
                loss_v = loss_v + model.last_ss_loss
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss_v.item() * len(xb); cnt += len(xb)
        sched.step()

        model.eval()
        with torch.no_grad():
            v = 0.0; vn = 0
            for xb, yb, gb in batches(win["val"], val_batch, False):
                if use_oracle:
                    model.oracle_z = _noisy_onehot(gb, cfg.num_experts, noise_p)
                out, _ = model(xb)
                v += _loss_sum(out, yb).item(); vn += yb.numel()
        v /= vn
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f"    ep{ep:3d} train {tot/max(cnt,1):.4f} val {v:.4f} best {best:.4f}")
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best


# ---------------------------------------------------------------- 评估
def _perm_accuracy(pred: np.ndarray, true: np.ndarray, K: int) -> float:
    """门控聚类与真实机制的最优置换匹配准确率（K 小，直接枚举）。"""
    best = 0.0
    for perm in permutations(range(K)):
        mapped = np.array(perm)[pred]
        best = max(best, float((mapped == true).mean()))
    return best


def evaluate(model, win: dict, W: np.ndarray, K_true: int, num_experts: int,
             use_oracle: bool = False, noise_p: float = 0.0, oracle_key: str = "regime",
             inf_mask: np.ndarray | None = None):
    dev = next(model.parameters()).device
    test = win["test"]
    torch.manual_seed(999)  # 掩码采样在 eval 时也有随机性，固定种子保证可比
    se, n = 0.0, 0
    se_ch = np.zeros(len(W))     # 逐通道误差平方和（用于把无关通道的影响切出去）
    per_h = []
    kept_inf, blocked_noise = [], []
    zs, ts, tso = [], [], []
    mask_sum = None; mask_cnt = 0
    # 掩码概率的跨样本统计：N1 要回答"plr8 的增益是不是把掩码去噪了"，
    # 判据是采样前概率 p 的跨样本标准差，而不是采样后的 0/1 密度
    # （后者含伯努利噪声，两臂不可比）。
    p_sum = None; p_sq = None; p_cnt = 0; p_sat = 0
    with torch.no_grad():
        for i in range(0, len(test["x"]), 256):
            xb = torch.from_numpy(test["x"][i : i + 256]).to(dev)
            yb = torch.from_numpy(test["y"][i : i + 256]).to(dev)
            if use_oracle:
                gb = torch.from_numpy(test[oracle_key][i : i + 256]).to(dev)
                model.oracle_z = _noisy_onehot(gb, num_experts, noise_p)
            out, _ = model(xb)
            err = (out - yb) ** 2
            per_h.append(err.mean(dim=(0, 2)).cpu().numpy())
            se += err.sum().item(); n += err.numel()
            se_ch += err.sum(dim=(0, 1)).cpu().numpy()

            m = model.mask_generator.last_mask[:, 0]           # [B, C, C]
            m = (m > 0.5).float().cpu().numpy()
            if hasattr(model.mask_generator, "last_p"):
                pp = model.mask_generator.last_p
                s, q = pp.sum(dim=0), (pp * pp).sum(dim=0)
                p_sum = s if p_sum is None else p_sum + s
                p_sq = q if p_sq is None else p_sq + q
                p_sat += int(((pp < 0.01) | (pp > 0.99)).sum().item())
                p_cnt += int(pp.shape[0])
            zs.append(model.last_z.argmax(-1).cpu().numpy())
            ts.append(test["regime"][i : i + 256])
            tso.append(test[oracle_key][i : i + 256])

            Wp = (W > 0)
            np.fill_diagonal(Wp, False)
            Wn = (~Wp) & (~np.eye(len(W), dtype=bool))
            mask_sum = m.sum(0) if mask_sum is None else mask_sum + m.sum(0)
            mask_cnt += len(m)
            kept_inf.append((m * Wp[None]).sum(axis=(1, 2)) / max(Wp.sum(), 1))
            blocked_noise.append(((1 - m) * Wn[None]).sum(axis=(1, 2)) / max(Wn.sum(), 1))

    z = np.concatenate(zs); t = np.concatenate(ts); to = np.concatenate(tso)
    r = {
        "test_mse": se / n,
        "per_horizon_mse": np.mean(per_h, axis=0).tolist(),
        # 无关通道轴：总 MSE 会被"本来就不可预测"的噪声通道稀释，
        # 判断掩码有没有用要看信息通道那一段。
        "mse_inf": float(se_ch[inf_mask].mean() / (n / len(W))) if inf_mask is not None else float("nan"),
        "mse_noise": (float(se_ch[~inf_mask].mean() / (n / len(W)))
                      if inf_mask is not None and (~inf_mask).any() else float("nan")),
        "kept_informative": float(np.concatenate(kept_inf).mean()),
        "blocked_noise": float(np.concatenate(blocked_noise).mean()),
        "gate_acc": _perm_accuracy(z, t, min(K_true, num_experts)),
        # 相对"注入源"的准确率：oracle_key=fgroup 时衡量主频分组是否被恢复，
        # 与 gate_acc（恒相对 regime）分开记录，两者在 freq_by=regime 时相同。
        "gate_acc_oracle": _perm_accuracy(z, to, min(K_true, num_experts)),
        # 路由退化检测：每个窗口内用了几个专家、各专家总体占比
        "z_unique": float(np.mean([len(np.unique(row)) for row in z])),
        "z_usage": np.bincount(z.ravel(), minlength=num_experts).tolist(),
        "mask_density": float(model.mask_generator.last_mask.mean().item()),
    }
    # 掩码概率的跨样本离散度（只在有 last_p 的臂上可用）
    if p_cnt:
        offd = ~np.eye(len(W), dtype=bool)
        mu = (p_sum / p_cnt).cpu().numpy()
        ex2 = (p_sq / p_cnt).cpu().numpy()
        var = np.clip(ex2 - mu * mu, 0.0, None)
        r["mask_p_mean"] = float(mu[offd].mean())
        r["mask_p_std_across"] = float(np.sqrt(var[offd]).mean())
        r["mask_p_satur"] = float(p_sat / (p_cnt * len(W) * len(W)))
    # 掩码与真实耦合的排序相关（比二值保留率更能反映"是否学到了耦合结构"）
    if mask_sum is not None:
        Mbar = mask_sum / max(mask_cnt, 1)
        off = ~np.eye(len(W), dtype=bool)
        try:
            from scipy.stats import spearmanr
            r["corr_mask_W"] = float(spearmanr(Mbar[off], W[off]).statistic)
        except Exception:
            a, b = Mbar[off], W[off]
            r["corr_mask_W"] = float(np.corrcoef(a.rank if hasattr(a, "rank") else
                                                 np.argsort(np.argsort(a)), b)[0, 1])
    # 交互项学到的参数：判断两臂差异是否只来自 z 的准确度
    mg = model.mask_generator
    if hasattr(mg, "w_sym"):
        r.update({
            "w_sym": [float(v) for v in mg.w_sym.detach().cpu()],
            "w_lin": [float(v) for v in mg.w_lin.detach().cpu()],
            "b": float(mg.b.detach().cpu()),
        })
    if hasattr(mg, "log_extra"):
        r.update(mg.log_extra())
    # 软掩码（L1）没有 0/1 采样，密度需与"值>0.5 的比例"分开记录
    lm = model.mask_generator.last_mask
    r["mask_frac"] = float((lm > 0.5).float().mean().item())
    # 逐机制准确率：错误是否集中于某一机制
    for k in range(min(K_true, num_experts)):
        msk = (t == k)
        if msk.any():
            r[f"acc_r{k}"] = _perm_accuracy(z[msk], t[msk], min(K_true, num_experts))
    return r


# ---------------------------------------------------------------- 主流程
def run_cell(alpha, beta, dwell, seed, modes, epochs, n_train, L, H, C,
             K_true, num_experts, batch, lr, patience, verbose=False, warmup=0,
             router_ckpt=None, router_tail=16, router_scales=None, freq_by="regime",
             noise_frac=0.0, save_ckpt=None, plr_from=None, freq_spread=0.0):
    dcfg = MechDataConfig(T=30000, C=C, K=K_true, L=L, H=H,
                          alpha=alpha, beta=beta, dwell=dwell, seed=seed,
                          freq_by=freq_by, noise_frac=noise_frac,
                          freq_spread=freq_spread)
    t0 = time.time()
    d = generate(dcfg)
    win = make_windows(d["x"], d["regime"], L, H,
                       n_train=n_train, n_val=max(1000, n_train // 4),
                       n_test=2000, seed=seed, fgroup=d["fgroup"])
    cfg = build_config(C, L, H, num_experts)
    cfg.seed = seed          # 固定随机模式臂（rspXX）用它抽种子，保证逐种子模式不同
    cfg.router_tail = router_tail
    cfg.router_scales = router_scales
    if "rspd" in modes:
        # 度保持随机对照（评审第 5 轮 §2.1）：度序列取自 DUET 的期望 p̄（A=I 等价），
        # 边身份按种子随机重连。合成与真实的 `deg_pattern` 接口一致。
        from coblock.deg_null import degree_preserving_pattern, degrees_from_p
        from experiments.probe_graph_vs_spectrum import p_matrix
        Xtr = win["train"]["x"]
        _n = min(200, len(Xtr))
        _idx = np.unique(np.linspace(0, len(Xtr) - 1, _n).astype(int))
        _pb = sum(p_matrix(Xtr[i].T.astype(np.float64)) for i in _idx) / len(_idx)
        np.fill_diagonal(_pb, 0.0)
        _dp = degree_preserving_pattern(degrees_from_p(_pb), seed=seed)
        cfg.deg_pattern = torch.from_numpy(_dp["pattern"])
        if verbose:
            print(f"    [rspd] 密度={_dp['density']:.3f} 边={_dp['n_edges']} "
                  f"连通={_dp['connected']} 期望密度={_pb[~np.eye(C, dtype=bool)].mean():.3f}",
                  flush=True)
    rows = []
    for mode in modes:
        use_oracle = "oracle" in mode and "ss" not in mode
        # 真值 z 的来源：机制标签（oracle）或主频组（foracle）。
        # 两者在 freq_by=regime 的数据上等价（fgroup≡regime），
        # 只有在 freq_by=channel（主频与机制解耦）时才真正分开。
        oracle_key = "fgroup" if "foracle" in mode else "regime"
        nz = _noise_p(mode)
        ck = router_ckpt.format(seed=seed, alpha=alpha, beta=beta) if router_ckpt else None
        model, val = train_one(mode, cfg, win, epochs, batch, lr, seed, patience,
                               verbose, use_oracle, nz, warmup, ck, oracle_key, plr_from)
        # 保存学到的 Δ（U,V,gate），供 plrt 迁移臂使用
        if save_ckpt and mode.startswith("plr") and not mode.startswith("plrd") \
                and mode not in ("plrf", "plrn", "plrt"):
            mg = model.mask_generator
            ck_dir = os.path.join(HERE, save_ckpt)
            os.makedirs(ck_dir, exist_ok=True)
            torch.save({"U": mg.U.detach().cpu(), "V": mg.V.detach().cpu(),
                        "gate": mg.gate.detach().cpu(),
                        "meta": {"seed": seed, "alpha": alpha, "beta": beta, "mode": mode}},
                       os.path.join(ck_dir, f"{mode}_s{seed}_a{alpha}_b{beta}.pt"))
        model.oracle_z = None
        r = evaluate(model, win, d["W"], K_true, num_experts, use_oracle, nz, oracle_key,
                     inf_mask=(~d["noise_ch"]) if d["noise_ch"].any() else None)
        model.oracle_z = None
        r.update(dict(alpha=alpha, beta=beta, gamma=dcfg.gamma(), dwell=dwell,
                      seed=seed, mode=mode, val_mse=val, freq_by=freq_by,
                      noise_frac=noise_frac, freq_spread=freq_spread,
                      n_params=count_params(model),
                      mask_params=count_params(model.mask_generator)))
        rows.append(r)
        print(f"  α={alpha:<4} β={beta:<4} seed={seed} {mode:<5} "
              f"mse={r['test_mse']:.4f} | kept_inf={r['kept_informative']:.2f} "
              f"blk_noise={r['blocked_noise']:.2f} gate_acc={r['gate_acc']:.2f} "
              f"params={r['n_params']} ({time.time()-t0:.0f}s)", flush=True)
    return rows, d["meta"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--beta", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--dwell", type=int, default=192)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--modes", nargs="+", default=["duet", "l0", "free"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--L", type=int, default=96)
    ap.add_argument("--H", type=int, default=12)
    ap.add_argument("--C", type=int, default=24)
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--experts", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--noise-frac", type=float, default=0.0,
                    help="无关通道比例 ρ：这些通道是纯白噪声（无 AR/无振荡/不参与耦合）")
    ap.add_argument("--freq-spread", type=float, nargs="+", default=[0.0],
                    help="谱异质度 H 轴（freq_by=channel 时起作用）：0=全同频，1=铺满区间")
    ap.add_argument("--freq-by", default="regime", choices=["regime", "channel"],
                    help="主频归机制管（默认）还是归通道管（与机制解耦）")
    ap.add_argument("--router-ckpt", default="",
                    help="外部路由器权重路径模板，可含 {seed}/{alpha}/{beta}；仅对 ss 臂生效")
    ap.add_argument("--router-tail", type=int, default=16)
    ap.add_argument("--router-scales", default="",
                    help="多尺度末端窗（逗号分隔），需与 --router-ckpt 训练时一致")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save-ckpt", default="",
                    help="把学到的 Δ（U,V,gate）存到该目录（相对 code/experiments）")
    ap.add_argument("--plr-from", default="",
                    help="迁移臂 plrt：从该 .pt 装入 Δ 并冻结")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="../../results/logs/l0_runs.jsonl")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    if a.quick:
        a.epochs, a.n_train, a.alpha, a.beta, a.seeds = 3, 1200, [0.0, 1.0], [1.0], [1]
        print("[quick] 冒烟模式：3 epoch / 1200 样本")

    out = os.path.join(HERE, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for seed in a.seeds:
          for freq_spread in a.freq_spread:
            for alpha in a.alpha:
                for beta in a.beta:
                    rows, meta = run_cell(alpha, beta, a.dwell, seed, a.modes, a.epochs,
                                          a.n_train, a.L, a.H, a.C, a.K, a.experts,
                                          a.batch, a.lr, a.patience, a.verbose,
                                          a.warmup, a.router_ckpt or None,
                                          a.router_tail,
                                          tuple(int(v) for v in a.router_scales.split(","))
                                          if a.router_scales else None,
                                          a.freq_by, a.noise_frac,
                                          a.save_ckpt or None,
                                          a.plr_from.format(seed=seed, alpha=alpha,
                                                            beta=beta) if a.plr_from else None,
                                          freq_spread)
                    for r in rows:
                        r["meta"] = meta
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
    print(f"\n完成，用时 {(time.time()-t0)/60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
