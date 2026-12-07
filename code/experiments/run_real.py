"""
N4a：真实数据判决实验

问题（只问一句）
----------------
R3b 在合成数据上得到：`sfix`（把 DUET 自己的逐窗谱相似度平均成一张静态配对表，
零可训练参数）就能拿到 `plr8` 的 82% 增益。硬门槛是——

    **`sfix` 在真实数据上必须优于 `duet`，否则合成结论全部降级为"本构造的现象"。**

本脚本就是跑这个门槛：同一份 `train_one`（与合成实验逐字相同），只换数据源。

臂
--
duet   : 官方行为（逐窗频域距离 + 伯努利采样），基线
free   : 全 1 掩码，架构上限（掩码到底在不在丢信息）
sfix   : 数据集级静态谱先验，零参数，不训练
plrd8  : 可学习的静态配对倾斜（确定性掩码，无采样），对照"学习比闭式多买多少"
plr8   : 同上但保留伯努利采样（合成数据上采样是净亏，这里复核）
msoft  : 距离度量软化、不含静态先验，用来分清"软化"与"静态"各占多少

评估口径
--------
标准化空间里的 MSE / MAE，测试段全部滑窗（stride=1，约 2273 个窗），
掩码采样在评估前固定种子（与 `evaluate` 一致），保证同种子跨臂可比。

用法
----
    python run_real.py --dataset ETTh1 --modes duet free sfix plrd8 --seeds 1 2 3
    python run_real.py --dataset Electricity --modes duet free sfix --epochs 20 --batch 64
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from coblock.l0_patch import count_params                      # noqa: E402
from data.tfb_loader import DATASETS, LoadSpec, load           # noqa: E402
from experiments.run_l0_diagnosis import build_config, train_one, _spectral_prior  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(HERE))


def evaluate_real(model, win: dict, split: str = "test", bs: int = 256,
                  seed: int = 999) -> dict:
    """评估：**同时**报标准化空间与原始尺度的 MSE / MAE + 掩码统计。

    为什么要两个口子
    ----------------
    标准化空间的误差是"每个通道权重相同"的，而 TFB / TSLib 报的数是**反标准化之后**
    的，通道按自身量纲加权（ETTh1 的 HUFL 与 OT 方差差一个量级）。两者不可换算，
    所以与论文数字对比只能用 `raw`；臂与臂之间的比较两个口径给同一符号，
    用哪个都不影响结论，但混用会让"0.3986 ≈ 论文 0.398"这种巧合变成假对齐。

    真实数据没有机制真值，所以这里只有预测精度与掩码自身的统计量
    （密度、采样前概率的跨样本离散度），没有任何"门控准确率"类指标。
    """
    dev = next(model.parameters()).device
    torch.manual_seed(seed)
    S = win[split]
    n = len(S["idx"])
    se = sae = 0.0
    se_h = np.zeros(win["meta"]["pred_len"])
    se_c = np.zeros(win["meta"]["channels"])       # 逐通道：度保持对照的诊断量
    # 原始尺度：out_ij = yhat_ij * sd_j + mu_j（loader 的标准化是逐通道仿射）
    mu = np.asarray(win["meta"]["scaler_mean"], np.float32)
    sd = np.asarray(win["meta"]["scaler_std"], np.float32)
    se_r = sae_r = 0.0
    m_sum = None
    p_sum = p_sq = None
    p_cnt = p_sat = 0
    C = win["meta"]["channels"]
    with torch.no_grad():
        for i in range(0, n, bs):
            xb = torch.from_numpy(S["x"][i : i + bs]).to(dev)
            yb = torch.from_numpy(S["y"][i : i + bs]).to(dev)
            out, _ = model(xb)
            err = (out - yb) ** 2
            se += err.sum().item()
            sae += (out - yb).abs().sum().item()
            se_h += err.mean(dim=(0, 2)).cpu().numpy()
            se_c += err.sum(dim=(0, 1)).cpu().numpy()
            o = (out.cpu().numpy() * sd[None, None, :]) + mu[None, None, :]
            t = (yb.cpu().numpy() * sd[None, None, :]) + mu[None, None, :]
            se_r += float(((o - t) ** 2).sum())
            sae_r += float(np.abs(o - t).sum())
            m = (model.mask_generator.last_mask[:, 0] > 0.5).float().cpu().numpy()
            # 必须累加**和**而不是逐批均值：m.mean(0) 已经除过批大小，
            # 后面再除以总窗数会把边数缩小 (n/批数) 倍（实测 ETTh1 边数报成 0.03）。
            m_sum = m.sum(0) if m_sum is None else m_sum + m.sum(0)
            if hasattr(model.mask_generator, "last_p"):
                pp = model.mask_generator.last_p
                s, q = pp.sum(0), (pp * pp).sum(0)
                p_sum = s if p_sum is None else p_sum + s
                p_sq = q if p_sq is None else p_sq + q
                p_sat += int(((pp < 0.01) | (pp > 0.99)).sum().item())
                p_cnt += int(pp.shape[0])
    r = {"test_mse": se / (n * win["meta"]["pred_len"] * C),
         "test_mae": sae / (n * win["meta"]["pred_len"] * C),
         "test_mse_raw": se_r / (n * win["meta"]["pred_len"] * C),
         "test_mae_raw": sae_r / (n * win["meta"]["pred_len"] * C),
         "per_horizon_mse": (se_h / n).tolist(),
         "per_channel_mse": (se_c / (n * win["meta"]["pred_len"])).tolist(),
         "mask_density": float(model.mask_generator.last_mask.mean().item())}
    if p_cnt:
        off = ~np.eye(C, dtype=bool)
        pm = (p_sum / p_cnt).cpu().numpy()          # 注意别覆盖上面的 scaler mean
        ex2 = (p_sq / p_cnt).cpu().numpy()
        var = np.clip(ex2 - pm * pm, 0.0, None)
        r["mask_p_mean"] = float(pm[off].mean())
        r["mask_p_std_across"] = float(np.sqrt(var[off]).mean())
        r["mask_p_satur"] = float(p_sat / (p_cnt * C * C))
    if m_sum is not None:
        Mbar = m_sum / n
        off = ~np.eye(C, dtype=bool)
        r["mask_pair_std"] = float(Mbar[off].std())
        # 有效边数（无向）：评估期内平均保留的边。与 duet 的期望边数
        # ½·Σp̄ 是同一量纲，用于"精确同边数"核对（第 6 轮评审 §2.3）。
        r["mask_edges"] = float(0.5 * Mbar[off].sum())
        if hasattr(model.mask_generator, "Z"):        # sfix：与注入先验的一致性
            Z = model.mask_generator.Z.cpu().numpy()[off]
            if Z.std() > 1e-9:
                r["corr_mask_prior"] = float(np.corrcoef(Mbar[off], Z)[0, 1])
    return r


def _duet_pbar_matrix(win: dict, n_win: int = 300) -> np.ndarray:
    """DUET 掩码在训练窗上的平均概率矩阵 `p̄`（A=I 的 numpy 版）。

    C=321 时单次 ~25 s，而一条命令里密度靶 / 边数靶 / hf 图三处都要同一个
    `p̄`，所以按张量身份缓存，只算一次。
    """
    from experiments.probe_graph_vs_spectrum import p_matrix

    key = (id(win["train"]["x"]), n_win)
    if key in _PBAR_CACHE:
        return _PBAR_CACHE[key]
    n = len(win["train"]["idx"])
    idx = np.unique(np.linspace(0, n - 1, min(n_win, n)).astype(int))
    C = win["train"]["x"].shape[2]
    p_sum = np.zeros((C, C))
    for b in idx:
        p_sum += p_matrix(win["train"]["x"][b].T.astype(np.float64))
    p_bar = p_sum / len(idx)
    np.fill_diagonal(p_bar, 0.0)
    _PBAR_CACHE[key] = p_bar
    return p_bar


def _deg_pattern(win: dict, seed: int, target_edges: int | None = None,
                 degrees: np.ndarray | None = None) -> dict:
    """从 DUET 的期望度序列构造"度保持随机"模式（第 5 轮评审 §2.1）。

    `degrees` 给定时直接用它，不再从 p̄ 推。这一点在 2×2 里是**必须**的：
    度保持对照只有一个正确的靶子——**谱二值图的实际度序列**。
    用 `Σ_j p̄_ij` 取整得到的是"期望度"，与二值化之后的实际度并不是一回事
    （实测 Weather 上两者 sd 分别 2.7 与 1.5），拿它当靶子等于把度分布又放回
    对比里，第 5 轮好不容易剥掉的那个混杂会原路回来。
    """
    from coblock.deg_null import degree_preserving_pattern, degrees_from_p

    p_bar = _duet_pbar_matrix(win)
    d = np.asarray(degrees, dtype=int) if degrees is not None else \
        degrees_from_p(p_bar, target_edges=target_edges)
    r = degree_preserving_pattern(d, seed=seed)
    r["p_bar"] = p_bar
    r["target_edges"] = target_edges
    return r


def _target_edges(win: dict) -> int:
    """DUET 掩码期望边数 = ½·Σ_{i≠j} p̄_ij（无向图的边数）。"""
    return int(round(0.5 * float(_duet_pbar_matrix(win).sum())))


_PBAR_CACHE: dict = {}


def _duet_pbar(win: dict, n_win: int = 300) -> float:
    """`p̄` 的 off-diagonal 均值（密度对齐的靶子）。"""
    pb = _duet_pbar_matrix(win, n_win)
    off = ~np.eye(pb.shape[0], dtype=bool)
    return float(pb[off].mean())


def _duet_pbar_matrix(win: dict, n_win: int = 300) -> np.ndarray:
    """`p̄` 的满矩阵版（hf 二值化要用排序，不只是均值）。"""
    from experiments.probe_graph_vs_spectrum import p_matrix

    n = len(win["train"]["idx"])
    idx = np.unique(np.linspace(0, n - 1, min(n_win, n)).astype(int))
    C = win["train"]["x"].shape[2]
    p_sum = np.zeros((C, C))
    for b in idx:
        p_sum += p_matrix(win["train"]["x"][b].T.astype(np.float64))
    p_bar = p_sum / len(idx)
    np.fill_diagonal(p_bar, 0.0)
    return p_bar


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ETTh1", choices=list(DATASETS))
    ap.add_argument("--modes", nargs="+", default=["duet", "free", "sfix", "plrd8"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--H", type=int, default=96)
    ap.add_argument("--stride-train", type=int, default=1)
    ap.add_argument("--stride-eval", type=int, default=1)
    ap.add_argument("--first-channels", type=int, default=0,
                    help="只用前 K 个通道（0 = 全用）。Electricity(321) 上把成本压到可跑，"
                         "同时保留 C≫21 的性质；确定性截断，便于复现")
    ap.add_argument("--max-train", type=int, default=8000,
                    help="训练窗上限；0 = 全用（复现官方配置时需要）")
    ap.add_argument("--max-eval", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--val-batch", type=int, default=256,
                    help="验证/评估批大小。DUET 掩码的 einsum 中间态是 O(B·C²·K)，"
                         "321 通道时 B=256 要 25 GB，必须调小")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--loss", default="mse", choices=["mse", "mae"])
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--d-ff", type=int, default=512)
    ap.add_argument("--e-layers", type=int, default=1)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--fc-dropout", type=float, default=None,
                    help="预测头 dropout；官方 ETTh1(h96) 为 0.1。缺省跟随 --dropout")
    ap.add_argument("--factor", type=int, default=1,
                    help="FullAttention 的 prob mask 因子；官方脚本为 3")
    ap.add_argument("--freeze-mask", type=int, default=0, choices=[0, 1],
                    help="1 = 掩码生成器全部参数冻结在初始化值（只训其余部分）。"
                         "用于'训练掩码 vs 随机初始化掩码'的因果对照")
    ap.add_argument("--lradj", default="cosine", choices=["cosine", "type1"],
                    help="type1 = TFB 官方（每轮减半）")
    ap.add_argument("--experts", type=int, default=2,
                    help="专家数 M；官方 ETTh1(h96)=2、ETTm1(h96)=4")
    ap.add_argument("--hidden-size", type=int, default=None,
                    help="路由器隐层宽度；官方 ETTm2(h96) 显式给 512，ETTh1 未给")
    ap.add_argument("--k", type=int, default=1,
                    help="门控 top-k；官方 ETTh1(h96)=1、ETTm1(h96)=2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    out = a.out or os.path.join(PROJECT, "results", "logs", f"real_{a.dataset}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    t0 = time.time()
    win = load(LoadSpec(a.dataset, seq_len=a.L, pred_len=a.H,
                        stride_train=a.stride_train, stride_eval=a.stride_eval,
                        max_train=(a.max_train or None), max_eval=(a.max_eval or None),
                        first_channels=(a.first_channels or None)))
    m = win["meta"]
    C = m["channels"]
    print(f"[data] {a.dataset}: C={C} rows={m['rows']} "
          f"windows {m['n_windows']} (建成 {time.time()-t0:.1f}s)", flush=True)

    cfg = build_config(C, a.L, a.H, a.experts)
    cfg.d_model, cfg.d_ff = a.d_model, a.d_ff
    cfg.e_layers, cfg.n_heads = a.e_layers, a.n_heads
    cfg.dropout = a.dropout
    cfg.fc_dropout = a.dropout if a.fc_dropout is None else a.fc_dropout
    cfg.factor = a.factor
    cfg.k = a.k
    cfg.hidden_size = a.hidden_size or max(32, a.d_model // 4)

    # 验证/评估批大小按显存自动封顶：掩码的 einsum 中间态是 B·C²·(L/2+1) 个 float，
    # 321 通道下 B=256 要 ~25 GB（已在真实运行中撞过一次 OOM）。
    vb = a.val_batch
    per_sample = C * C * (a.L // 2 + 1) * 4
    cap = max(8, int(2e9 / max(per_sample, 1)))
    if vb > cap:
        print(f"[batch] val/eval 批从 {vb} 降到 {cap}（C={C}，每样本中间态 {per_sample/1e6:.0f} MB）",
              flush=True)
        vb = cap

    rows = []
    _coh_match = [m for m in a.modes
                  if (m[:3] in ("coh", "plv") and "d" in m[3:]) or m == "dur"]
    if _coh_match:
        # γ²/PLV 天然比幅度谱距离更平坦（共模让多数对看起来相关），必须把密度
        # 对齐到 duet 的 p̄，否则"更密/更稀"会被算进度量头上。
        # dur 只是换了尾形，但同样要显式对齐——这是它作为 coh 的对照臂的前提。
        cfg.coh_target = _duet_pbar(win)
        print(f"[coh] 密度对齐靶 p̄(duet,A=I) = {cfg.coh_target:.3f}（臂 {_coh_match}）",
              flush=True)
    _n_edge = None
    _hf = None
    if "rspd" in a.modes or "rspds" in a.modes or "hf" in a.modes:
        # 三臂共用**同一个**谱二值图作为锚：同边数、同度序列。
        # 只对齐边数（用 ½Σp̄ 取整）会让度分布重新成为混杂——实测 Weather 上
        # 谱图实际度 sd=1.5、p̄ 期望度 sd=2.7，两者不是一回事。
        from coblock.deg_null import spectral_binary_pattern
        _n_edge = _target_edges(win)
        _hf = spectral_binary_pattern(_duet_pbar_matrix(win), _n_edge)
        print(f"[edges] duet 期望边数 = {_n_edge}（C={C}）；谱二值图边={_hf['n_edges']} "
              f"度 mean={_hf['degrees'].mean():.1f} sd={_hf['degrees'].std():.1f} "
              f"连通={_hf['connected']}", flush=True)
    if _hf is not None:
        cfg.hf_pattern = torch.from_numpy(_hf["pattern"])
        _dg = _hf["degrees"].astype(int)
    if "rspd" in a.modes:
        # 度序列 = 谱二值图的实际度（见上），模式按种子重连
        from coblock.deg_null import degree_preserving_pattern
        _dp0 = _deg_pattern(win, a.seeds[0], target_edges=_n_edge, degrees=_dg)
        _off = ~np.eye(C, dtype=bool)
        print(f"[rspd] 用谱图度序列 mean={_dg.mean():.1f} sd={_dg.std():.1f} "
              f"min={_dg.min()} max={_dg.max()} 随机图边={_dp0['n_edges']} "
              f"密度={_dp0['density']:.3f} 与谱图边重叠={_dp0['edge_overlap']:.3f} "
              f"| DUET 期望密度 {_dp0['p_bar'][_off].mean():.3f} "
              f"| 连通 {_dp0['connected']} (retries={_dp0['retries']})", flush=True)
    if "rspds" in a.modes:
        # 度保持银行：同一度序列 32 张图，逐样本随机取一张（隔离"逐窗"效应）
        from coblock.deg_null import degree_bank
        cfg.deg_bank = [torch.from_numpy(p) for p in degree_bank(_dg, seed=7, n=32)]
        _d0 = cfg.deg_bank[0]
        _off0 = ~torch.eye(C, dtype=torch.bool)
        print(f"[rspds] 银行 32 张，边={int(_d0[_off0].sum().item() // 2)} "
              f"度 mean={float((_d0.sum(1) - 1).mean()):.1f} "
              f"sd={float((_d0.sum(1) - 1).std()):.1f}", flush=True)
    for seed in a.seeds:
        cfg.seed = seed
        if "rspd" in a.modes:
            cfg.deg_pattern = torch.from_numpy(
                degree_preserving_pattern(_dg, seed)["pattern"])
        for mode in a.modes:
            t1 = time.time()
            model, val = train_one(mode, cfg, win, a.epochs, a.batch, a.lr, seed,
                                   a.patience, a.verbose, False, 0.0, 0,
                                   None, "regime", None, a.loss, vb, a.lradj,
                                   bool(a.freeze_mask))
            r = evaluate_real(model, win, bs=vb)
            r.update(dict(dataset=a.dataset, seq_len=a.L, pred_len=a.H, channels=C,
                          seed=seed, mode=mode, val_mse=val,
                          n_params=count_params(model),
                          mask_params=count_params(model.mask_generator),
                          train_s=round(time.time() - t1, 1),
                          loss=a.loss, max_train=a.max_train,
                          d_model=a.d_model, lr=a.lr, batch=a.batch, epochs=a.epochs,
                          d_ff=a.d_ff, e_layers=a.e_layers,
                          n_heads=a.n_heads, dropout=a.dropout,
                          freeze_mask=a.freeze_mask,
                          target_edges=_n_edge,
                          deg_stats=(
                              dict(mean=float((cfg.deg_pattern.sum(1) - 1).mean()),
                                   sd=float((cfg.deg_pattern.sum(1) - 1).std()),
                                   min=int((cfg.deg_pattern.sum(1) - 1).min()),
                                   max=int((cfg.deg_pattern.sum(1) - 1).max()))
                              if mode == "rspd" else None),
                          first_channels=a.first_channels or None,
                          fc_dropout=cfg.fc_dropout, factor=a.factor, lradj=a.lradj,
                          experts=a.experts, k=a.k,
                          # patience/epochs 之前没落盘，审计时只能靠脚本注释回忆
                          # （官方 5，本项目 8）。写进来才能逐字段核。
                          patience=a.patience,
                          coh_pbar=(
                              float(model.mask_generator.last_p[
                                  :, ~torch.eye(C, dtype=torch.bool)].mean())
                              if mode[:3] in ("coh", "plv")
                              and getattr(model.mask_generator, "last_p", None) is not None
                              else None),
                          coh_tau=(getattr(model.mask_generator, "last_tau", None)
                                   if mode[:3] in ("coh", "plv") else None),
                          coh_nperseg=(getattr(model.mask_generator, "nperseg", None)
                                       if mode[:3] in ("coh", "plv") else None)))
            rows.append(r)
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  seed={seed} {mode:<6} mse={r['test_mse']:.4f} mae={r['test_mae']:.4f} "
                  f"mse_raw={r['test_mse_raw']:.4f} mae_raw={r['test_mae_raw']:.4f} "
                  f"dens={r['mask_density']:.3f} pstd={r.get('mask_p_std_across', float('nan')):.3f} "
                  f"params={r['n_params']} ({r['train_s']:.0f}s)", flush=True)

    # 汇总（相对 duet）
    base = {r["seed"]: r["test_mse"] for r in rows if r["mode"] == "duet"}
    if base:
        print(f"\n== {a.dataset}  相对 duet（同种子配对）==")
        for mode in a.modes:
            sub = [r for r in rows if r["mode"] == mode and r["seed"] in base]
            if not sub:
                continue
            g = np.array([(r["test_mse"] - base[r["seed"]]) / base[r["seed"]] * 100 for r in sub])
            sd = g.std(ddof=1) if len(g) > 1 else float("nan")
            print(f"  {mode:<6} {g.mean():+6.2f}% ± {sd:4.2f}  "
                  f"[{' '.join(f'{x:+.2f}' for x in g)}]  n={len(g)}")
    print(f"\n落盘：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
