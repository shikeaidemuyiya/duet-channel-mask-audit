"""第 7 轮汇总：把"口径修对之后"的 headline、2×2、零参数等价、尾形控制一次算清。

为什么这个脚本要存在，而不是直接改表
------------------------------------
第 5 轮的 `rspd_verdict.md` 里 headline 是 +2.80/+2.61/+4.05，而那一批 `rspd`
是用 `--loss` 缺省（mse）跑的、`duet` 基线是官方 mae。差值的分母没错，分子混了
一个训练口径。审计脚本 `audit_pairs.py` 把这件事挖出来之后，唯一诚实的做法是
**重跑并重算**，而不是在旧表上加一行 caveat。所以旧表保留、新表另立，
所有数字从这个脚本重新生成，每个单元格都能追到具体的 jsonl 与种子。

四张表
------
r7_headline.md  duet vs rspd（mae、精确同边数、同配置）——headline 的重算
r7_2x2.md       duet / duet-hf / rspd / rspd*s 的四格与三个差
r7_noparam.md   零参数谱掩码 vs duet，TOST ±0.4%
r7_dur.md       coh 对照 dur（只差距离，尾形与密度都对齐）

用法
----
    python -m experiments.analyze_r7
"""
from __future__ import annotations

import json
import os
import sys
import math
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
PROJECT = os.path.dirname(os.path.dirname(HERE))
LOGS = os.path.join(PROJECT, "results", "logs")
TAB = os.path.join(PROJECT, "results", "tables")

FILES = {
    "ETTh1": "r7_ETTh1.jsonl",
    "ETTm1": "r7_ETTm1.jsonl",
    "Weather": "r7_Weather.jsonl",
    "Electricity": "r7_Elec321.jsonl",
    "ETTh2": "r7_ETTh2.jsonl",
}
DUR = {"ETTh1": "r7_dur_ETTh1.jsonl", "ETTm1": "r7_dur_ETTm1.jsonl",
       "Weather": "r7_dur_Weather.jsonl"}
COH = {"ETTm1": "coh_ETTm1.jsonl", "Weather": "coh_Weather.jsonl"}


def load(name: str) -> list[dict]:
    p = os.path.join(LOGS, name)
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "test_mse" in r:
                out.append(r)
    return out


def seeds_of(rows, arm: str) -> dict[int, float]:
    """同臂同种子取最后一次（重跑覆盖旧的）。"""
    d = {}
    for r in rows:
        if r["mode"] == arm:
            d[r["seed"]] = r["test_mse"]
    return d


# `free`（无掩码，即把稀疏性整个拿掉）是本轮 r7 脚本里**没跑**的第五个锚点：
# 它已经在官方配置下跑过（见 results/logs/*dfree*、*free_*），重跑一遍要 30 个
# GPU-小时换不来新信息。但"能不能直接借旧日志"取决于口径是否真的同配置，
# 所以这里按 (loss, epochs, d_model, batch, channels) 逐字段比对 duet 那一行，
# 只要有一项不同就不采用——不做"差不多就行"的匹配。
_CFGKEYS = ("loss", "epochs", "d_model", "batch", "channels", "d_ff", "e_layers",
            "experts", "k", "lr", "first_channels", "max_train",
            # dropout 两兄弟必须比——第 6 轮的 coh_Weather 恰好就栽在 fc_dropout 0.1 vs 0.2，
            # 而旧版 _CFGKEYS 里没有它们，于是"同配置"判定为真。
            "dropout", "fc_dropout", "n_heads", "seq_len", "pred_len")


def _cfgmatch(a: dict, b: dict) -> tuple[bool, int]:
    """逐字段比对，但**跳过双方任一侧缺失的字段**（早期日志没有 d_ff/e_layers）。

    返回（是否匹配, 实际比过的字段数）——比过的字段数要 ≥6 才算"同配置"，
    否则两个都缺字段的旧日志会凭 3 个公共字段互认。
    """
    n = 0
    for k in _CFGKEYS:
        va, vb = a.get(k), b.get(k)
        if va is None or vb is None:
            continue
        if va != vb:
            return False, n
        n += 1
    return n >= 6, n


_FREE_POOL: list[tuple[str, dict]] | None = None


def _free_pool() -> list[tuple[str, dict]]:
    global _FREE_POOL
    if _FREE_POOL is None:
        _FREE_POOL = []
        for f in sorted(os.listdir(LOGS)):
            if f.endswith(".jsonl"):
                _FREE_POOL.extend((f, r) for r in load(f) if r.get("mode") == "free")
    return _FREE_POOL


def free_diff(r: dict, ref: dict) -> str:
    """第一处口径差异的说明（空串 = 同配置）。"""
    for k in _CFGKEYS:
        va, vb = r.get(k), ref.get(k)
        if va is None or vb is None:
            continue
        if va != vb:
            return f"{k} {va} vs {vb}"
    return ""


def free_of(ds: str, ref: dict) -> tuple[dict[int, float], str, int, str]:
    """从历史日志里取与 `ref`（同数据集 duet 行）逐字段同配置的 `free` 臂。

    返回（seeds→mse, 来源文件名, 比过的字段数, 若无一匹配时最接近那批的差异说明）。
    """
    if not ref:
        return {}, "", 0, ""
    out: dict[int, float] = {}
    src: set[str] = set()
    nk = 0
    bad = ""
    for f, r in _free_pool():
        if r.get("dataset") != ds:
            continue
        ok, n = _cfgmatch(r, ref)
        if not ok:
            bad = bad or free_diff(r, ref)
            continue
        out[r["seed"]] = r["test_mse"]
        src.add(f)
        nk = max(nk, n)
    return out, "+".join(sorted(src)), nk, bad


def info_of(rows, arm: str) -> dict:
    """臂的辅助量（密度、边数）——取同臂均值。"""
    sub = [r for r in rows if r["mode"] == arm]
    if not sub:
        return {}
    o = {}
    for k in ("mask_density", "mask_p_mean", "mask_edges", "target_edges",
              "test_mae", "n_params", "mask_params"):
        v = [r[k] for r in sub if r.get(k) is not None]
        if v:
            o[k] = float(np.mean(v))
    # 有效边数一律从 mask_density 反解：density = (2E + C)/C²，
    # 因为 `mask_edges` 在早期行里有一处"逐批均值再除总窗数"的旧 bug（已修）。
    if "mask_density" in o and sub and sub[0].get("channels"):
        C = int(sub[0]["channels"])
        o["edges_from_density"] = (o["mask_density"] * C * C - C) / 2.0
    return o


def sign_p(pos: int, n: int) -> float:
    """双边精确符号检验：2·P(K≥pos)，截到 1。"""
    if n == 0:
        return float("nan")
    k = max(pos, n - pos)
    tail = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return float(min(2 * tail, 1.0))


def paired(base: dict, arm: dict) -> tuple[np.ndarray, np.ndarray]:
    s = sorted(set(base) & set(arm))
    g = np.array([(arm[k] - base[k]) / base[k] * 100 for k in s])
    b = np.array([arm[k] for k in s])
    return g, b


def cell(g: np.ndarray) -> str:
    n = len(g)
    sd = g.std(ddof=1) if n > 1 else float("nan")
    pos = int((g > 0).sum())
    return f"{g.mean():+.2f} ± {sd:.2f}（{pos}/{n}，p={sign_p(pos, n):.3f}）"


def mde(g: np.ndarray, power: float = 0.8) -> float:
    """最小可检测效应（配对 t，双侧 α=0.05，power=0.8）：δ = (t_{1-α/2} + t_{power})·sd/√n。

    这是审稿人问「你说没差别，那你能看出多大的差别」时必须有的数字。
    没有它，`p>0.05` 只是"没测出来"，不是"没有"。
    """
    n = len(g)
    if n < 2:
        return float("nan")
    sd = g.std(ddof=1)
    try:
        return float((t_ppf(0.975, n - 1) + t_ppf(power, n - 1)) * sd / np.sqrt(n))
    except Exception:
        return float((1.96 + 0.84) * sd / np.sqrt(n))


def _betacf(a: float, b: float, x: float) -> float:
    """正则化不完全贝塔的连分式（Numerical Recipes 版）。无 scipy 时的自力更生。"""
    MAXIT, EPS, FPMIN = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
        c = 1.0 + aa / c
        c = c if abs(c) > FPMIN else FPMIN
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
        c = 1.0 + aa / c
        c = c if abs(c) > FPMIN else FPMIN
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lb + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_sf(t: float, df: float) -> float:
    """P(T > t)，t ≥ 0，Student-t。"""
    return 0.5 * _betai(df / 2.0, 0.5, df / (df + t * t))


def t_sf_signed(t: float, df: float) -> float:
    """P(T > t)，t 可为负（用对称性）。"""
    return t_sf(t, df) if t >= 0 else 1.0 - t_sf(-t, df)


def t_ppf(p: float, df: float) -> float:
    """t 分位数（0.5<p<1），二分求解。"""
    lo, hi = 0.0, 200.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_sf(mid, df) > 1.0 - p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def t_tost(x: np.ndarray, margin: float) -> tuple[float, float]:
    """TOST：H0 为 |μ| ≥ margin。返回 (90% CI 半宽, p)。

    无 scipy 时用自实现的 t 分布，避免"判据算不出来就写 nan"。
    """
    n = len(x)
    if n < 2:
        return float("nan"), float("nan")
    se = x.std(ddof=1) / np.sqrt(n)
    if se <= 1e-15:
        return 0.0, 0.0
    m = x.mean()
    df = n - 1
    p1 = t_sf_signed((m + margin) / se, df)              # H0: μ ≤ −δ
    p2 = 1.0 - t_sf_signed((m - margin) / se, df)        # H0: μ ≥ +δ
    q = t_ppf(0.95, df) * se
    return float(q), float(max(p1, p2))


# ---------------------------------------------------------------- 表 1
def t_headline() -> list[str]:
    L = ["# headline 重算：口径修对之后（mae、精确同边数、duet 与 rspd 同配置同种子）\n",
         "配对量 `(rspd − duet)/duet×100`，**正 = duet 更好**。",
         "与第 5 轮旧表唯一的差别是 `rspd` 改用官方 `loss=mae` 并精确同边数——"
         "旧表里 `rspd` 走的是缺省 mse（见 `config_ledger.md`）。\n",
         "| 数据集 | 种子 | duet | rspd | 配对差 % | sd | 正号 | 符号 p | MDE(80%) | 边数(duet期望/两臂实际) | 密度 duet/rspd |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    rows = []
    for ds, f in FILES.items():
        rr = load(f)
        du, rs = seeds_of(rr, "duet"), seeds_of(rr, "rspd")
        if not du or not rs:
            continue
        g, b = paired(du, rs)
        iu, ir = info_of(rr, "duet"), info_of(rr, "rspd")
        e = (f"{iu.get('target_edges', float('nan')):.0f} / "
             f"{iu.get('edges_from_density', float('nan')):.1f}:"
             f"{ir.get('edges_from_density', float('nan')):.1f}")
        d = (f"{iu.get('mask_density', float('nan')):.3f}/"
             f"{ir.get('mask_density', float('nan')):.3f}")
        L.append(f"| {ds} | {len(g)} | {np.mean(list(du.values())):.4f} | "
                 f"{np.mean(list(rs.values())):.4f} | **{cell(g)}** | {mde(g):.2f} | {e} | {d} |")
        rows.append((ds, g.mean()))
    L.append("")
    if rows:
        nn = sum(1 for _, m in rows if m > 0)
        L.append(f"五个数据集里 {nn}/{len(rows)} 个 duet 更好；"
                 "旧表（mse 训练）给出的 +2.80/+2.61/+4.05 需与本表逐项对照。")
    return L


# ---------------------------------------------------------------- 表 2
def t_2x2() -> list[str]:
    L = ["# 2×2：把 duet−rspd 拆成「边身份」与「逐窗自适应」（评审第 6 轮 §2.1）\n",
         "四格：边（谱 / 随机）× 时间（固定 / 逐窗）。全部**硬二值**、**精确同边数**，",
         "所以软硬与密度两个混杂同时被消掉。配对量相对 `duet`，正 = duet 更好。\n",
         "| 数据集 | `free`（无掩码锚点） | duet | `duet-hf`（谱×固定） | `rspd`（随机×固定） | `rspd*s`（随机×逐窗） |",
         "|---|---:|---:|---:|---:|---:|"]
    L2 = ["\n## 三个差各自回答什么\n",
          "- `duet − duet-hf` = 软掩码 + 逐窗自适应的总效应；",
          "- `duet-hf − rspd` = **纯边身份**（硬 vs 硬、固定 vs 固定）；",
          "- `rspd*s − rspd` = **逐窗重采样本身**（同一个度序列、同一批边、只重抽）。\n",
          "| 数据集 | duet−duet-hf | duet-hf−rspd | rspd*s−rspd |",
          "|---|---:|---:|---:|"]
    SRCS: list[str] = []
    for ds, f in FILES.items():
        rr = load(f)
        du = seeds_of(rr, "duet")
        hf = seeds_of(rr, "hf")
        rs = seeds_of(rr, "rspd")
        rss = seeds_of(rr, "rspds")
        if not (du and hf and rs and rss):
            continue
        gh, _ = paired(du, hf)
        gr, _ = paired(du, rs)
        gs, _ = paired(du, rss)
        _ref = next((r for r in rr if r["mode"] == "duet"), None)
        fr, fsrc, fnk, _fbad = free_of(ds, _ref)
        cf = "—"
        if fr:
            g_fr, _ = paired(du, fr)          # 正 = duet 更好 = 稀疏有用
            cf = f"{np.mean(list(fr.values())):.4f}（{cell(g_fr)}）"
            SRCS.append(f"- {ds}：`{fsrc}`，n={len(fr)}，"
                        f"与 duet 逐字段比过 {fnk} 项")
        L.append(f"| {ds} | {cf} | {np.mean(list(du.values())):.4f} | "
                 f"{np.mean(list(hf.values())):.4f}（{gh.mean():+.2f}） | "
                 f"{np.mean(list(rs.values())):.4f}（{gr.mean():+.2f}） | "
                 f"{np.mean(list(rss.values())):.4f}（{gs.mean():+.2f}） |")
        s = sorted(set(du) & set(hf) & set(rs) & set(rss))
        d_edge = np.array([(rs[k] - hf[k]) / hf[k] * 100 for k in s])      # 正 = 谱边更好
        d_win = np.array([(rs[k] - rss[k]) / rs[k] * 100 for k in s])      # 正 = 逐窗更好
        L2.append(f"| {ds} | {cell(gh)} | **{cell(d_edge)}** | {cell(d_win)} |")
    L2.append("\n读法：`duet-hf − rspd` 若稳定为正，价值在**边身份**（模块真的在聚类）；"
              "若它塌到 0 而 `rspd*s − rspd` 为正，价值在**逐窗自适应**——"
              "两句话对论文的定位完全不同。")
    if SRCS:
        L2.append("\n`free` 臂来源（逐字段核对口径；Weather/ETTh2 的旧日志 `fc_dropout` 是 0.1、"
                  "与官方 0.2 不符，已本轮重跑）：")
        L2.extend(SRCS)
    return L + L2


# ---------------------------------------------------------------- 表 3
def t_noparam() -> list[str]:
    L = ["# 零参数谱掩码：`A=I` 冻结 vs `duet`（评审第 6 轮 §4.1）\n",
         "`nop`：`A = I`、掩码全部参数冻结、`p = 0.99·d_min,i/d_ij`，"
         "其余（逐窗计算、伯努利采样、一个密度超参）全部保留。",
         "判据：TOST 等价边界 **±0.4%**（配对差，相对 duet）。\n",
         "| 数据集 | 种子 | duet | nop | 配对差 % | sd | 90% CI 半宽 | TOST p | 判定 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    npass = ntot = 0
    for ds, f in FILES.items():
        rr = load(f)
        du, np_ = seeds_of(rr, "duet"), seeds_of(rr, "nop")
        if not (du and np_):
            continue
        g, _ = paired(du, np_)
        q, p = t_tost(g, 0.4)
        ok = (p < 0.05) if np.isfinite(p) else (abs(g.mean()) + q < 0.4)
        ntot += 1
        npass += int(ok)
        L.append(f"| {ds} | {len(g)} | {np.mean(list(du.values())):.4f} | "
                 f"{np.mean(list(np_.values())):.4f} | {g.mean():+.2f} | "
                 f"{g.std(ddof=1) if len(g) > 1 else float('nan'):.2f} | "
                 f"{q:.2f} | {p:.3f} | {'等价' if ok else '不等价'} |")
    L.append("")
    L.append(f"**{npass}/{ntot} 个数据集在 ±0.4% 内等价。** "
             "按评审的 Gate：4/5 过 ⟹ 升级为「可替换模块」；否则纯解剖。")
    L.append("\n写法边界：只声明 **CCM 无学习参数**，不声明整个模型无参数"
             "（掩码仍逐窗计算，仍有一个密度超参）。")
    return L


# ---------------------------------------------------------------- 表 4
def t_dur() -> list[str]:
    L = ["# 尾形控制：`dur` 让 `coh vs duet` 只差距离（评审第 6 轮 §2.2）\n",
         "`coh` 相对 `duet` 同时换了**距离**与**尾形**（`d_min/d` → `exp(−(rank−1)/τ)`），",
         "所以「相干读得到耦合却不涨点」会被一句「你换了两个变量」打掉。",
         "`dur` = **DUET 的距离** + rank-指数尾 + 密度对齐，于是 `coh(d) vs dur` 只差距离。\n",
         "全部相对同一批 `r7` 的 `duet`（同配置同种子），配对量正 = duet 更好。\n",
         "| 数据集 | `cohd` | `plvd` | `dur` | `rspd`（随机边参照） |",
         "|---|---:|---:|---:|---:|"]
    for ds, f in COH.items():
        rr = load(f)
        _r7 = load(FILES[ds])
        du = seeds_of(_r7, "duet")
        ref = next((r for r in _r7 if r["mode"] == "duet"), None)
        cd, pd_ = seeds_of(rr, "cohd"), seeds_of(rr, "plvd")
        dr = seeds_of(load(DUR[ds]), "dur") if ds in DUR else {}
        rs = seeds_of(_r7, "rspd")

        def col(a, arm: str):
            if not a:
                return "—"
            # 口径核对：coh 那批是更早跑的，Weather 上 fc_dropout 写成 0.1（官方 0.2）。
            # 不核就比，等于把 dropout 差算到掩码头上——本轮已经栽过一次（`--loss`）。
            bad = [r for r in rr if r["mode"] == arm and not _cfgmatch(r, ref)[0]]
            if bad and len(bad) >= len(a):
                got = bad[0].get("fc_dropout")
                return f"—（口径不符：fc_dropout {got} vs 官方 {ref.get('fc_dropout')}）"
            g, _ = paired(du, a)
            return f"{cell(g)}"
        L.append(f"| {ds} | {col(cd, 'cohd')} | {col(pd_, 'plvd')} | {col(dr, 'dur')} | "
                 f"{col(rs, 'rspd')} |")
    L.append("\n判读：`coh` 若与 `dur` 同水平，则「耦合估计精度不是瓶颈」"
              "这句话成立且不再是三变量结论；若 `dur` 更差，说明那点差来自尾形/密度而非距离。")
    return L


# ---------------------------------------------------------------- 表 5
def t_free() -> list[str]:
    L = ["# 稀疏性本身值不值钱：`free`（把掩码整个拿掉）vs `duet`\n",
         "这是一条独立于「边身份」的基线：如果 `free` 与 `duet` 等价，"
         "那么后面所有关于「哪张图更好」的讨论都失去前提——不是图选得对不对，"
         "而是这个模块在官方配置下根本没有作用。",
         "配对量 `(free − duet)/duet×100`，**正 = 掩码有用**（free 误差更大）。\n",
         "| 数据集 | 种子 | duet | free | 掩码增益 % | sd | 正号 | 符号 p | MDE(80%) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ds, f in FILES.items():
        rr = load(f)
        du = seeds_of(rr, "duet")
        ref = next((r for r in rr if r["mode"] == "duet"), None)
        fr, fsrc, fnk, fbad = free_of(ds, ref)
        if du and not fr and fbad:
            L.append(f"| {ds} | — | {np.mean(list(du.values())):.4f} | — | "
                     f"—（口径不符：{fbad}） | — |")
            continue
        if not (du and fr):
            continue
        s = sorted(set(du) & set(fr))
        if not s:
            continue
        g = np.array([(fr[k] - du[k]) / du[k] * 100 for k in s])     # 正 = free 更差 = 掩码有用
        # 旧版这里把「均值 ± sd（正号，p）」整块塞进一个单元、只再跟一个 mde，
        # 于是 9 列的表头永远对不上 6 列的行。拆开写。
        pos = int((g > 0).sum())
        L.append(f"| {ds} | {len(g)} | {np.mean([du[k] for k in s]):.4f} | "
                 f"{np.mean([fr[k] for k in s]):.4f} | "
                 f"**{g.mean():+.2f}** | {g.std(ddof=1):.2f} | {pos}/{len(g)} | "
                 f"{sign_p(pos, len(g)):.3f} | {mde(g):.2f} |")
    L.append("\n判读：若多数数据集的配对差落在 ±0.3% 内，则「DUET 的 CCM 在官方"
             "配置下对预测无可测贡献」成立，论文的主语必须从「哪种图更好」"
             "改成「这个模块在什么条件下才起作用」。")
    return L


# ---------------------------------------------------------------- 表 6
# 臂 → 时间域性质。硬编码是有意的：这属于**实验设计**而非数据，写在代码里
# 才能被审稿人逐条核对。`fixed` = 整个训练/测试用同一张（或同一组学到就不变的）
# 图；`window` = 逐窗（甚至逐样本）重算或重抽。
ARM_KIND = {
    # 冻结 / 固定图
    "hf": "fixed", "rspd": "fixed", "rsp20": "fixed", "rsp37": "fixed",
    "rsp43": "fixed", "rsp55": "fixed", "msoft": "fixed",
    # 逐窗重算或重抽
    "duet": "window", "rspds": "window", "rsp37s": "window", "rsp43s": "window",
    "sfix": "window", "nop": "window", "coh": "window", "cohd": "window",
    "plv": "window", "plvd": "window",
    # 无掩码
    "free": "none",
}


def t_allarms(ds: str = "ETTm1") -> list[str]:
    """同配置（官方 loss/epochs/宽度）下的**全部**掩码臂，按「是否逐窗」分组。

    这张表回答的是 2×2 之外的一个问题：既然 `rspd` 是冻结图里最差的一张，
    "逐窗更好"会不会只是挑了个坏参照？把所有冻结图并列出来就能看出，
    正号不是某一张图的运气。
    """
    # 参照先从 r7 文件取（该文件的口径已在 §一 审计过），再回扫全库。
    ref = next((r for r in load(FILES[ds]) if r["mode"] == "duet"), None)
    if ref is None:
        return []
    rows: dict[str, dict[int, dict]] = {}
    srcs: dict[str, set[str]] = {}
    for f in sorted(os.listdir(LOGS)):
        if not f.endswith(".jsonl"):
            continue
        for r in load(f):
            if r.get("dataset") != ds or not _cfgmatch(r, ref)[0]:
                continue
            rows.setdefault(r["mode"], {})[r["seed"]] = r
            srcs.setdefault(r["mode"], set()).add(f)
    if ref is None:
        return []
    du = {s: v["test_mse"] for s, v in rows.get("duet", {}).items()
          if _cfgmatch(v, ref)[0]}
    L = [f"# {ds}：同配置下的全部掩码臂，按「是否逐窗」分组（自动生成）\n",
         f"参照 = `duet` 官方配置（loss={ref['loss']}、epochs={ref['epochs']}、"
         f"d_model={ref['d_model']}、batch={ref['batch']}），{len(du)} 个种子。",
         "配对量 `(臂 − duet)/duet×100`，正 = 比 duet 差。\n",
         "| 臂 | 时间域 | 种子 | 臂均值 | Δ% | 逐种子 | 来源 |",
         "|---|---|---:|---:|---:|---|---|"]
    order = {"window": 0, "fixed": 1, "none": 2}
    items = []
    for m, per_seed in rows.items():
        if m == "duet" or m not in ARM_KIND:
            continue
        keep = {s: v for s, v in per_seed.items()
                if _cfgmatch(v, ref)[0] and s in du}
        if not keep:
            continue
        items.append((order[ARM_KIND[m]], m, keep))
    for _, m, keep in sorted(items):
        s = sorted(keep)
        d = [(keep[k]["test_mse"] - du[k]) / du[k] * 100 for k in s]
        L.append(f"| `{m}` | {ARM_KIND[m]} | {len(s)} | "
                 f"{np.mean([keep[k]['test_mse'] for k in s]):.4f} | "
                 f"**{np.mean(d):+.2f}** | "
                 f"{''.join(f'{x:+.1f} ' for x in d)}| {', '.join(sorted(srcs[m]))} |")
    L.append("")
    L.append("`window` 组的共同点：每个窗口（或每个样本）重新抽/重新算一张图，"
             "所以**没有任何通道会被永久切断**；`fixed` 组把同一张偏斜度数的图"
             "用到底。两组的唯一系统性差别就是这一点。")
    return L


def main() -> int:
    os.makedirs(TAB, exist_ok=True)
    for name, fn in (("r7_headline", t_headline), ("r7_2x2", t_2x2),
                     ("r7_noparam", t_noparam), ("r7_dur", t_dur),
                     ("r7_free", t_free), ("r7_allarms", t_allarms),
                     ("r7_allarms_ETTh1", lambda: t_allarms("ETTh1"))):
        txt = "\n".join(fn()) + "\n"
        p = os.path.join(TAB, name + ".md")
        with open(p, "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"== {name} ==")
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
