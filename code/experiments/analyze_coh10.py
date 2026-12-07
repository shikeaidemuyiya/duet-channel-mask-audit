"""第 10 轮：`cohd` 的跨数据集复制检验。

要回答的唯一问题
----------------
N8 里 ETTm1 的 `cohd` 是 +0.64%（3/3，sd 0.11，配对 t p=0.010，MDE 0.35），
全库唯一"效应超过 MDE"的格子。一个数据集的一格不能当结论，本批把它复制到
ETTh1 / ETTh2 / Weather。判读规则事先定死，避免事后解释：

  - 四个数据集符号一致、且合并效应 95% CI 不跨 0  ⟹ 「同密度（实为同**名义**密度，见
    第 8 轮 §2.2）下，谱距离排序优于相干度排序」可以写，且这是**对 DUET 有利**的结论
    （它的排序不是随便排的）；
  - 符号不一致，或合并 CI 跨 0                  ⟹ ETTm1 那格是种子巧合，整条撤回，
    正文只保留 `nop` 的等价与 `free` 的不可分辨。

为什么表里必须有 rspd 列
------------------------
`rspd` 是"密度完全一样、边随机换"。如果 `cohd`（密度一样、按相干度排）与
`rspd`（密度一样、随机排）落在同一位置，那说明**排序不承载信息，只有密度承载**；
如果 `cohd` 明显好于 `rspd` 且同时差于 duet，说明排序有信息但谱距离这个排序更好。
这两种情形对论文的写法完全不同，所以必须并排看，不能只报 `cohd − duet`。

    python -m experiments.analyze_coh10
"""
from __future__ import annotations

import collections
import json
import os

import numpy as np

from experiments.analyze_meta import dl
from experiments.analyze_r7 import mde, sign_p

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOGS = os.path.join(ROOT, "results", "logs")
TAB = os.path.join(ROOT, "results", "tables")

# 只认本批日志。原先打算把 Weather 的 s1-3 从 r8 接过来，核对后发现**环境已经变了**
# （同种子同配置下 duet 的 mask_density 与 val_mse 都不一致，ETTh2 s1 差 2.3%），
# 跨批次不仅绝对值不可比，连"同一种子"都不再是同一次训练。所以 r8 的 Weather 三条
# 全部丢弃，Weather 用 s4-9 六对配对。ETTm1 在第二波里同环境重跑。
FILES = {
    "ETTh1": ["r10_coh_ETTh1", "r10b_ETTh1"],
    "ETTh2": ["r10_coh_ETTh2", "r10b_ETTh2"],
    "Weather": ["r10_coh_Weather"],
    "ETTm1": ["r10b_ETTm1", "r10b_ETTm1a", "r10b_ETTm1b", "r10b_ETTm1c"],
}
ORDER = ["ETTh1", "ETTh2", "ETTm1", "Weather"]
FP = ("loss", "fc_dropout", "dropout", "patience", "epochs", "d_model", "d_ff",
      "e_layers", "experts", "k", "batch", "lr")
# 只在 ETTm1 上验证过的效应，复制时允许的宽松度：同号即可，不比大小
ARMS = ["coh", "cohd"]


def load(names: list[str]) -> list[dict]:
    """合并多份日志，按 (mode, seed) 去重。

    去重是必需的：ETTm1 中途被杀进程后拆成两个并行任务续跑，先跑的那份可能留下
    与续跑重复的 (mode, seed)。重复计数会让 n 翻倍、把 MDE 压低一半。
    """
    out: list[dict] = []
    seen: set[tuple] = set()
    for n in names:
        p = os.path.join(LOGS, f"{n}.jsonl")
        if not os.path.exists(p):
            continue
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            k = (r["mode"], r["seed"])
            if k in seen:
                continue
            seen.add(k)
            out.append(r)
    return out


def seeds_of(rows: list[dict], mode: str) -> dict[int, float]:
    return {r["seed"]: r["test_mse"] for r in rows if r["mode"] == mode}


def edges_of(rows: list[dict], mode: str) -> float:
    """评估期平均保留的无向边数 `½·Σ_{i≠j} M̄`（duet 与 cohd 同量纲）。"""
    v = [r["mask_edges"] for r in rows
         if r["mode"] == mode and r.get("mask_edges") is not None]
    return float(np.mean(v)) if v else float("nan")


def r7_dup(ds: str) -> dict[int, float]:
    p = os.path.join(LOGS, f"r7_{ds}.jsonl")
    if not os.path.exists(p):
        return {}
    return seeds_of([json.loads(l) for l in open(p, encoding="utf-8")], "duet")


def inbatch_rspd(ds: str) -> dict[int, float]:
    """同批 `rspd`（度保持随机、边数精确等于 duet 实际边数、图冻结）。

    原先想直接借 r7 的，被 §4 的环境复核否掉了：r7 是另一个 torch 构建，
    同种子 duet 的 mask_density 都对不上，借过来的"随机锚"会同时带进环境差。

    走 `FILES[ds]` 而不是写死一个文件名：ETTm1 中途被杀进程后拆成 a/b 两个
    并行任务续跑，`rspd` 会散在多份日志里，只认一个文件会漏种子。
    """
    return seeds_of(load(FILES[ds]), "rspd")


def fingerprint(rows: list[dict]) -> list[str]:
    bad = []
    for k in FP:
        v = {r.get(k) for r in rows}
        if len(v) > 1:
            bad.append(f"{k}={sorted(map(str, v))}")
        elif v == {None}:
            bad.append(f"{k}(缺失)")
    return bad


def main() -> int:
    L = ["# 第 10 轮：`cohd` 跨数据集复制检验\n",
         "配对量 `(臂 − duet)/duet×100`，同一份日志内同种子配对，正 = 比 duet 差。\n"]
    pooled: list[dict] = []

    # ---------- 0. 口径指纹 ----------
    L += ["## 0. 口径指纹（不一致的行没有可比性）\n",
          "`p̄` 分臂给：`coh` 用固定阈值，`cohd` 按 duet 实际边数标定，"
          "两者混在一列会被读成\"同一个靶\"。实际密度是掩码真正落下去的非零比例。\n",
          "| 数据集 | 日志 | run | 基准 duet | p̄ (coh / cohd) | 实际密度 (duet / coh / cohd) | 不一致字段 |",
          "|---|---|---:|---:|---|---|---|"]
    cache: dict[str, list[dict]] = {}
    for ds in ORDER:
        rows = load(FILES[ds])
        cache[ds] = rows
        if not rows:
            L.append(f"| {ds} | — | 0 | | | | **日志缺失** |")
            continue
        base = seeds_of(rows, "duet")
        pbar = {}
        for m in ("coh", "cohd"):
            v = sorted({r.get("coh_pbar") for r in rows
                        if r["mode"] == m and r.get("coh_pbar")})
            if v:
                pbar[m] = "/".join(f"{x:.3f}" for x in v)
        dens = {}
        for m in ("duet", "coh", "cohd"):
            v = [r.get("mask_density", np.nan) for r in rows if r["mode"] == m]
            if v:
                dens[m] = f"{np.mean(v):.3f}"
        bad = fingerprint(rows)
        L.append(f"| {ds} | {', '.join(FILES[ds])} | {len(rows)} | "
                 f"{np.mean(list(base.values())):.4f} (n={len(base)}) | "
                 f"{pbar.get('coh', '—')} / {pbar.get('cohd', '—')} | "
                 f"{dens.get('duet', '—')} / {dens.get('coh', '—')} / {dens.get('cohd', '—')} | "
                 f"{'、'.join(bad) if bad else '无'} |")
    L.append("")

    # ---------- 1. 主表 ----------
    L += ["## 1. 每个数据集：相干度臂 vs 同批 duet\n",
          "`实际密度` 是掩码落地的非零比例（单批），`判读` 只区分「效应是否超过本数据集的 MDE」，"
          "不代表效应大小——ETTh1 的 MDE 只有 0.09，所以 −0.13 也算「超 MDE」，但它仍是百分位量级的移动。\n",
          "| 数据集 | 臂 | n | 实际密度 | 臂 mse | Δ% | sd | 正号 | 符号 p | 配对 t p | MDE(80%) | 判读 |",
          "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|"]
    for ds in ORDER:
        rows = cache[ds]
        if not rows:
            continue
        base = seeds_of(rows, "duet")
        for arm in ARMS:
            a = seeds_of(rows, arm)
            s = sorted(set(base) & set(a))
            if len(s) < 2:
                L.append(f"| {ds} | `{arm}` | {len(s)} | | | | | | | | | 种子不足 |")
                continue
            g = np.array([(a[k] - base[k]) / base[k] * 100 for k in s])
            n_pos = int((g > 0).sum())
            p = t_tost_2s(g)
            gg = mde(g)
            dens = np.mean([r.get("mask_density", np.nan) for r in rows
                            if r["mode"] == arm and r["seed"] in s])
            verdict = "—"
            if abs(g.mean()) > gg:
                verdict = "**超 MDE**"
            elif abs(g.mean()) < gg / 2:
                verdict = "远小于 MDE"
            L.append(f"| {ds} | `{arm}` | {len(s)} | {dens:.3f} | "
                     f"{np.mean([a[k] for k in s]):.4f} | **{g.mean():+.2f}** | "
                     f"{g.std(ddof=1):.2f} | {n_pos}/{len(g)} | {sign_p(n_pos, len(g)):.3f} | "
                     f"{p:.3f} | {gg:.2f} | {verdict} |")
            if arm == "cohd":
                pooled.append(dict(dataset=ds, mean=float(g.mean()),
                                   sd=float(g.std(ddof=1)), n=len(g),
                                   se=float(g.std(ddof=1) / np.sqrt(len(g))),
                                   g=g.tolist()))
        L.append(f"| {ds} | `duet` | {len(base)} | — | {np.mean(list(base.values())):.4f} | "
                 f"— | — | — | — | — | — | 基线 |")
    L.append("")

    # ---------- 2. 合并 ----------
    L += ["## 2. `cohd` 的四数据集合并（DerSimonian–Laird）\n"]
    if len(pooled) >= 2:
        r = dl(pooled)
        same = all(x["mean"] > 0 for x in pooled) or all(x["mean"] < 0 for x in pooled)
        L += ["| 数据集 | n | Δ% | sd | se | 权重 |", "|---|---:|---:|---:|---:|---:|"]
        for x in pooled:
            L.append(f"| {x['dataset']} | {x['n']} | {x['mean']:+.2f} | {x['sd']:.2f} | "
                     f"{x['se']:.2f} | {1 / (x['se'] ** 2 + r['tau2']):.2f} |")
        L += ["",
              f"**pooled μ = {r['mu']:+.2f}%　95% CI [{r['lo']:+.2f}, {r['hi']:+.2f}]**；"
              f"固定效应 {r['mu_fe']:+.2f}%（±{1.96 * r['se_fe']:.2f}）；"
              f"τ² = {r['tau2']:.3f}，I² = {r['I2']:.0f}%，Q = {r['Q']:.2f}（df={r['df']}）。",
              "",
              f"- {len(pooled)} 个数据集符号{'**一致**' if same else '**不一致**'}；"
              f"合并 CI {'不跨 0' if (r['lo'] > 0 or r['hi'] < 0) else '跨 0'}。",
              f"- 事先判据（同号且 CI 不跨 0）：**{'成立' if (same and (r['lo'] > 0 or r['hi'] < 0)) else '不成立'}**。"]
        if not same:
            L.append("- 符号不一致 ⟹ 按预设规则，ETTm1 那一格不能当作可复制的现象，"
                     "正文只能把它当成单数据集观察报出，不能写成结论。")
    else:
        L.append("可合并的数据集不足 2 个。")
    L.append("")

    # ---------- 3. 排序 vs 只有密度 ----------
    L += ["## 3. 排序承载信息吗：`cohd`（同名义密度、相干度排序）对 `rspd`（同名义密度、随机换边）\n",
          "两臂的**名义**密度都钉在 duet 的 `p̄` 上，唯一差别是**边怎么选**。"
          "注意「同名义密度」不等于「同实际密度」——采样器是 `q(p)<p`，而 `rspd` 的确定性图"
          "不经过这一步（见 §3 末的实测边数）。`rspd` 是本轮同环境重跑的（见 §4），不是从 r7 借的。\n",
          "| 数据集 | duet | cohd（相干度排序） | rspd（随机排序） | cohd−rspd | 实际边数 duet/cohd/rspd |",
          "|---|---:|---:|---:|---|---|"]
    for ds in ORDER:
        rows = cache[ds]
        if not rows:
            continue
        base = seeds_of(rows, "duet")
        a = seeds_of(rows, "cohd")
        r = inbatch_rspd(ds)
        s = sorted(set(base) & set(a) & set(r))
        if len(s) < 2:
            why = "本批未跑 `rspd`" if not r else "种子不重叠（仍在跑）"
            L.append(f"| {ds} | | | | {why} | |")
            continue
        g = np.array([(a[k] - r[k]) / r[k] * 100 for k in s])
        gb = np.array([(a[k] - base[k]) / base[k] * 100 for k in s])
        d = g.mean()
        e = "/".join(f"{edges_of(rows, m):.1f}" for m in ("duet", "cohd"))
        er = float(np.mean([x.get("mask_edges", np.nan) for x in
                            load(FILES[ds]) if x["mode"] == "rspd"
                            and x.get("mask_edges") is not None]))
        L.append(f"| {ds} | {np.mean([base[k] for k in s]):.4f} | "
                 f"{np.mean([a[k] for k in s]):.4f} | {np.mean([r[k] for k in s]):.4f} | "
                 f"**{d:+.2f}**（sd {g.std(ddof=1):.2f}, MDE {mde(g):.2f}；"
                 f"`cohd−duet` {gb.mean():+.2f}） | {e}/{er:.1f} |")
    L += ["",
          "读法：`cohd−rspd` 显著为负 ⟹ 相干度排序比随机排序好（排序有信息）；"
          "≈0 ⟹ 在 MDE 内测不出边选择的差别；为正 ⟹ 相干度排序比随机还差。",
          "",
          "**\"同密度\"只在名义 `p̄` 的意义上成立，实际密度并不相等**（评审第 8 轮 §2.2："
          "三处失配分别是 +25% / +66% / +3%，不能称「同密度对照」）。两件事：",
          "",
          "1. **采样器不是恒等映射**（`probe_mask_density`，表 `mask_density_check.md`）："
          "`bernoulli_gumbel_rsample` 把 `[logit p, −logit p]` 送进 `gumbel_softmax`，"
          "等价于把 logit 翻倍，真实连边概率是 `q(p)=p²/(p²+(1−p)²)`。"
          "标量网格上逐点吻合到 ±0.004，逐数据集 `q̄` 与采样均值吻合到 0.0003。"
          "所以 `½Σp̄` 天然高估实际边数 8–17%。",
          "2. **训练还会再压低一次密度**：对齐靶 `p̄` 是**未训练**窗口上估的，"
          "而 duet 训练后 A 变了。ETTh2 上未训练实测 7.55 条边、训练后记录只剩 5.43 条。"
          "于是 `cohd`（走同一采样器、对齐未训练 `p̄`）与 `rspd`（确定性图、按名义边数造）"
          "在训练后都比 duet 更密：ETTh1 +3%/+25%，ETTh2 **+35%/+66%**，"
          "ETTm1 则几乎相同（6.8 → 6.3/7.0）。也就是说三个数据集的密度失配程度差很多，"
          "而三个数据集上 `cohd−rspd` 都在 MDE 内（+0.02/+0.06/+0.43），"
          "这一致性本身才是可用的信息。",
          "",
          "> 因此 `cohd−rspd≈0` 不能被读成\"密度是唯一载体\"。它与 `nop` 的结论合起来只支持一件事："
          "**在这个区间里，边长什么样、密 30% 还是稀 30%、A 是不是 I，都测不出 ≥1% 的差别。**", ""]

    # ---------- 4. 环境复核 ----------
    L += ["## 4. 环境复核：本批 duet 与 r7 duet 不再同值\n",
          "原计划直接借 r7 的 `rspd` 与 duet 基线，先做了一次复核，结果是否定的：\n",
          "| 数据集 | 重叠种子 | r10 duet | r7 duet | 最大相对差 % | r10 mask_density |",
          "|---|---:|---:|---:|---:|---|"]
    for ds in ("ETTh1", "ETTh2"):
        rows = cache[ds]
        if not rows:
            continue
        a = seeds_of(rows, "duet")
        b = r7_dup(ds)
        s = sorted(set(a) & set(b))
        if len(s) < 2:
            L.append(f"| {ds} | {len(s)} | | | 无重叠 | |")
            continue
        dmax = max(abs((a[k] - b[k]) / b[k] * 100) for k in s)
        d10 = np.mean([r.get("mask_density", np.nan) for r in rows
                       if r["mode"] == "duet" and r["seed"] in s])
        L.append(f"| {ds} | {len(s)} | {np.mean([a[k] for k in s]):.5f} | "
                 f"{np.mean([b[k] for k in s]):.5f} | {dmax:.4f} | {d10:.4f} |")
    L += ["",
          "同种子同配置下 duet 都对不上，说明**这是两个 torch 构建，不是同一次训练的重复**"
          "（`train_s` 也从 100 s 变成 140 s）。后果有两条，都要写进论文的方法节：",
          "",
          "1. **跨批次的绝对值一律不可比**。r7 / r8 建的表只能读「批内配对差」，"
          "不能把某一批的臂与另一批的 duet 相减——那会同时减进环境差。"
          "本报告 §3 因此重跑了 `rspd`。",
          "2. **批内配对差仍然有效**。差值是同一环境、同一进程内两个臂的相对量，"
          "环境差在配对里被消掉。这也是全库所有表的正确读法。",
          "",
          "> 顺带说明：这条复核原本不在计划里，是「借 rspd」这个动作逼出来的。"
          "它比这批的任何数字都重要——如果不查，§3 会把 2.3% 的环境差当成排序的效应。", ""]

    os.makedirs(TAB, exist_ok=True)
    out = os.path.join(TAB, "coh10_cross.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n落盘：{out}")
    return 0


def t_tost_2s(g: np.ndarray) -> float:
    """配对差偏离 0 的**双侧** p。

    注意 `t_sf_signed` 返回的是 P(T>t)，t 为负时它给的是 0.998 这种"几乎为 1"，
    直接当 p 会把 −5.3 的 t 说成"极不显著"。双侧要取 2·min(s, 1−s)。
    """
    from experiments.analyze_r7 import t_sf_signed
    n = len(g)
    if n < 2:
        return float("nan")
    t = g.mean() / (g.std(ddof=1) / np.sqrt(n))
    s = t_sf_signed(t, n - 1)
    return float(2.0 * min(s, 1.0 - s))


if __name__ == "__main__":
    raise SystemExit(main())
