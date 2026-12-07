"""
Step 1b：官方配置下重判 N4a 的硬门槛

为什么必须单独一份脚本
----------------------
N4a 的全部结论是在 `d_model=256 / 30 epochs / MSE` 上得的，`duet` 落在 0.3986。
官方配置（`d_model=512, n_heads=1, dropout=0.5, MAE, 100 epochs, patience=5,
lradj=type1`，逐字取自 DUET 仓库 ETTh1_script/DUET.sh）下 `duet` = 0.3720，
与论文 0.377 差 −1.3%，判据通过。两者差 7%，所以"`sfix` 是否赢 `duet`"这条
硬门槛必须在官方配置下重算一遍——不能把旧配置的相对差直接搬过来。

`analyze_real.py` 按数据集前缀合并所有 `real_*.jsonl`，会把两套配置混进一张表，
所以这里只读显式带 `official` 的文件，并把配置字段打进表头。

统计口径与 N4a 一致：同种子配对差 + 精确符号翻转检验（枚举 2^n）。
"""

from __future__ import annotations

import glob
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
LOGS = os.path.join(PROJECT, "results", "logs")
TABLES = os.path.join(PROJECT, "results", "tables")

# 论文（DUET KDD'25）在**单一 horizon 96** 上报出的绝对 MSE，只用来标复现偏差。
# 目前只有 ETTh1 的数经查证（0.377 / MAE 0.393，见 sota2 汇总页与 TFB 榜单）；
# 其余数据集的 h=96 单独值没取到，就留空——宁可空着，不能用"跨 horizon 平均"
# 冒名单点，那会凭空造出一个 ±10% 的偏差。
PAPER = {"ETTh1": 0.377}


def load(paths: list[str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            out.setdefault(r["dataset"], []).append(r)
    return out


def paired(rows, arm, base):
    b = {r["seed"]: r["test_mse"] for r in rows if r["mode"] == base}
    a = {r["seed"]: r["test_mse"] for r in rows if r["mode"] == arm}
    seeds = sorted(set(a) & set(b))
    return np.array([(a[s] - b[s]) / b[s] * 100 for s in seeds]), seeds


def signflip_p(d):
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(d.mean())
    if n <= 12:
        cnt = sum(1 for s in itertools.product((1, -1), repeat=n)
                  if abs((d * np.array(s)).mean()) >= obs - 1e-12)
        return cnt / 2 ** n
    rng = np.random.default_rng(0)
    cnt = sum(abs((d * rng.choice([-1, 1], n)).mean()) >= obs - 1e-12
              for _ in range(4000))
    return (cnt + 1) / 4001


def fmt(d):
    if len(d) == 0:
        return "—"
    sd = d.std(ddof=1) if len(d) > 1 else float("nan")
    return (f"{d.mean():+.2f} ± {sd:.2f}"
            f"（{int((d > 0).sum())}/{len(d)}，p={signflip_p(d):.3f}）")


def main() -> int:
    paths = sorted(glob.glob(os.path.join(LOGS, "*official*.jsonl")))
    if not paths:
        print("没有 official 日志")
        return 1
    data = load(paths)
    lines = ["# 官方配置下的真实数据判决（Step 1b）", "",
             "差值单位：相对基线 MSE 的百分比，**负号 = 更好**。",
             "单元格：`均值 ± 标准差（同号数/种子数，p）`，p 为精确符号翻转检验。",
             "配置逐字取自 `decisionintelligence/DUET` 的 `scripts/multivariate_forecast/<DS>_script/DUET.sh`（h=96）。",
             ""]
    for name in sorted(data):
        rows = data[name]
        m = rows[0]
        seeds = sorted({r["seed"] for r in rows})
        base = [r["test_mse"] for r in rows if r["mode"] == "duet"]
        b = np.mean(base) if base else float("nan")
        lines += [f"## {name}", "",
                  f"`d_model={m.get('d_model')}`，`n_heads={m.get('n_heads')}`，"
                  f"`dropout={m.get('dropout')}`，`fc_dropout={m.get('fc_dropout')}`，"
                  f"`factor={m.get('factor')}`，`k={m.get('k')}`，`experts={m.get('experts')}`，"
                  f"`loss={m.get('loss')}`，`lradj={m.get('lradj')}`，"
                  f"`epochs={m.get('epochs')}`，`patience` 早停，种子 {seeds}", ""]
        if base:
            if name in PAPER:
                dev = (b - PAPER[name]) / PAPER[name] * 100
                lines += [f"`duet` = **{b:.4f}"
                          f" ± {np.std(base, ddof=1) if len(base) > 1 else 0:.4f}**"
                          f"（论文 {PAPER[name]}，偏差 {dev:+.1f}%）", ""]
            else:
                lines += [f"`duet` = **{b:.4f}"
                          f" ± {np.std(base, ddof=1) if len(base) > 1 else 0:.4f}**"
                          f"（论文 h=96 单点值未取到，不判偏差）", ""]
        lines += ["| 臂 | 绝对 MSE | 相对 duet | 相对 free | 密度 |",
                  "|---|---:|---|---|---:|"]
        arms = [a for a in ("duet", "free", "sfix", "plrd8", "plr8", "msoft")
                if any(r["mode"] == a for r in rows)]
        arms += sorted({r["mode"] for r in rows} - set(arms))
        for a in arms:
            sub = [r for r in rows if r["mode"] == a]
            d1, _ = paired(rows, a, "duet")
            d2, _ = paired(rows, a, "free")
            lines.append(f"| `{a}` | {np.mean([r['test_mse'] for r in sub]):.4f} | "
                         f"{fmt(d1)} | {'—' if a == 'free' else fmt(d2)} | "
                         f"{np.mean([r['mask_density'] for r in sub]):.3f} |")
        lines.append("")
        for arm, base_arm, label in (("sfix", "duet", "sfix 赢 duet（硬门槛）"),
                                     ("plrd8", "duet", "plrd8 赢 duet"),
                                     ("plrd8", "free", "掩码值不值（plrd8 vs free）"),
                                     ("sfix", "free", "sfix vs free")):
            have = {r["mode"] for r in rows}
            if arm in have and base_arm in have:
                d, _ = paired(rows, arm, base_arm)
                lines.append(f"- **{label}**：{fmt(d)}　差值 {np.round(d, 2).tolist()}")
        lines.append("")

    os.makedirs(TABLES, exist_ok=True)
    out = os.path.join(TABLES, "real_official_summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\n落盘：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
