"""配置台账 + 配对审计：同一数据集里的"臂 vs 臂"是不是真的只换了掩码。

两件事，一个脚本
----------------
1. **台账**（评审第 6 轮 §6.1）：数据集 × 官方超参 × 我们实际用的超参 × 偏差。
   官方值逐字取自 `external/DUET/scripts/multivariate_forecast/<DS>_script/DUET.sh`
   的 h=96 那一行（本地留档，见同目录 `README_official_scripts.md`）。
2. **审计**：把每个 (数据集, 臂) 的训练口径打印出来并标出不一致项。

为什么审计比台账更要紧
----------------------
台账是"能不能复现"，审计是"结论成不成立"。第 5 轮的 `rspd` 全部漏传 `--loss`，
于是 `duet` 用 MAE 训练、对照臂用 MSE 训练，**+2.6~4.0 点的 headline 里混了一个
训练口径**。这不是笔误，是"臂间差必须只来自一个变量"这条底线被踩了。
所以本脚本把"损失口径不一致"单列为错误，而不是塞进 caveat。

用法
----
    python -m experiments.audit_pairs            # 打印
    python -m experiments.audit_pairs --write    # 写 results/tables/config_ledger.md
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
PROJECT = os.path.dirname(os.path.dirname(HERE))
LOGS = os.path.join(PROJECT, "results", "logs")
TAB = os.path.join(PROJECT, "results", "tables")

# h=96 官方配置（逐字摘自上游 DUET.sh；None = 脚本未给，按类默认值补齐）
OFFICIAL = {
    "ETTh1": dict(batch=32, d_model=512, d_ff=512, e_layers=1, dropout=0.5,
                  fc_dropout=0.1, experts=2, k=1, lr=5e-4, patience=5, loss="mae"),
    "ETTh2": dict(batch=32, d_model=256, d_ff=512, e_layers=1, dropout=0.15,
                  fc_dropout=None, experts=4, k=2, lr=1e-4, patience=5, loss="mae"),
    "ETTm1": dict(batch=64, d_model=512, d_ff=512, e_layers=1, dropout=0.5,
                  fc_dropout=0.2, experts=4, k=2, lr=5e-4, patience=5, loss="mae"),
    "Weather": dict(batch=32, d_model=256, d_ff=256, e_layers=2, dropout=None,
                    fc_dropout=None, experts=4, k=2, lr=5e-4, patience=5, loss="mae"),
    "Electricity": dict(batch=16, d_model=512, d_ff=1024, e_layers=4, dropout=0.5,
                        fc_dropout=0.0, experts=4, k=2, lr=5e-4, patience=5, loss="mae"),
}
DEFAULT_DROPOUT = 0.2          # ts_benchmark/baselines/duet/duet.py 的类默认值

KEYS = ["loss", "d_model", "d_ff", "e_layers", "dropout", "fc_dropout", "experts",
        "k", "batch", "lr", "epochs", "factor", "lradj", "max_train", "n_heads",
        "freeze_mask"]

# 本项目对 Elec 的降配（C=321 时官方配置单轮 >20 min，6 种子 × 3 臂不可行），
# 明确写进台账，并且**不承担任何方向性结论**。
ELEC_SCALED = dict(batch=32, d_model=512, d_ff=512, e_layers=1, dropout=0.5,
                   fc_dropout=0.1, experts=2, k=1, lr=5e-4, max_train=4000)


def load_all() -> list[dict]:
    rows = []
    for f in sorted(glob.glob(os.path.join(LOGS, "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "test_mse" not in r or "dataset" not in r:
                continue
            r["_file"] = os.path.basename(f)
            rows.append(r)
    return rows


def latest(rows: list[dict], ds: str, arm: str) -> dict | None:
    """本轮（r7）该臂的最后一次运行；优先取带 d_ff（新代码才记）的行。"""
    sub = [r for r in rows if r["dataset"] == ds and r["mode"] == arm
           and str(r.get("_file", "")).startswith("r7_")]
    if not sub:
        return None
    full = [r for r in sub if r.get("d_ff") is not None]
    return (full or sub)[-1]


def t_official() -> list[str]:
    L = ["## 一、官方 h=96 配置（逐字摘自上游脚本）\n",
         "| 数据集 | batch | d_model | d_ff | e_layers | dropout | fc_dropout | experts | k | lr | patience | loss |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for ds, o in OFFICIAL.items():
        d = "默认 0.2" if o["dropout"] is None else f"{o['dropout']}"
        f = ("默认 0.2" if o["fc_dropout"] is None else f"{o['fc_dropout']}")
        L.append(f"| {ds} | {o['batch']} | {o['d_model']} | {o['d_ff']} | {o['e_layers']} | "
                 f"{d} | {f} | {o['experts']} | {o['k']} | {o['lr']:g} | "
                 f"{o['patience']} | {o['loss'].upper()} |")
    L.append("\n`默认 0.2` = 脚本未给该键，取 `ts_benchmark/baselines/duet/duet.py` 的"
             "类默认值（`dropout: 0.2, fc_dropout: 0.2`）。")
    return L


def t_ours(rows: list[dict]) -> list[str]:
    L = ["## 二、本轮（r7）实际用的配置与偏差\n",
         "| 数据集 | batch | d_model | d_ff | e_layers | dropout | fc_dropout | experts | k | lr | loss | 偏差 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for ds in OFFICIAL:
        r = latest(rows, ds, "duet")
        if r is None:
            L.append(f"| {ds} | — | — | — | — | — | — | — | — | — | — | 尚无 r7 结果 |")
            continue
        o = OFFICIAL[ds]
        got = dict(batch=r.get("batch"), d_model=r.get("d_model"), d_ff=r.get("d_ff"),
                   e_layers=r.get("e_layers"), dropout=r.get("dropout"),
                   fc_dropout=r.get("fc_dropout"), experts=r.get("experts"),
                   k=r.get("k"), lr=r.get("lr"), loss=r.get("loss"))
        dev = []
        for k in ("batch", "d_model", "d_ff", "e_layers", "experts", "k", "lr"):
            want = o[k]
            if want is not None and got[k] is not None and \
                    (abs(float(want) - float(got[k])) > 1e-9):
                dev.append(f"{k} {got[k]}（官方 {want}）")
        if got["loss"] != o["loss"]:
            dev.append(f"loss {got['loss']}（官方 {o['loss']}）")
        for k in ("dropout", "fc_dropout"):
            want = o[k] if o[k] is not None else DEFAULT_DROPOUT
            if got[k] is not None and abs(float(want) - float(got[k])) > 1e-9:
                dev.append(f"{k} {got[k]}（官方 {want:g}）")
        L.append(f"| {ds} | {got['batch']} | {got['d_model']} | {got['d_ff']} | "
                 f"{got['e_layers']} | {got['dropout']} | {got['fc_dropout']} | "
                 f"{got['experts']} | {got['k']} | {got['lr']:g} | {got['loss']} | "
                 + ("；".join(dev) if dev else "**无**（仅 patience 8 vs 官方 5）") + " |")
    L.append("\n`patience` 全部实验取 8（官方 5）：这是**所有臂共享**的同一个值，"
             "只影响绝对 MSE 与训练时长，不影响臂间差。")
    L.append("\nElectricity 的官方配置（`e_layers 4`、`d_ff 1024`、`batch 16`）在 C=321 上"
             "单轮 >20 min，6 种子 × 3 臂不可行，因此**降配**为 "
             f"`{ELEC_SCALED}`；Elec 因此不承担任何方向性结论，只作一致性检查。")
    return L


def t_dump(rows: list[dict]) -> list[str]:
    by_ds = collections.defaultdict(list)
    for r in rows:
        by_ds[r["dataset"]].append(r)
    L = ["## 三、全部臂的口径（自动汇总，含历史轮次）\n"]
    for ds in sorted(by_ds):
        g = collections.defaultdict(list)
        for r in by_ds[ds]:
            g[tuple(r.get(k) for k in KEYS)].append(r)
        L.append(f"\n### {ds}\n")
        L.append("| " + " | ".join(KEYS) + " | 臂（n，msē） |")
        L.append("|" + "---|" * (len(KEYS) + 1))
        for sig in sorted(g, key=lambda s: (str(s[0]), str(s[1]))):
            sub = g[sig]
            arms = collections.Counter(r["mode"] for r in sub)
            mse = sum(r["test_mse"] for r in sub) / len(sub)
            L.append("| " + " | ".join(str(x) for x in sig) + " | " +
                     "，".join(f"{m}×{c}" for m, c in sorted(arms.items())) +
                     f"（{len(sub)}，{mse:.4f}） |")
        dl = {r["loss"] for r in by_ds[ds] if r["mode"] == "duet"}
        ol = {r["loss"] for r in by_ds[ds] if r["mode"] != "duet"}
        if len(dl | ol) > 1:
            L.append(f"\n> ⚠️ **{ds}：训练损失口径不一致** —— duet {sorted(dl)}，"
                     f"其他臂 {sorted(ol)}。跨口径的臂间差不可作为掩码效应发表。")
    return L


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    rows = load_all()
    if a.dataset:
        rows = [r for r in rows if r["dataset"] == a.dataset]

    lines = ["# 配置台账（自动生成，勿手改）\n",
             "由 `code/experiments/audit_pairs.py --write` 从 `results/logs/*.jsonl` "
             "与上游脚本汇总。**所有结果表都应引用本表。**\n"]
    lines += t_official()
    lines += ["", ""] + t_ours(rows)
    lines += ["", ""] + t_dump(rows)

    txt = "\n".join(lines) + "\n"
    for ln in lines[:40]:
        print(ln)
    print(f"...（共 {len(lines)} 行）")

    if a.write:
        os.makedirs(TAB, exist_ok=True)
        p = os.path.join(TAB, "config_ledger.md")
        with open(p, "w", encoding="utf-8") as f:
            f.write(txt)
        print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
