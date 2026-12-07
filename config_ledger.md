# 配置台账（自动生成，勿手改）

由 `code/experiments/audit_pairs.py --write` 从 `results/logs/*.jsonl` 与上游脚本汇总。**所有结果表都应引用本表。**

## 一、官方 h=96 配置（逐字摘自上游脚本）

| 数据集 | batch | d_model | d_ff | e_layers | dropout | fc_dropout | experts | k | lr | patience | loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ETTh1 | 32 | 512 | 512 | 1 | 0.5 | 0.1 | 2 | 1 | 0.0005 | 5 | MAE |
| ETTh2 | 32 | 256 | 512 | 1 | 0.15 | 默认 0.2 | 4 | 2 | 0.0001 | 5 | MAE |
| ETTm1 | 64 | 512 | 512 | 1 | 0.5 | 0.2 | 4 | 2 | 0.0005 | 5 | MAE |
| Weather | 32 | 256 | 256 | 2 | 默认 0.2 | 默认 0.2 | 4 | 2 | 0.0005 | 5 | MAE |
| Electricity | 16 | 512 | 1024 | 4 | 0.5 | 0.0 | 4 | 2 | 0.0005 | 5 | MAE |

`默认 0.2` = 脚本未给该键，取 `ts_benchmark/baselines/duet/duet.py` 的类默认值（`dropout: 0.2, fc_dropout: 0.2`）。


## 二、本轮（r7）实际用的配置与偏差

| 数据集 | batch | d_model | d_ff | e_layers | dropout | fc_dropout | experts | k | lr | loss | 偏差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| ETTh1 | 32 | 512 | 512 | 1 | 0.5 | 0.1 | 2 | 1 | 0.0005 | mae | **无**（仅 patience 8 vs 官方 5） |
| ETTh2 | 32 | 256 | 512 | 1 | 0.15 | 0.2 | 4 | 2 | 0.0001 | mae | **无**（仅 patience 8 vs 官方 5） |
| ETTm1 | 64 | 512 | 512 | 1 | 0.5 | 0.2 | 4 | 2 | 0.0005 | mae | **无**（仅 patience 8 vs 官方 5） |
| Weather | 32 | 256 | 256 | 2 | 0.2 | 0.2 | 4 | 2 | 0.0005 | mae | **无**（仅 patience 8 vs 官方 5） |
| Electricity | — | — | — | — | — | — | — | — | — | — | 尚无 r7 结果 |

`patience` 全部实验取 8（官方 5）：这是**所有臂共享**的同一个值，只影响绝对 MSE 与训练时长，不影响臂间差。

Electricity 的官方配置（`e_layers 4`、`d_ff 1024`、`batch 16`）在 C=321 上单轮 >20 min，6 种子 × 3 臂不可行，因此**降配**为 `{'batch': 32, 'd_model': 512, 'd_ff': 512, 'e_layers': 1, 'dropout': 0.5, 'fc_dropout': 0.1, 'experts': 2, 'k': 1, 'lr': 0.0005, 'max_train': 4000}`；Elec 因此不承担任何方向性结论，只作一致性检查。


## 三、全部臂的口径（自动汇总，含历史轮次）


### ETTh1

| loss | d_model | d_ff | e_layers | dropout | fc_dropout | experts | k | batch | lr | epochs | factor | lradj | max_train | n_heads | freeze_mask | 臂（n，msē） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mae | 512 | None | None | 0.5 | 0.1 | 2 | 1 | 32 | 0.0005 | 100 | 3 | type1 | 0 | 1 | 1 | duet×6（6，0.3720） |
| mae | 512 | None | None | 0.5 | 0.1 | 2 | 1 | 32 | 0.0005 | 100 | 3 | type1 | 0 | 1 | None | duet×3，msoft×6，rsp34×6，rsp34s×6，sfix×3，sfix_perm×6（30，0.3717） |
| mae | 512 | 512 | 1 | 0.5 | 0.1 | 2 | 1 | 32 | 0.0005 | 100 | 3 | type1 | 0 | 1 | 0 | duet×6，dur×3，hf×6，nop×6，rspd×6，rspds×6（33，0.3717） |
| mae | 512 | None | None | 0.5 | 0.1 | None | None | 32 | 0.0005 | 100 | 3 | type1 | 0 | 1 | None | duet×3，free×3，plrd8×3，sfix×3（12，0.3719） |
| mae | 64 | 128 | 1 | 0.2 | 0.2 | 2 | 1 | 32 | 0.0005 | 1 | 3 | type1 | 200 | 4 | 0 | dur×1，hf×1，nop×1，rspds×1（4，0.5755） |
| mse | 256 | None | None | None | None | None | None | 32 | 0.0005 | 30 | None | None | 8000 | None | None | bl00×3，bl25×3，bl50×3，bl75×3，duet×6，free×3，msoft×3，plr8×3，plrd8×6，sfix×6（39，0.3997） |
| mse | 256 | None | None | None | None | None | None | 32 | 0.0005 | 2 | None | None | 512 | None | None | duet×1，free×1，plrd8×1，sfix×1（4，0.4300） |
| mse | 512 | None | None | 0.5 | 0.1 | 2 | 1 | 32 | 0.0005 | 100 | 3 | type1 | 0 | 1 | 0 | rspd×6（6，0.3824） |

> ⚠️ **ETTh1：训练损失口径不一致** —— duet ['mae', 'mse']，其他臂 ['mae', 'mse']。跨口径的臂间差不可作为掩码效应发表。

### ETTh2

| loss | d_model | d_ff | e_layers | dropout | fc_dropout | experts | k | batch | lr | epochs | factor | lradj | max_train | n_heads | freeze_mask | 臂（n，msē） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mae | 256 | None | None | 0.15 | 0.1 | 4 | 2 | 32 | 0.0001 | 100 | 3 | type1 | 0 | 1 | None | duet×9，free×9，plrd8×9，rsp30×6，sfix×6，sfix_perm×6（45，0.3280） |
| mae | 256 | 512 | 1 | 0.15 | 0.2 | 4 | 2 | 32 | 0.0001 | 100 | 3 | type1 | 0 | 1 | 0 | duet×3，free×3，nop×3（9，0.3239） |
| mse | 256 | None | None | 0.2 | 0.2 | None | None | 32 | 0.0005 | 30 | 1 | cosine | 8000 | 4 | None | duet×3，free×3（6，0.3344） |
| mse | 256 | None | None | 0.15 | 0.1 | 2 | 1 | 32 | 0.0005 | 100 | 3 | type1 | 0 | 1 | 0 | rspd×6（6，0.3315） |

> ⚠️ **ETTh2：训练损失口径不一致** —— duet ['mae', 'mse']，其他臂 ['mae', 'mse']。跨口径的臂间差不可作为掩码效应发表。

### ETTm1

| loss | d_model | d_ff | e_layers | dropout | fc_dropout | experts | k | batch | lr | epochs | factor | lradj | max_train | n_heads | freeze_mask | 臂（n，msē） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mae | 512 | None | None | 0.5 | 0.2 | 4 | 2 | 64 | 0.0005 | 100 | 3 | type1 | 0 | 1 | 0 | coh×3，cohd×3，plv×3，plvd×3，rsp20×6，rsp37×3，rsp43×3，rsp43s×3，rsp55×3（30，0.2961） |
| mae | 512 | None | None | 0.5 | 0.2 | 4 | 2 | 64 | 0.0005 | 100 | 3 | type1 | 0 | 1 | None | duet×7，free×7，msoft×6，rsp20×3，rsp37×6，rsp37s×7，rsp55×3，sfix×6（45，0.2971） |
| mae | 512 | None | None | 0.5 | 0.2 | 4 | 2 | 64 | 0.0005 | 100 | 3 | type1 | 0 | 1 | 1 | duet×6（6，0.2967） |
| mae | 512 | 512 | 1 | 0.5 | 0.2 | 4 | 2 | 64 | 0.0005 | 100 | 3 | type1 | 0 | 1 | 0 | duet×6，dur×3，hf×6，nop×6，rspd×6，rspds×6（33，0.2964） |
| mse | 256 | None | None | None | None | None | None | 32 | 0.0005 | 30 | None | None | 8000 | None | None | duet×6，free×6，plrd8×6，sfix×6（24，0.3035） |
| mse | 512 | None | None | 0.5 | 0.2 | 4 | 2 | 64 | 0.0005 | 100 | 3 | type1 | 0 | 1 | 0 | free×6，rsp20×6，rsp37×6，rsp55×6，rspd×6（30，0.3053） |

> ⚠️ **ETTm1：训练损失口径不一致** —— duet ['mae', 'mse']，其他臂 ['mae', 'mse']。跨口径的臂间差不可作为掩码效应发表。

### ETTm2

| loss | d_model | d_ff | e_layers | dropout | fc_dropout | experts | k | batch | lr | epochs | factor | lradj | max_train | n_heads | freeze_mask | 臂（n，msē） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mae | 512 | None | None | 0.1 | 0.1 | 4 | 2 | 128 | 0.0005 | 100 | 3 | type1 | 0 | 1 | None | duet×9，free×9，sfix×6（24，0.1793） |
| mse | 256 | None | None | 0.2 | 0.2 | None | None | 32 | 0.0005 | 30 | 1 | cosine | 8000 | 4 | None | duet×3，free×3（6，0.1813） |

> ⚠️ **ETTm2：训练损失口径不一致** —— duet ['mae', 'mse']，其他臂 ['mae', 'mse']。跨口径的臂间差不可作为掩码效应发表。

### Electricity

| loss | d_model | d_ff | e_layers | dropout | fc_dropout | experts | k | batch | lr | epochs | factor | lradj | max_train | n_heads | freeze_mask | 臂（n，msē） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mae | 512 | None | None | 0.5 | 0.1 | 2 | 1 | 32 | 0.0005 | 100 | 3 | type1 | 4000 | 1 | 0 | duet×6，free×6，rsp13×3，rsp30×3，rsp34×3（21，0.1678） |
| mse | 256 | None | None | None | None | None | None | 16 | 0.0005 | 20 | None | None | 5000 | None | None | duet×1，free×1（2，0.1542） |
| mse | 256 | None | None | None | None | None | None | 16 | 0.0005 | 1 | None | None | 256 | None | None | duet×1，sfix×1（2，0.2520） |
| mse | 512 | None | None | 0.5 | 0.1 | 2 | 1 | 32 | 0.0005 | 100 | 3 | type1 | 4000 | 1 | 0 | duet×3，rspd×6（9，0.1447） |

> ⚠️ **Electricity：训练损失口径不一致** —— duet ['mae', 'mse']，其他臂 ['mae', 'mse']。跨口径的臂间差不可作为掩码效应发表。

### Weather

| loss | d_model | d_ff | e_layers | dropout | fc_dropout | experts | k | batch | lr | epochs | factor | lradj | max_train | n_heads | freeze_mask | 臂（n，msē） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mae | 256 | None | None | 0.2 | 0.1 | 4 | 2 | 32 | 0.0005 | 100 | 3 | type1 | 0 | 1 | 0 | coh×3，cohd×3，plv×3，plvd×3，rsp15×3，rsp15s×3，rsp20×3（21，0.1519） |
| mae | 256 | None | None | 0.2 | 0.1 | 4 | 2 | 32 | 0.0005 | 100 | 3 | type1 | 0 | 1 | None | duet×6，free×6，rsp17×6，sfix×6（24，0.1523） |
| mae | 256 | 256 | 2 | 0.2 | 0.2 | 4 | 2 | 32 | 0.0005 | 100 | 3 | type1 | 0 | 1 | 0 | duet×3，dur×3，free×3，hf×3，nop×3，rspd×3，rspds×3（21，0.1544） |
| mae | 256 | None | None | 0.2 | 0.1 | 4 | 2 | 32 | 0.0005 | 3 | 3 | type1 | 1500 | 1 | 0 | coh×1，cohd×1，plv×1，plvd×1，rsp20×1（5，0.1691） |
| mse | 256 | None | None | None | None | None | None | 32 | 0.0005 | 30 | None | None | 8000 | None | None | duet×3，free×3，msoft×3，plr8×3，plrd8×3，sfix×3（18，0.1533） |
| mse | 256 | None | None | 0.2 | 0.1 | 4 | 2 | 32 | 0.0005 | 100 | 3 | type1 | 0 | 1 | 0 | rspd×6（6，0.1574） |

> ⚠️ **Weather：训练损失口径不一致** —— duet ['mae', 'mse']，其他臂 ['mae', 'mse']。跨口径的臂间差不可作为掩码效应发表。
