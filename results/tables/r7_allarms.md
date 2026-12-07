# ETTm1：同配置下的全部掩码臂，按「是否逐窗」分组（自动生成）

参照 = `duet` 官方配置（loss=mae、epochs=100、d_model=512、batch=64），6 个种子。
配对量 `(臂 − duet)/duet×100`，正 = 比 duet 差。

| 臂 | 时间域 | 种子 | 臂均值 | Δ% | 逐种子 | 来源 |
|---|---|---:|---:|---:|---|---|
| `coh` | window | 3 | 0.2973 | **+0.61** | +1.8 -0.0 +0.1 | coh_ETTm1.jsonl, r8_coh_ETTm1.jsonl |
| `cohd` | window | 3 | 0.2974 | **+0.64** | +0.5 +0.7 +0.6 | coh_ETTm1.jsonl, r8_coh_ETTm1.jsonl, r8_repro_ETTm1.jsonl |
| `nop` | window | 6 | 0.2961 | **+0.15** | +3.2 -0.2 -0.3 -1.3 -1.0 +0.5 | r7_ETTm1.jsonl |
| `plv` | window | 3 | 0.2928 | **-0.91** | -0.4 -0.5 -1.8 | coh_ETTm1.jsonl, r8_coh_ETTm1.jsonl |
| `plvd` | window | 3 | 0.2946 | **-0.30** | -0.3 -0.8 +0.2 | coh_ETTm1.jsonl, r8_coh_ETTm1.jsonl |
| `rsp37s` | window | 4 | 0.2969 | **+0.53** | +2.8 -1.3 +0.5 +0.2 | rsps_ETTm1.jsonl |
| `rsp43s` | window | 3 | 0.2944 | **-0.34** | +2.1 -2.4 -0.7 | rsp43_ETTm1.jsonl |
| `rspds` | window | 6 | 0.2943 | **-0.45** | +0.9 -1.2 +0.6 -1.2 -0.8 -1.0 | r7_ETTm1.jsonl |
| `sfix` | window | 6 | 0.2947 | **-0.33** | +1.1 -0.9 +0.1 -1.5 -1.1 +0.3 | official_sfix_ETTm1.jsonl |
| `hf` | fixed | 6 | 0.2970 | **+0.46** | +2.1 -1.1 +0.8 -1.2 +1.3 +0.9 | r7_ETTm1.jsonl |
| `msoft` | fixed | 6 | 0.2983 | **+0.90** | +3.9 +0.1 +1.9 -0.3 +0.8 -0.9 | msoft_ETTm1.jsonl |
| `rsp20` | fixed | 6 | 0.2971 | **+0.50** | +1.3 +0.2 +1.8 -0.2 +0.3 -0.4 | coh_ETTm1.jsonl, density_ETTm1.jsonl |
| `rsp37` | fixed | 6 | 0.2962 | **+0.19** | +0.5 -0.1 +1.7 -1.0 -0.0 -0.0 | coh_ETTm1.jsonl, rsp_ETTm1.jsonl |
| `rsp43` | fixed | 3 | 0.2968 | **+0.44** | +0.3 -0.7 +1.7 | rsp43_ETTm1.jsonl |
| `rsp55` | fixed | 6 | 0.2965 | **+0.28** | +0.9 +0.1 +0.7 +0.1 +0.2 -0.2 | density_ETTm1.jsonl |
| `rspd` | fixed | 6 | 0.2978 | **+0.74** | +2.4 -0.0 +2.6 +0.4 -0.0 -0.9 | r7_ETTm1.jsonl |
| `free` | none | 6 | 0.2999 | **+1.43** | +2.8 -0.6 +3.0 +1.8 +1.4 +0.2 | free_ETTm1_official.jsonl, real_ETTm1_official.jsonl |

`window` 组的共同点：每个窗口（或每个样本）重新抽/重新算一张图，所以**没有任何通道会被永久切断**；`fixed` 组把同一张偏斜度数的图用到底。两组的唯一系统性差别就是这一点。
