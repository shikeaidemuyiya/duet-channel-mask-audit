# 偏相关问题的真解：`p` 是谱距离的确定性函数，问题本身没有自由度（第 5 轮评审 §2.3）

探针：`code/experiments/probe_partial_semiparam.py`；数据：ETTh1/ETTm1/Weather 官方配置，
200 窗（Weather 42000 个 (窗,对) 观测，ETT 各 4200）。日期：2026-12-03。

## 一、定义式恒等（不需要拟合、没有自由度）

`calculate_prob_distance` 里 `p = 0.99 · d_min,i / d_ij`（dist 为平方距离）⟹

    log p_ij = log 0.99 + 2·log d_min,i − 2·log d_ij

逐位验证（float64 重算）：残差 sd = **6.6e-16**（三个数据集一致）。
**真实数据上 p 不携带 d 以外的任何信息；「控制谱之后 |corr| 还剩多少效应」在
p 上是一个零自由度问题——任何非零估计都只能是控制函数设错。**

## 二、估计器阶梯（同一份数据、四种规格，y = log p）

| 规格 | ETTh1 g_range | ETTm1 | Weather | R² |
|---|---|---|---|---|
| binned（旧，N4e 口径） | nan（箱退化） | nan | −0.078 | — |
| spline f(d)+g(c) | +0.868 | +1.053 | +1.584 | 0.54 / 0.57 / 0.14 |
| +通道 u_i+u_j | +1.894 | +1.884 | +3.181 | 0.74 / 0.74 / 0.55 |
| struct（缺逐窗 d_min） | +1.083 | +1.125 | +1.085 | 0.73 / 0.74 / 0.59 |
| **struct_exact（定义式全部回归元）** | **+2.4e-12** | **+1.9e-12** | **+8.3e-13** | **1.00000000** |

弱控制规格报出的非零 g_range（对数单位 +0.87…+3.18，**符号还不一致**）全部是
控制器偏倚：同一个数据，定义式回归元在场时 g_range = 机器精度。

## 三、校准（把已知耦合 `p × exp(β·|corr|)` 植入，量估计器的功效与偏倚）

| β | exact g_range（ETTh1/ETTm1/Weather） |
|---|---|
| 0（无植入） | ≈0（1e-12） |
| 0.5 | +0.46 / +0.45 / +0.49 |
| 1.0 | +0.91 / +0.91 / +0.98 |
| 2.0 | +1.82 / +1.81 / +1.96 |

**斜率 0.91–0.98 ≈ 1：exact 规格无衰减（range restriction 质疑不成立）——
若真有耦合必然被检出；没检出是因为定义式恒等下本来就没有。**
弱规格的偏倚（+0.87…+3.18）与真实效应同量级，历史数字不可作证据。

## 四、写法结论

1. 「图相关是谱距离的伪影」升级为**恒等式陈述**：`p ≡ F(d_min, d)`，逐位成立；
   p–corr 的一切关联都由谱距离中介，不存在"控制后残余"。
2. N4e 的分箱偏相关（−0.014/−0.040）与 rank-linear（−0.32）**退役**：前者是
   箱退化下的不稳定数，后者是过度校正——都不是伪影的"证据"，伪影是恒等式。
3. 置换零分布与窗 bootstrap 已存 `partial_semiparam.json`（spline_ch 口径），
   仅供附录；正文用恒等式 + 校准即可。

## 五、复现

```bash
cd code
python -m experiments.probe_partial_semiparam --datasets ETTh1 ETTm1 Weather \
    --windows 200 --perm 60 --boot 20 --calib \
    --out ../results/tables/partial_semiparam.json
```
