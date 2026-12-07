# vendor 说明：DUET 官方实现的可追溯副本

来源：`https://github.com/decisionintelligence/DUET`
分支：`main`
提交：`dcc6e6780a9138731b64b9b5398a94a1d97033f0`（2026-05-12，"add more baselines and scripts"）

## 为什么 vendor 而不是 clone 后直接跑

官方仓库挂在 TFB 评测框架下（`ts_benchmark/`），跑一次需要 pandas / scikit-learn /
ray / merlion / statsmodels 等全套依赖，且 `ts_benchmark.baselines.__init__` 会导入大量
与本实验无关的基线。诊断实验不需要那套骨架，只需要模型本体。

因此只取模型相关的 7 个文件，**内容逐字保留**，仅做两处改动：

1. **import 重写**：`ts_benchmark.baselines.duet.layers.X` → `.X`（包内相对导入）。
2. **一处两行钩子**（`linear_extractor_cluster.py`）：把实际使用的门控 `gates` 存到
   `self.last_gates`。原版 `forward` 只返回 `(y, loss)`，L0 需要读取门控；
   该改动不改变任何计算。

## 文件清单

| 本地文件 | 上游路径 | 作用 |
|---|---|---|
| `duet_model.py` | `models/duet_model.py` | 主干：CI 模式、掩码生成、通道 Transformer、预测头 |
| `masked_attention.py` | `utils/masked_attention.py` | `Mahalanobis_mask`（频域全局度量 A）+ 通道注意力 |
| `linear_extractor_cluster.py` | `layers/linear_extractor_cluster.py` | 稀疏 MoE + 逐通道门控 |
| `linear_pattern_extractor.py` | `layers/linear_pattern_extractor.py` | 专家：分解 + 线性映射 |
| `distributional_router_encoder.py` | `layers/distributional_router_encoder.py` | 路由器：窗口 → K 个专家 logits |
| `RevIN.py` | `layers/RevIN.py` | 可逆归一化 |
| `Autoformer_EncDec.py` | `layers/Autoformer_EncDec.py` | `series_decomp`（移动平均分解） |

## 三处与本文论断直接相关的代码事实

1. **门控是逐通道的**。`linear_extractor_cluster.py` 的输入是 `(B·C, L, 1)`，
   `distributional_router_encoder.py` 在其中对每个 (窗口, 通道) 独立计算 logits，
   故 `z ∈ R^{C×K}`。不是"每窗口一个机制"。
2. **掩码看不见 z**。`duet_model.py` 里 `channel_mask = self.mask_generator(changed_input)`
   只接收原始窗口；门控从未作为输入传进去。
3. **度量是全局唯一的**。`masked_attention.py` 中 `self.A = nn.Parameter(randn(L//2+1, L//2+1))`，
   尺寸只与回看窗长度有关、与通道数无关，也没有机制下标。

三条合起来即：TCM 有机制、CCM 有通道，两者**不发生交互**。
