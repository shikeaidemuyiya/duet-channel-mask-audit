# 形状轨迹：一次真实前向的 `print(shape)`（评审第 9 轮 §五-1）

`ETTh1`，`B=2`、`L=512`、`C=7`、`pred_len=96`、`d_model=256`、`n_heads=4`（`d_head=64`）、`e_layers=1`、`hidden=64`、`K=4`。eval 模式、**随机初始化、随机输入、不训练**；形状与训练时一致，但文中的出度 5.57、泄漏 0.0099 都只在这一态成立，**不能引用为训练后的密度或泄漏比例**。

```
> python -m experiments.probe_shape_table ETTh1
TCM 输入             x = rearrange(b l n→(b n) l 1) (14, 512, 1)
TCM 门控输入           x 进 encoder（未 mean）        (14, 512, 1)
TCM Linear 输入      `mean` 之后、W₁ 之前            (14, 512)
TCM 进 Linear 后     W₁x + ReLU + W₂            (14, 4)
TCM 门控输出           gates [B·C, K]             (14, 4)
CCM 输入             X [B, C, L]                (2, 7, 512)
CCM 概率 p           p [B, C, C]                (2, 7, 7)
采样器输入              p [B, C, C]                (2, 7, 7)
采样输出               sample ∈ {0,1}             (2, 7, 7)
mask 输出            mask = sample.unsqueeze(1) (2, 1, 7, 7)
fusion 输入          queries [B, C, d_model]    (2, 7, 256)
fusion 内层          queries [B, C, H, E]       (2, 7, 4, 64)
fusion 权重          A = softmax(scale·scores)  (2, 4, 7, 7)
预测头输出              [B, C, pred_len]           (2, 7, 96)
```

| 站点 | 代码位置 | `print` 输出 |
|---|---|---|
| TCM 输入 | `duet_model.py:52` `rearrange(input, 'b l n -> (b n) l 1')` | `(14, 512, 1)` |
| TCM 门控输入 | `distributional_router_encoder.py:18` `forward(self, x)` | `(14, 512, 1)` |
| TCM Linear 输入 | `distributional_router_encoder.py:19-21` | `(14, 512)` |
| TCM 进 Linear 后 | 同上 | `(14, 4)` |
| TCM 门控输出 | `linear_extractor_cluster.py:131` `self.gate` | `(14, 4)` |
| CCM 输入 | `duet_model.py:68` `rearrange(input, 'b l n -> b n l')` | `(2, 7, 512)` |
| CCM 概率 p | `masked_attention.py:149` `calculate_prob_distance` | `(2, 7, 7)` |
| 采样器输入 | `masked_attention.py:182` `bernoulli_gumbel_rsample` | `(2, 7, 7)` |
| 采样输出 | 同上（`gumbel_softmax(hard=True)`） | `(2, 7, 7)` |
| mask 输出 | `masked_attention.py:213` `mask = sample.unsqueeze(1)` | `(2, 1, 7, 7)` |
| fusion 输入 | `duet_model.py:71` `Channel_transformer(x, attn_mask=channel_mask)` | `(2, 7, 256)` |
| fusion 内层 | `masked_attention.py:90` `FullAttention.forward` | `(2, 7, 4, 64)` |
| fusion 权重 | `masked_attention.py:106` `A = softmax(scale·scores)` | `(2, 4, 7, 7)` |
| 预测头输出 | `duet_model.py:32` `linear_head` | `(2, 7, 96)` |

## 一、四处形状各钉死一件正文里用到的事

1. **TCM**：`(14, 512, 1)` 的最后一维是 **1**；`mean` 之后的张量是 `(14, 512)`——`l=512` 完好。第三行是关键：`Linear` 拿到的输入有 512 列，所以「`mean` 把 512 步压成标量」在形状上不成立（`N12` 第五次翻转）。
2. **CCM**：`p` 是 `(2, 7, 7)`，行最大值 **0.9900**、对角 0.9900。`p` 与 `C` 同阶、与 `L` 无关——`rfft` 把时间积分掉了，时间细节不在这个矩阵里。
3. **mask**：`(2, 1, 7, 7)`，取值严格二值（`True`）。`unsqueeze(1)` 那一维是 **head 占位**，不是通道——写成 `[B, C, 1, C]` 会全错。初始化态出度 5.57（`A=randn` 时距离近乎相等，`p` 每行都接近 0.99），**训练后是 1.9–2.8，见 §2.4**，两个数不能混。
4. **fusion**：`attn_mask` 广播到 `(2, 4, 7, 7)` 后，被屏蔽位置的注意力质量是 **0.0099**，自环 0.1530（初始化态出度接近满图，只有 1 列被屏蔽，所以这里只有 1%；训练后每行只剩 2 条边时是 10–12%，见下节）。

## 二、顺带查出来的一件事：掩码在融合层不是硬邻接

`masked_attention.py:100-106`：

```python
attention_mask = torch.where(attn_mask == 0, large_negative, 0)   # large_negative = −log(1e10) = −23.03
scores = scores * attn_mask + attention_mask                     # 加掩码
A = self.dropout(torch.softmax(scale * scores, dim=-1))          # 然后才乘 scale
```

`scale` 是在**加完掩码之后**才乘的，所以被屏蔽位置的实际 logit 惩罚是 `−23.03 / √64 = **-2.88**`，不是 −∞。`e^{-2.88} ≈ 0.056`，与允许位置的分数同量级，所以非邻居拿得到相当一部分质量。按每行边数实测（强制只留最近 `d` 条，其余屏蔽）：

| 每行边数 `d`（不含自环） | 允许位置占比 | 漏给非邻居的注意力质量 |
|---:|---:|---:|
| 1 | 0.286 | **0.0956** |
| 2 | 0.429 | **0.1167** |
| 3 | 0.571 | **0.1213** |

训练后 duet 的实际出度是 1.9–2.8，对应上表 1–3 行：**非邻居仍分到 10%–12% 的注意力质量**（初始化权重下实测；惩罚项 −2.88 与权重无关，训练后分数更尖锐时这个比例会下降，但不会归零）。

**所以论文里不能写「掩码把非邻居的注意力置零」。** 准确说法是：

> 采样出的图是二值的，但它在融合层里以**有限惩罚**（`−2.88`）参与，非邻居仍分到 10–12% 的注意力质量。掩码因此是「重罚」而不是「断开」。

这条修正对我们有利也有不利，必须一起说：

- 不利：原本想写的「硬邻接 ⟹ 图结构完全决定信息流」不成立，图只是强先验；

- 有利：「`A` 换成 `I` 测不出差别」多了一个机制解释——一张只有 2 条边的图、还漏 10% 质量给其余 5 个通道，本来就承载不了多少可分辨的结构信息。

## 三、这张表为什么进附录

五次翻转里有两次（`dim=-1`、断连）都是**从名字反推语义**造成的：`dim=-1` 被读成时间维、`Bernoulli(P)` 被当成采样概率。形状表是唯一能在写代码前拦住这类错误的工件，成本是一次前向、零训练。正文 §2.0 引用一行，完整表放附录，读者可以自己复现这一次 `print`。
