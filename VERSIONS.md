# VERSIONS.md — 环境与上游版本

本文件是 `manuscript_en.md` 的 Declarations 里 "Code availability" 指向的那一份。
写它的原因：论文里说"上游 commit、Python/torch 版本与数据集版本记录在 VERSIONS.md"，
这句话必须为真。

## 1. 运行环境

| 项 | 值 | 说明 |
|---|---|---|
| Python | 3.14.10 | `/c/Users/31017/miniconda3/python.exe`，本机唯一带 torch 的解释器 |
| PyTorch | 2.15.0+cpu | **CPU-only 构建**，无 CUDA；`torch.version.cuda = None` |
| 精度 | float32 | 未启用 autocast / 混合精度 / 梯度累积 |
| 设备 | CPU | 全部 5 个数据集、所有臂均在 CPU 上训练与推理 |

**跨构建不可比**（§4.5 引用的正是这一条）：同一份代码、同一组种子，换一个 torch 构建后
duet 在 ETTh1 上从 0.37150 变成 0.37201、ETTh2 上从 0.33042 变成 0.32650，
训练时长从 100 s 变成 140 s。**跨批次的绝对值一律不可比，只有批内配对差有效。**

## 2. 上游 DUET

- 来源：`https://github.com/decisionintelligence/DUET`，分支 `main`。
- **上游 commit：`dcc6e6780a9138731b64b9b5398a94a1d97033f0`**（2026-05-12 09:56:21 UTC，
  commit message `add more baselines and scripts`，作者 `qiu69`）。
  该 hash 已回查 GitHub API 确认存在；`layers/linear_extractor_cluster.py` 在该 commit 上的
  `forward` 与本地副本逐行一致（差别只有下一条说的两行钩子，以及包内相对导入）。
- 本仓库内的副本：`code/coblock/vendor/`，逐文件与本审计实际运行的代码一致。
  **9 个文件的 SHA-256 见下表**，可直接核对你这边的副本是不是同一份。

  | 文件 | SHA-256 |
  |---|---|
  | `duet_model.py` | `31ca9b9c776d15efda7c2de5728192e01a17efa381e302ad4a812b053c40b1b0` |
  | `masked_attention.py` | `36c81cd750171e6eba174f183a50117a060fc220ab3ef279a3c4c1cf834ece50` |
  | `linear_extractor_cluster.py` | `6abdbd65c915721087d5a14d5c9994750023fc5c1d611d89335620bf5288a0d3` |
  | `linear_pattern_extractor.py` | `faeabefc0f088afe8174f6961ea8d48bead9b7423cf4cbdf55ff213eaa7d9e61` |
  | `distributional_router_encoder.py` | `7307bed45e925f33b2bfa72cf3442183a6962c1fc8981cf7c81d82cb37898e51` |
  | `RevIN.py` | `c706ffeab2bbb46ec2b86ebee540e140ca39c2ee5e4e1c1908269be0641b5c36` |
  | `Autoformer_EncDec.py` | `fe9b4062deae09c1b50e91a59db8e39be104f931650ce6cb3e5a6b1fa11ffc12` |
  | `__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`（空文件） |
  | `PROVENANCE.md` | `a87ef9711eaadc0a0b23b88917d15a5c2ebb569aca94187a83d14b6d088852bd` |

  复算：`cd code/coblock/vendor && sha256sum *.py PROVENANCE.md`。
- 对上游的唯一改动是一处读取钩子，在源码里以两行 `COBLOCK HOOK` 标注，**无语义改动**：
  `linear_extractor_cluster.py` 把 `gates` 存进 `self.last_gates` 并返回，供探针读取。
  原版不返回门控，因此这一行不加，门控就观测不到。另一处是包内相对导入
  （`ts_benchmark.baselines.duet.layers.X` → `.X`），文本改动、不改行为。
- 形状探针**不改源文件**：`code/experiments/probe_shape_table.py` 用
  `register_forward_hook` / `register_forward_pre_hook` 读张量，并在方法上包一层
  `print(shape)`（`setattr(obj, meth, wrapped)`），跑完即弃。

## 3. 数据集

| 数据集 | 文件 | 通道 | 来源 |
|---|---|---:|---|
| ETTh1 / ETTh2 | `ETTh1.csv` / `ETTh2.csv` | 7 | ETT 基准（Informer/Autoformer 代码库随附） |
| ETTm1 | `ETTm1.csv` | 7 | 同上 |
| Weather | `weather.csv` | 21 | Jena 气候数据集（同一支工作使用） |
| Electricity | `electricity.csv` | 321 | 同基准；**只在边界检查中跑一次**，不承担方向性结论 |

划分：`seq_len = 512`，`pred_len = 96`，训练/验证/测试按上游脚本的固定切分，未重划。

## 4. 复现入口

- 表格 → 脚本 → 结果文件：`02_结果表/table_index.md`（由 `04_稿件/latex/tools/md2tex.py` 生成，
  与论文章节内的表号一一对应）。
- 超参：`02_结果表/config_ledger.md`；论文附录 A.2 是其精简版。
- 正文重排版：`cd 04_稿件/latex && python tools/md2tex.py && pdflatex main_check`。
  `md2tex.py` 每次运行都会把 `../references.bib` 与 `03_图/*.png` 复制进 `latex/`，
  防止旧副本盖过改过的源文件。

## 5. 发布包

`05_发布包/` 是 Code availability 里说的那个 release package，可直接打包上 GitHub / Zenodo：

| 内容 | 说明 |
|---|---|
| `code/coblock/vendor/` | 9 个被审计的 DUET 源文件 + `PROVENANCE.md`（含 commit） |
| `code/experiments/` | 62 个探针/分析/绘图脚本 |
| `results/raw/` | 冻结的测量文件（JSON）与三份探针报告 |
| `results/tables/` | 论文与补充材料引用的 62 张读数表（Markdown）+ `channel_scan.json` |
| `figures/` | 论文 5 张图（矢量 PDF + PNG） |
| `table_index.md` / `config_ledger.md` / `bib_verification.md` | 表号索引、超参台账、书目核验 |
| `SHA256SUMS.txt` | 178 个文件的哈希，`sha256sum -c` 可自检 |
| `README.md` / `DATA.md` / `LICENSE` / `.zenodo.json` | 说明、数据集来源、MIT 许可、Zenodo 元数据 |

**已发布（2026-12-07）**：公开镜像 `github.com/shikeaidemuyiya/duet-channel-mask-audit`，
Zenodo concept DOI `10.5281/zenodo.24920973`（永远指向最新版）。Code availability 直接引这两处，
`SHA256SUMS.txt` 让拿到副本的人逐字节核对。

