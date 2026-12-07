# 表 → 脚本 → 结果文件 索引（由 `tools/md2tex.py` 生成）

| 表 | 内容 | 脚本 | 冻结结果文件 |
|---|---|---|---|
1 | Five conclusions we overturned and the measurement that overturned ... | `narrative` | `-` |
2 | Realised edge probability against the nominal one on a scalar grid. | `probe_mask_density.py` | `mask_density_check.md` |
3 | Structure of the sampled graph: out-degree, nearest-neighbour hit ... | `probe_1nn.py` | `one_nn_probe.md` |
4 | The three counterfactuals in one table: intervention, target, result, ... | `narrative` | `-` |
5 | Minimum detectable effect per comparison, computed from that ... | `probe_design_power.py` | `design_power.md` |
6 | The arm that removes the mask entirely, per dataset: the total ... | `analyze_r7.py` | `r7_free.md` |
7 | The 2x2 decomposition: what each difference isolates, and its size per ... | `analyze_r7.py` | `r7_2x2.md` |
8 | The candidates of this paper against the three gates; a dash means the ... | `analyze_meta.py` | `meta_pooled.md` |
9 | Per-dataset equivalence test: paired difference, confidence interval ... | `analyze_meta.py` | `meta_pooled.md` |
10 | The six protocol criteria, their cost, and the mistake each would have ... | `narrative` | `-` |
A1 | Shape trace at seven stations of one forward pass. | `probe_shape_table.py` | `shape_trace.md` |
A2 | Attention mass leaking to non-neighbours as a function of the number ... | `probe_mask_semantics.py` | `l0_mask_semantics.md` |
A3 | Protocol. The official DUET values for pred_len = 96, except patience, ... | `narrative` | `config_ledger.md` |
S1 | Spectral centroid of the equivalent temporal filters after training, ... | `probe_tcm_compete.py` | `tcm_compete.md` |
S2 | Held-out R² of the gate logit on separate feature families; the ... | `probe_tcm_compete.py` | `tcm_compete.md` |
S3 | Sensitivity of the mask to a per-channel phase shift that leaves every ... | `probe_ccm_structure.py` | `ccm_structure_probe.md` |
S4 | Nominal against realised edge statistics per dataset (300 windows, 60 ... | `probe_mask_density.py` | `mask_density_check.md` |
S5 | The three counterfactuals and what a positive answer to each would ... | `narrative` | `-` |
S6 | Cross-channel predictability before and after phase randomisation, ... | `probe_phase_counterfactual.py` | `phase_counterfactual.md` |
S7 | Effect of the phase intervention on the mask, with the two control ... | `probe_phase_counterfactual.py` | `phase_counterfactual.md` |
S8 | Correlation between the mask before and after phase randomisation, arm ... | `probe_coh_phase.py` | `coh_phase.md` |
S9 | Three interventions on the same quantity and their effect per dataset. | `probe_a_forward.py` | `a_forward.md` |
S10 | Forward-pass sensitivity to the content of A: norm, cosine and mask ... | `probe_a_forward.py` | `a_forward.md` |
S11 | Arms of the coherence counterfactual. | `probe_coh_vs_coupling.py` | `coh_vs_coupling.md` |
S12 | Forecast error per arm and the coherence arm relative to DUET. | `analyze_coh10.py` | `coh10_cross.md` |
S13 | Paired forecasting differences, seed counts and minimum detectable ... | `analyze_coh10.py` | `coh10_cross.md` |
S14 | Edge identity against per-window adaptation, with the actual edge ... | `analyze_coh10.py` | `coh10_cross.md` |
S15 | Which of the claimed relations is separable inside the hypothesis class. | `probe_partial_semiparam.py` | `partial_semiparam.md` |
S16 | The same random-graph arm under two loss settings: an accidental ... | `analyze_r7.py` | `r7_headline.md` |
S17 | The three gates a mask gain has to clear. | `narrative` | `-` |
S18 | What the zero-parameter arm replaces, and what it leaves untouched. | `narrative` | `-` |
S19 | Pooled estimate, and the weight each dataset contributes to it. | `analyze_meta.py` | `meta_pooled.md` |
S20 | Edge counts of the two arms, i.e. whether the equivalence comparison ... | `analyze_meta.py` | `meta_pooled.md` |
S21 | Claims we are not entitled to make, and what to write instead. | `narrative` | `-` |
S22 | Mechanisms that predict the zero-parameter result, and their ... | `narrative` | `-` |
S23-S25 | This index | `tools/md2tex.py` | - |
