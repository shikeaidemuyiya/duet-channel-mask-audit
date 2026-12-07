# 文献逐条核对（Crossref）

由 `code/experiments/verify_bib.py` 生成。`score` 是标题相似度；**只对 score ≥ 0.90 的行把 Crossref 当作同一篇**，其余需要按出版方页面人工判。

| key | score | bib venue | CR venue | bib vol/iss/pg | CR vol/iss/pg | bib yr | CR yr | DOI |
|---|---:|---|---|---|---|---:|---:|---|
| `bastos2016tutorial` | 0.93 | Frontiers in Systems Neuroscience | Frontiers in Systems Neuroscience | 9/175 | 9 | 2016 | 2016 | 10.3389/fnsys.2015.00175 |
| `bouthillier2021variance` | 0.55 | Proceedings of Machine Learning and Systems (M | The Emerging Science of Machine Learning Benchmarks | 3/747--769 | 109-128 | 2021 | 2026 | 10.1515/9780691284309-010 |
| `cao2020stemgnn` | 0.88 | Advances in Neural Information Processing Syst | Neurocomputing | 33/17766--17778 | 710/135441 | 2020 | 2027 | 10.1016/j.neucom.2026.135441 |
| `cheng2000biclustering` | 0.62 | Proceedings of the International Conference on |  | 93--103 |  | 2000 | None | 10.70675/83a2116fzf31az4f85zaf4dz01fae20ab86d |
| `cohen1988power` | 1.00 |  |  |  |  | 1988 | 1977 | 10.1016/c2013-0-10517-x |
| `dersimonian1986meta` | 1.00 | Controlled Clinical Trials | Controlled Clinical Trials | 7/3/177--188 | 7/3/177-188 | 1986 | 1986 | 10.1016/0197-2456(86)90046-2 |
| `henderson2018matters` | 0.00 | Proceedings of the AAAI Conference on Artifici |  | 32/1/3207--3214 |  | 2018 |  |  |
| `higgins2002quantifying` | 0.76 | Statistics in Medicine | CRAN: Contributed Packages | 21/11/1539--1558 |  | 2002 | 2017 | 10.32614/cran.package.getmstatistic |
| `jang2017gumbel` | 0.52 | International Conference on Learning Represent |  |  |  | 2017 | 2023 | 10.2139/ssrn.4670344 |
| `kapoor2023leakage` | 1.00 | Patterns | Patterns | 4/9/100804 | 4/9/100804 | 2023 | 2023 | 10.1016/j.patter.2023.100804 |
| `kim2022revin` | 0.53 | International Conference on Learning Represent | 2022 IEEE 28th International Conference on Parallel and Dist |  | 900-907 | 2022 | 2023 | 10.1109/icpads56603.2022.00121 |
| `lachaux1999measuring` | 1.00 | Human Brain Mapping | Human Brain Mapping | 8/4/194--208 | 8/4/194-208 | 1999 | 1999 | 10.1002/(sici)1097-0193(1999)8:4<194::aid-hbm4>3.0.co;2-c |
| `lakens2017equivalence` | 1.00 | Social Psychological and Personality Science |  | 8/4/355--362 |  | 2017 | 2016 | 10.31234/osf.io/97gpc_v1 |
| `liu2024itransformer` | 0.69 | International Conference on Learning Represent |  |  |  | 2024 | 2025 | 10.1002/we.70057/v1/review1 |
| `lucic2018gans` | 0.48 | Advances in Neural Information Processing Syst | Endangered Species Research | 31/700--709 | 34/473-492 | 2018 | 2017 | 10.3354/esr00871 |
| `madeira2004survey` | 1.00 | IEEE/ACM Transactions on Computational Biology | IEEE/ACM Transactions on Computational Biology and Bioinform | 1/1/24--45 | 1/1/24-45 | 2004 | 2004 | 10.1109/tcbb.2004.2 |
| `maddison2017concrete` | 0.69 | International Conference on Learning Represent | Fundamentals of Probability |  | 187-265 | 2017 | 2024 | 10.1201/9781003332893-4 |
| `musgrave2020reality` | 1.00 | European Conference on Computer Vision (ECCV) | Lecture Notes in Computer Science Computer Vision – ECCV 202 | 681--699 | 681-699 | 2020 | 2020 | 10.1007/978-3-030-58595-2_41 |
| `nie2023patchtst` | 0.54 | International Conference on Learning Represent | 2021 The 5th International Conference on Machine Learning an |  | 60-64 | 2023 | 2021 | 10.1145/3453800.3453812 |
| `picard2021seed` | 0.00 | arXiv:2109.08203 |  |  |  | 2021 |  |  |
| `pineau2021improving` | 0.61 | Journal of Machine Learning Research |  | 22/1/1--20 |  | 2021 | 2026 | 10.36227/techrxiv.177155769.94899097/v1 |
| `qiu2025duet` | 1.00 | Proceedings of the ACM SIGKDD Conference on Kn | Proceedings of the 31st ACM SIGKDD Conference on Knowledge D |  | 1185-1196 | 2025 | 2025 | 10.1145/3690624.3709325 |
| `schuirmann1987tost` | 1.00 | Journal of Pharmacokinetics and Biopharmaceuti | Journal of Pharmacokinetics and Biopharmaceutics | 15/6/657--680 | 15/6/657-680 | 1987 | 1987 | 10.1007/bf01068419 |
| `shang2021discrete` | 0.71 | International Conference on Learning Represent | Pattern Recognition |  | 138/109423 | 2021 | 2023 | 10.1016/j.patcog.2023.109423 |
| `vaswani2017attention` | 0.88 | Advances in Neural Information Processing Syst | From Human Attention to Computational Attention | 30/5998--6008 | 297-314 | 2017 | 2025 | 10.1007/978-3-031-84300-6_13 |
| `wu2020mtgnn` | 1.00 | Proceedings of the ACM SIGKDD Conference on Kn | Proceedings of the 26th ACM SIGKDD International Conference  | 753--763 | 753-763 | 2020 | 2020 | 10.1145/3394486.3403118 |
| `wu2021autoformer` | 0.86 | Advances in Neural Information Processing Syst | Proceedings of the 21st International Conference on Applied  | 34/22419--22430 |  | 2021 | 2024 | 10.33965/ac_icwi_2024_202407l014 |
| `wu2023timesnet` | 0.76 | International Conference on Learning Represent | AI for Time Series |  | 11-34 | 2023 | 2026 | 10.1201/9781003616719-2 |
| `zeng2023dlinear` | 1.00 | Proceedings of the AAAI Conference on Artifici | Proceedings of the AAAI Conference on Artificial Intelligenc | 37/9/11121--11128 | 37/9/11121-11128 | 2023 | 2023 | 10.1609/aaai.v37i9.26317 |
| `zhang2023crossformer` | 0.68 | International Conference on Learning Represent | Forecasting |  | 7/3/41 | 2023 | 2025 | 10.3390/forecast7030041 |
| `zhou2021informer` | 1.00 | Proceedings of the AAAI Conference on Artifici | Proceedings of the AAAI Conference on Artificial Intelligenc | 35/12/11106--11115 | 35/12/11106-11115 | 2021 | 2021 | 10.1609/aaai.v35i12.17325 |
| `zhou2022fedformer` | 1.00 | Proceedings of the International Conference on | AI for Time Series | 27268--27286 | 10-34 | 2022 | 2026 | 10.1201/9781003612742-2 |
| `li2026xcpd` | 0.46 | International Conference on Learning Represent | Neurocomputing |  | 638/130132 | 2026 | 2025 | 10.1016/j.neucom.2025.130132 |
| `sun2025tfps` | 1.00 | Advances in Neural Information Processing Syst | Advances in Neural Information Processing Systems 38 | 38/91810--91844 | 101894-101928 | 2025 | 2025 | 10.52202/085713-3071 |
| `wang2026dtime` | 1.00 | Knowledge and Information Systems | Knowledge and Information Systems | 68/1/109 | 68/1 | 2026 | 2026 | 10.1007/s10115-026-02725-1 |
