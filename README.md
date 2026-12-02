# Fraud-Label Constrained Dual-Task Graph Neural Networks for Bitcoin Anti-Money Laundering
[![DOI](https://zenodo.org/badge/1463429574.svg)](https://doi.org/10.5281/zenodo.24355989)

Code, results, and figures for the MPhil Data Science thesis of Gilbert Woasieworm Adjei, University of Ghana. Supervisor: Dr. Alvin Prince Ansah.

The thesis tests whether a fraud-label constraint improves a dual-task GraphSAGE model (node classification plus link prediction) for detecting illicit transactions in the Elliptic Bitcoin dataset. All experiments run on the complete graph (203,769 nodes, 234,355 edges, 49 time steps).

## Contents

| Path | What it holds |
|---|---|
| `notebook/elliptic-aml-dual-task-gnn.ipynb` | The single notebook that produces every number, figure, and table in Chapter 4. |
| `results/thesis_results.json` | All results from the run, including per-seed values, paired tests, audit, weight sweep and rolling folds. |
| `results/thesis_results_control.json` | Mechanism control experiment (Section 4.10). |
| `results/thesis_results_bn_ablation.json` | Batch normalisation ablation (Section 4.4, supplementary). |
| `figures_and_tables/` | Figures (PNG) and tables (CSV) exported by the notebook. |
| `models/` | Saved weights for Options 1A and 1B on both splits (seed 42). |
| `requirements.txt` | Package versions of the recorded run. |

## File guide

| Path | What it holds |
|---|---|
| `models/model_option1a.pt`, `models/model_option1b.pt` | Saved weights for Options 1A and 1B, random split, seed 42 |
| `models/model_option1a_temporal.pt`, `models/model_option1b_temporal.pt` | Saved weights for Options 1A and 1B, temporal split, seed 42 |
| `figures_and_tables/tables/table_main_temporal.csv` | Main results, temporal split |
| `figures_and_tables/tables/table_main_random.csv` | Main results, random split |
| `figures_and_tables/tables/table_paired_tests.csv` | Paired comparisons among models: mean difference, confidence interval, seed wins and tests |
| `figures_and_tables/tables/table_pipeline_audit.csv` | Pipeline audit: apparent against true gain |
| `figures_and_tables/tables/table_pipeline_audit_per_seed.csv` | Pipeline audit: per-seed values |
| `figures_and_tables/tables/table_bn_ablation.csv` | Batch normalisation ablation: mean and SD over eight seeds |
| `figures_and_tables/tables/table_bn_ablation_per_seed.csv` | Batch normalisation ablation: per-seed values |
| `figures_and_tables/tables/table_mechanism.csv` | Constraint mechanism analysis |
| `figures_and_tables/tables/table_mechanism_control.csv` | Mechanism control experiments |
| `figures_and_tables/tables/table_lambda_temporal.csv` | Constraint weight sweep, temporal split |
| `figures_and_tables/tables/table_dose_response.csv` | Dose-response results |
| `figures_and_tables/tables/table_time_windows.csv` | Results by test time window |
| `figures_and_tables/tables/table_rolling_folds.csv` | Results by rolling fold |
| `figures_and_tables/tables/table_rolling_folds_paired.csv` | Paired comparisons by rolling fold |
| `figures_and_tables/tables/per_step_label_counts.csv` | Label counts per time step |
| `figures_and_tables/tables/evidence_table.csv` | Summary of evidence for each claim |
| `figures_and_tables/*.png` | Figures exported by the notebook, named by content |

## Data

The Elliptic dataset is not redistributed here. Download it (Weber et al., 2019, published by Elliptic on Kaggle as "Elliptic Data Set") and place these three files in one folder:

- `elliptic_txs_features.csv`
- `elliptic_txs_edgelist.csv`
- `elliptic_txs_classes.csv`

The Elliptic Data Set is distributed under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International licence (https://creativecommons.org/licenses/by-nc-nd/4.0/). It is not redistributed here, and it is not covered by the licences in the Licence section.

## Reproducing the run

1. Open the notebook in Google Colab and select a GPU runtime. The recorded run used a Tesla T4.
2. Put the three data files in `MyDrive/elliptic_bitcoin_dataset/` on Google Drive, or change `DATA_PATH` in the configuration cell.
3. Check that `DRY_RUN = False`. Setting it to `True` runs a short test with two seeds and 15 epochs.
4. Run all cells. The first cell installs `torch-geometric` and `scikit-learn` at the pinned versions.

The notebook writes the results JSON files, figures, tables, and model weights at the end.

## Recorded environment

Python 3.13.16, CUDA 13.0, Tesla T4 on Google Colab, torch 2.14.1+cu130, torch-geometric 2.6.1, scikit-learn 1.5.2, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3. Deterministic algorithms were enabled. The run was exported on 2026-11-29.

## Reproducibility notes

- Training in single precision on a GPU is numerically sensitive. Results are exactly reproducible only on the same hardware and software. Two full runs of the notebook on the same GPU gave identical results in every table, including the pipeline audit variants and logistic regression. They differ only in run times and in figure layout. The second run adds the batch normalisation ablation.
- The numbers in Chapter 4 come from the second full run, which is the run recorded in this repository.
- The data split is fixed. The eight seeds (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042) change initialisation and dropout only.
- The attention-encoder (GAT) check did not train, so it is inconclusive and supports no claim.

## Main results (temporal split, test steps 35 to 49)

| Model | F1 at validated threshold | Average precision | Link AUC |
|---|---|---|---|
| Node-only | 0.5246 | 0.4564 | n/a |
| Option 1A | 0.5341 | 0.5305 | 0.6966 |
| Option 1B | 0.6082 | 0.6481 | 0.6123 |
| Random forest | 0.8008 | 0.7861 | n/a |

Option 1B beats Option 1A in all eight seeds on all three performance metrics, at a cost of 0.084 in link AUC. The gain is concentrated before step 43, and under the random split, the constraint does not help. A random forest on the same features beats every graph model. Full details are in Chapter 4 of the thesis and in `results/`.

## Licence

The code, including the notebook, is released under the MIT Licence (see `LICENSE`). The results, tables, figures and saved model weights (`results/`, `figures_and_tables/`, `models/`) are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/. The Elliptic dataset is not covered by either licence and remains subject to its own terms. None of the released files contain Elliptic data rows. The saved model weights were trained on the Elliptic Data Set, so anyone reusing them should check that their use is permitted under the dataset's CC BY-NC-ND 4.0 terms.

## Citation

Adjei, G. W. (2026). Fraud-label constrained dual-task graph neural networks for Bitcoin anti-money laundering: code and results (v1.0.2). Zenodo. https://doi.org/10.5281/zenodo.24725725

## References

- Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., and Leiserson, C. E. (2019). Anti-money laundering in Bitcoin: Experimenting with graph convolutional networks for financial forensics. arXiv:1908.02591.
