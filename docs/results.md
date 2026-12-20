# Reading the five-seed results

The [run manifest](../results/study/run.json) records the Mac CPU environment. Filter [metrics](../results/study/metrics.csv) and [summary](../results/study/summary.csv) by design before averaging. Each design contains five model seeds. The shared reference fit means the two designs are dependent.

## Prediction and reliance

| Model | Training-only AUC SD | Resampled AUC SD | Signal drop | Proxy drop | Joint drop | Paired excess ± SD |
|---|---:|---:|---:|---:|---:|---:|
| Forest | 0.00160 | 0.0053 | 0.1257 | 0.0239 | 0.3068 | 0.1811 ± 0.0220 |
| MLP | 0.00081 | 0.0058 | 0.2172 | 0.0092 | 0.2558 | 0.0386 ± 0.0200 |
| Logistic | 0 | 0.0124 | 0.2660 | 0.0106 | 0.3132 | 0.0472 ± 0.0601 |

The last four columns use regenerated datasets. The largest extra loss occurred for the forest. Both correlated columns can convey the signal, so a small proxy-only drop can coexist with high joint reliance. Paired excess is a contrast between two interventions on the inputs. It cannot uniquely allocate shared information. The deterministic logistic solver showed no training-only variability here.

## Agreement between explanations

Across regenerated datasets, the forest and MLP had mean permutation Spearman 0.954 and full top-three overlap. Their SHAP rankings had mean Spearman 0.863 and top-three overlap 0.667. Within each model, SHAP versus permutation gave 0.760 for the forest, 0.886 for the MLP and 0.634 for logistic regression. Permutation measures lost discrimination over 900 observations while SHAP summarizes probability contributions on 100. A ranking mismatch may reflect both the estimand and sampling. [Pairwise comparisons](../results/study/agreement.csv)

## Local behavior

| Model | Mean absolute Δp | Mean absolute ΔSHAP | Mean local rank correlation | noise_a ≥ 5 pp | noise_b ≥ 5 pp |
|---|---:|---:|---:|---:|---:|
| Forest | 0.0250 | 0.0071 | 0.933 | 2.0% | 0.6% |
| MLP | 0.0184 | 0.0060 | 0.954 | 0.8% | 2.4% |
| Logistic | 0.0103 | 0.0021 | 0.973 | 0.6% | 0% |

The last columns use absolute SHAP magnitude on 500 original observations per classifier. Prediction changes reflect sensitivity of the model itself. Attribution changes describe how its output is allocated, so a change in both cannot be attributed solely to an unstable explainer.

For seed 42 the expected probabilities were 0.40734, 0.39291 and 0.47285 respectively. On the first held-out row, masking noise_b changed the three predictions by +0.0573, +0.0151 and +0.0012. The rounded API example is a different input. [Masking](../results/study/masking.csv) · [Local SHAP](../results/study/shap.csv) · [Perturbations](../results/study/robustness.csv)

## Regression checks

Seed 17 matched the existing Mac grouped CSV byte for byte. The rounded API request reproduced 0.9016865686396937 and 0.9732922315597534. The original seed-42 Linux forest AUC was 0.949534 compared with 0.949390 here. Accuracy changed from 0.87333 to 0.87111, two fewer correct cases out of 900. The MLP AUC matched to six decimals. Repeated Mac fits and a serialization round trip reproduced the Mac probabilities. Platform-dependent tree fitting is plausible, but the precise cause was not isolated. The archived Linux files remain available separately.
