# Experimental protocol

## Data and models

See [data.py](../tabular_xai/data.py) for the exact draw order. Generate 3,600 rows from independent standard normal variables. Replace column four with a + N(0, 0.2²). The label is one when 1.4a + 1.7bc + 0.65(c² − 1) + N(0, 0.65²) exceeds zero. Neither noise control appears in this rule. The proxy is statistically informative through a even though it has no direct term.

Stratify by the binary label, keeping 25% for testing. Fit the 160-tree forest (minimum leaf size four) and L2 logistic regression on raw training inputs. Fit StandardScaler on training data for the 6 → 32 → 16 → 1 ReLU MLP. Run 25 epochs with shuffled batches of 128, AdamW at 0.003 and binary cross-entropy on logits. Use one CPU thread for Torch, seeded initialization and a seeded loader. Use sigmoid at inference. Settings and the 0.5 threshold are fixed with no test-based selection.

Metrics include ROC-AUC, average precision, mean squared probability error (Brier), accuracy, precision, recall, F1 and counts of true negatives, false positives, false negatives and true positives. Calibration uses ten equal-width bins. The training loss is weighted by batch size.

## Sensitivity and attribution

**Permutation.** Subtract shuffled test ROC-AUC from original test ROC-AUC. For each feature, pass identical shuffled matrices to all classifiers. Report the mean and sample SD over 12 shuffles. In the separate paired analysis, reuse one row order per repeat across signal, proxy, joint and noise_a. Joint shuffling preserves each observed pair. Compute joint minus signal within repeat before taking means and SDs. The two procedures consume random draws differently, so some individual estimates differ. Retain negative drops.

**Masking.** On one observation replace feature j with its training median. Report masked minus original probability and its absolute value. A positive change means the replacement raised the predicted probability. The six changes need not sum to a prediction.

**SHAP.** All attributions explain P(Y=1) on the original probability scale. The expected value is that classifier's mean prediction on 32 training observations drawn without replacement with the data seed. Each coalition fixes the present features and fills missing coordinates from a common background row, then averages predictions. This preserves relationships within the missing block while breaking those across the boundary. The procedure does not estimate a conditional distribution.

The forest uses interventional TreeExplainer with the positive-class slice of the binary output. Tree-specific computation grows with the number of background rows and tree complexity. For both logistic regression and the MLP, ExactExplainer enumerates up to 2⁶ = 64 coalitions, about 2,048 hybrid rows per observation before optimizations. This avoids comparing log-odds with probabilities. Enumeration is exponential in the number of columns. Exact enumeration still uses a finite empirical background.

For every explanation, require |base + Σφ − predicted probability| ≤ 0.00001 with zero relative tolerance. This allows float32 inference and numerical accumulation. Raise an error on failure. Global importance averages |φ| over the first 100 unperturbed held-out rows. Each dependence plot displays signal_a against its attribution. Waterfalls use test row zero. The six SHAP columns in shap.csv represent contributions, not feature values.

## Stability design

Run seeds 17, 42, 73, 101 and 202. In the training design only model randomness changes. Data, split, shuffle orders, background and perturbations stay at the seed-42 settings. In the resampled design the training and data seeds move together. This includes split and explanation sampling variation. The shared seed-42 fit occurs once in computation and once in each design's table. Analyze the designs separately.

Sort global scores descending and compare methods within a model and models within a method. Spearman is Pearson correlation of average ranks. If ranks are constant the correlation is undefined. Top-three overlap is intersection size divided by three, with feature order breaking ties. Report mean and sample SD of feature scores and ranks across seeds.

For each of 100 held-out inputs draw one independent Gaussian perturbation per coordinate with SD 0.05 times the training SD. Reuse the same perturbations across models. Compare absolute probability movement, mean absolute change in the six signed SHAP values, and agreement of absolute attribution ranks. The perturbation seed is data seed + 2, and the shuffle seed is data seed + 1. For each noise variable record the fraction of original explanations reaching |φ| ≥ 0.05, a descriptive five-percentage-point cutoff. Aggregate local statistics within seed before summarizing across seeds.
