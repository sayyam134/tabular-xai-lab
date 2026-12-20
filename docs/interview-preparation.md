# Interview preparation

## A short explanation

“I used a synthetic classification task to ask whether two accurate models rely on the same inputs. I added a noisy copy of one signal and compared a forest, a PyTorch MLP and logistic regression on matched splits. The forest and MLP agreed on their top three permutation features. Shuffling the signal and its proxy together revealed a much larger extra AUC loss for the forest. I checked probability-space SHAP reconstruction, repeated the analysis across five seeds and measured local sensitivity. The conclusions apply to these fitted models and perturbations.”

## Twenty technical questions

1. **Why generate data?** In data.py the score contains a linear term, an interaction and a centered square. I know the two controls are absent from that rule. That lets me detect local reliance on irrelevant inputs.
2. **Why choose a random forest?** Threshold splits can capture nonlinearities and interactions without feature engineering. Averaging 160 trees reduces individual-tree variation. A minimum leaf size of four constrains small leaves.
3. **Why use a PyTorch MLP?** It provides a different way to learn interactions. In models.network six inputs pass through 32 and 16 hidden units with ReLU activations and one output logit. Without nonlinear activations these linear layers would collapse into one affine map.
4. **What does logistic regression add?** It provides a baseline with additive log-odds. The original six inputs do not explicitly encode b × c or c². Correlation also makes individual coefficients harder to interpret.
5. **How does backpropagation work here?** train_mlp clears prior gradients, computes a batch loss and calls backward. Autograd applies the chain rule through the linear and ReLU layers. The optimizer then updates parameters using those gradients.
6. **Why BCEWithLogitsLoss?** It combines sigmoid and binary cross-entropy in a numerically stable computation. Feeding already-sigmoided values would apply the transformation twice. Neural.__call__ applies sigmoid for inference.
7. **Why AdamW?** It uses estimates of first and second gradient moments to adapt update sizes and applies weight decay separately. The preserved learning rate is 0.003 with batches of 128. This project did not optimize those choices.
8. **How do you avoid leakage?** Split before fitting StandardScaler. Compute medians and sample the SHAP reference from training rows only. Keep hyperparameters fixed. A future tuning workflow should reserve validation rows from training.
9. **Why scale the MLP inputs?** Standardization centers and rescales inputs for optimization. Neural stores the fitted scaler for future rows. Tree splits use raw values because order is what matters to a threshold.
10. **What does ROC-AUC mean?** It estimates the probability a positive receives a higher score than a negative, counting ties as half. It measures ordering. Brier score and calibration curves separately assess probability quality.
11. **How does permutation importance work?** sensitivity.permutation_scores measures original minus shuffled test AUC. The same changed input goes to every classifier. A negative drop means the shuffle improved the measured AUC.
12. **Why use a paired group shuffle?** Moving signal_a and proxy_a with one row order preserves their relationship. Reusing that order for the single-column control makes a within-repeat difference possible. On seed 17 the forest lost 0.3131 jointly and 0.1244 for the signal alone.
13. **Why can correlation hide reliance?** A model may still infer a signal from its proxy after one column changes. Single-column perturbations can also generate implausible combinations, so the bias need not always point in one direction.
14. **What is a SHAP value?** It averages a feature’s marginal contribution across coalitions with Shapley weights. Here base probability plus six contributions reconstructs the positive-class probability within 1e-5.
15. **Why use two SHAP algorithms?** TreeExplainer exploits the forest structure. ExactExplainer can evaluate all 64 coalitions for the MLP and logistic model through their probability functions. This keeps output units aligned and becomes expensive with many features.
16. **How does masking differ from SHAP?** Masking measures the effect of one specific replacement with the training median. SHAP averages marginal contributions over coalitions and background rows. A negative masking change means the replacement lowered the prediction.
17. **How do you assess explanation stability?** study.py compares rank SDs across seeds and separates training randomness from regeneration. It also measures local rank correlation, top-three overlap, attribution change and probability change after matched perturbations.
18. **How are models persisted?** artifacts.py stores the sklearn models and scaler with skops, Torch weights separately and metadata as JSON. It reconstructs the network in evaluation mode and rejects incompatible configurations. Use trusted local artifacts only.
19. **What happens on an API request?** FastAPI lifespan prepares models once. Pydantic validates the six named values. Inputs.row enforces the feature order. The selected predictors return probabilities and the explanation routes use cached training references.
20. **What would you investigate next?** Vary the proxy noise, compare conditional and marginal explanations, add an interaction-aware linear baseline and repeat background sampling. These would test whether the observed differences depend on this generator or reference choice.
