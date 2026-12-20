# Scope and limitations

- The generating equation deliberately rewards nonlinear models. A logistic model with engineered interactions would answer a different question. No hyperparameter search or validation-based selection was performed.
- Five seeds provide descriptive spreads. They do not establish equivalence, significance, clinical benefit or universal model superiority. Resampling changes several factors together. Training-only results condition on a single dataset.
- A proxy can be predictive through association. A fitted model may also use chance patterns in independent noise. Model sensitivity measures changes in the predictor. Attribution allocates an output relative to a background. Neither identifies effects of interventions in the world.
- Marginal shuffles, masking and interventional SHAP can create rare signal–proxy combinations. Joint shuffling preserves the pair internally but disconnects it from other inputs and the label.
- SHAP additivity checks arithmetic consistency. It cannot validate the reference distribution. Rankings involve only six features and can move when tiny effects exchange places.
- One perturbation per row and one scale do not describe worst-case robustness. The noise threshold is descriptive. Multiple scales, conditional perturbations and independent background draws would strengthen follow-up experiments.
- The API accepts inputs far outside typical Gaussian ranges. Bounds provide input hygiene only. This local demonstration lacks production authentication, rate limits and monitoring.
