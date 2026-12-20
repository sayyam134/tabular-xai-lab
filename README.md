# Tabular XAI Lab

**Do two classifiers that score well rely on the same inputs?** This small CPU experiment compares a PyTorch neural network with a scikit-learn random forest, then checks which inputs each relies on across a held-out dataset and for a single prediction.

## Run it

Use Python 3.12. No data download, GPU, or credentials are needed. From this directory:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
python -m unittest -v
```

On Linux, for a smaller install, you can install the PyTorch CPU wheel first: `python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0`. Then install the remaining requirements as above. The recorded run used Linux with a CPU wheel; macOS itself was not tested.

## Experiment design

- **Data:** 3,600 generated rows, no real or patient data. The target is whether `1.4*a + 1.7*b*c + 0.65*(c² - 1) + noise` is positive. A fourth input is a noisy copy of `a`; two others are independent noise. This gives us a known signal, a correlated proxy, and negative controls.
- **Training:** Both models use the same stratified 75/25 split. The PyTorch MLP learns with AdamW and [BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.8/generated/torch.nn.BCEWithLogitsLoss.html); its scaler is fit only on the training rows. The forest uses unscaled inputs. Settings were fixed for this demonstration, with no test-set tuning.
- **Global explanation:** Shuffle each test feature 12 times and measure the drop in ROC-AUC. Both models get the same shuffled inputs. The CSV’s standard deviation describes variation across shuffles, not uncertainty across datasets.
- **Local explanation:** For one fixed test row (index 0), replace each input in turn with its training median. Record the change in predicted probability. This shows what the model does when one input is replaced, not what would happen in the real world.

## Results

Verified on a CPU with seed 42, using 2,700 training rows and 900 test rows:

| Model | ROC-AUC | Accuracy | F1 |
| --- | ---: | ---: | ---: |
| Random forest | 0.950 | 0.873 | 0.859 |
| PyTorch MLP | 0.972 | 0.907 | 0.899 |

Shuffling `signal_c` cost the MLP 0.246 ROC-AUC on average. Its two noise columns had near-zero average effects. On the fixed test example, masking `signal_c` lowered the predicted positive-class probability from 0.974 to 0.793. The forest’s `noise_b` had nearly zero average effect, yet masking it changed this one prediction by about 6 percentage points. That is why a dataset-wide ranking and a single prediction answer different questions.

**Limits:** One synthetic task and one test split are not evidence that the MLP will beat the forest elsewhere. Single-column shuffling and median masking can produce unusual combinations of correlated features. A low score for the proxy does not show it is irrelevant, and feature sensitivity is not a causal explanation.

## Files

- `experiment.py`: data generation, model training, explanations, and command-line entry point.
- `test_experiment.py`: automated tests covering split isolation, masking, repeatable training, and output generation.
- `results/`: `metrics.json`, `permutation_importance.csv`, and `local_sensitivity.csv` from the verified run. A repeat run on the same environment produced identical files.

## Stage 2: Can a correlated feature hide model reliance?

The seed-42 reference run gave these mean ROC-AUC drops across 12 paired shuffles:

| Model | Signal alone | Proxy alone | Signal + proxy | Noise control |
| --- | ---: | ---: | ---: | ---: |
| Random forest | 0.160 | 0.015 | 0.312 | 0.002 |
| PyTorch MLP | 0.243 | 0.015 | 0.268 | <0.001 in magnitude |

In this split the forest's drop increased more than the neural net's when the proxy was shuffled along with the signal. A small proxy-only drop therefore did not capture everything the correlated pair contributed. Check whether the same pattern appears when you change the seed.

Before you run it, make a prediction: **Will shuffling signal_a and proxy_a together cost more ROC-AUC than shuffling signal_a by itself?** Use the same held-out rows and the same row permutation per repeat for each comparison. For the joint shuffle, move both columns together so each signal–proxy pair stays intact.

```sh
python grouped_importance.py --seed 17 --out runs/grouped-17
```

Look at `runs/grouped-17/summary.csv`. Compare `signal_a`, `proxy_a`, `signal_a+proxy_a`, and the noise control `noise_a` for each model. The `joint_minus_signal_alone` row is the paired difference within each shuffle, not the sum of the two individual scores. The detailed CSV contains each repeated measurement; baseline AUCs are in experiment.json. Seed 42 is bundled under `results/grouped/` as a reference.

Write three lines in your own words: your prediction, what seed 17 showed, and one limitation. The main limitation is that the joint shuffle preserves correlation *within* the pair, not associations with other inputs or the target. These are model sensitivity results on synthetic data, not causal or clinical evidence.

**Read further:** [Permutation importance with correlated features (scikit-learn)](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html). This project uses a joint shuffle to ask a different question from removing correlated inputs before training.
