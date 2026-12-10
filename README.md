# Negative Attribution Replication

Replication code for **"What's Missing Matters: Negative Attribution for Explainable Classification"**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KentonWhite/negative-attribution-replication/blob/main/negative_attribution_replication.ipynb)

## Contents

The notebook reproduces the data behind Tables I-IV of the paper for LIME, SHAP, CEM, FLEX and the trained network:

| Section | Data |
|---|---|
| Precision and recall (Table I) | Iris, Wine, Wisconsin BC, Digits, Mice Protein, Anuran, Avila, 20 Newsgroups, CIFAR-10, Covtype, Two Moons, Circles |
| Negative network response (Table II) | the same twelve datasets, every (class, feature) pair |
| Synthetic data (Table III) | three clusters, five proxy separations, 100 seeds each |
| Sentiment (Table IV) | SST-5 with the sentiment feature |

A scikit-learn `MLPClassifier` is trained on the true labels of a stratified half of each dataset. FLEX is fit to the network's own predictions;
LIME, SHAP and CEM explain the network one instance at a time. Each is scored against the network's predictions, and the network's response to
each feature is recorded alongside. Per-seed results are written to `results/`.

## Running

Click the **Open in Colab** badge above, then **Runtime → Run all**.

No local installation required. The first cell installs `lime` and `shap`. CEM is run by a lightweight NumPy implementation of its algorithm,
for speed; setting `USE_OFFICIAL_CEM = True` uses the official implementation (`alibi` 0.9.6) instead, which needs TensorFlow 2.14 and so
Python 3.11: the notebook then installs it in its own Python 3.11 environment with `uv` and runs it there as a worker process.
Anuran, Avila, CIFAR-10 and
SST-5 are downloaded from their public sources. 20 Newsgroups, CIFAR-10 and Covtype are the slow steps; remove them from `DATASETS_TO_RUN` for a
quick run.

## Protocol

50/50 stratified split, 5 seeds (Tables I and II), 100 seeds per separation (Table III), 3 seeds (Table IV), mean ± std.

## Dependencies

`numpy pandas scikit-learn lime shap`; for the official CEM (optional), `alibi[tensorflow]==0.9.6` with `tensorflow==2.14.1` under Python 3.11 (installed by the notebook)
