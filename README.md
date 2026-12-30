# Meta-Distribution-Based Ensemble Sampler (MDSampler)

MDSampler tackles semi-supervised binary classification with an imbalanced labeled set. It discretizes prediction confidence and diversity into a two-dimensional distribution, then uses it to undersample majority examples and select pseudo-labeled examples for a cascade of classifiers. An optional interpolation step refines the selected pseudo-positive examples.

![MDSampler method overview](Method.png)

**Paper** · [Meta-distribution-based ensemble sampler for imbalanced semi-supervised learning](https://doi.org/10.1016/j.patcog.2025.111552) · *Pattern Recognition*, 2025

## Installation

Install directly from GitHub.

```bash
python -m pip install "git+https://github.com/CUHKSZ-NING/MDSampler.git"
```

For a local checkout, run this command from the repository root.

```bash
python -m pip install '.'
```

## Quickstart

```python
import random

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from md_sampler import MDSampler

random.seed(7)
np.random.seed(7)

X, y = make_classification(
    n_samples=300, n_features=10, n_informative=6,
    weights=[0.75, 0.25], random_state=7,
)
X_train, X_test, y_train, _ = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=7,
)
unlabeled = np.random.default_rng(7).choice(len(y_train), size=48, replace=False)
y_train[unlabeled] = -1
model = MDSampler(
    base_estimator=LogisticRegression(max_iter=500),
    feature_ranker=None,
    k_sup=3, k_semi=3,
    adaptive_instance_interpolation=False,
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)
print(predictions.shape, probabilities.shape)
```

Existing scripts can still use `from MDSampler import MDSampler`.

## Inputs and outputs

- `X` is a dense numeric array. `y` is one-dimensional, with `-1` for an unlabeled sample, `0` for the majority class, and `1` for the minority class.
- `predict(X)` returns class labels. `predict_proba(X)` returns an array of shape `(n_samples, 2)`, with columns for classes `0` and `1`.
- `base_estimator` must support `fit` and `predict_proba`. `k_sup` and `k_semi` control the number of supervised and semi-supervised rounds. `w` controls the number of bins per axis in the sampling histogram.
- To use adaptive interpolation, supply a callable `feature_ranker(X_labeled, y_labeled, alpha=0.5, supervision=True, verbose=False)` that returns `(ranked_features, weights)`, with one nonnegative weight per input feature. The Quickstart disables interpolation and passes `None`.

## Reproducing the paper

The repository provides the [classifier](MDSampler.py), the [method figure](Method.pdf), and [AUPRC plots](AUPRC.png). The figure below shows the Two Moons experiment described in the paper. The Quickstart uses a separate synthetic binary classification problem.

![Decision boundaries and AUPRC on the imbalanced Two Moons datasets](Result.png)

## Citation

```bibtex
@article{ning2025meta,
  title = {Meta-distribution-based ensemble sampler for imbalanced semi-supervised learning},
  author = {Ning, Zhihan and Guo, Chaoxun and Zhang, David},
  journal = {Pattern Recognition},
  year = {2025},
  volume = {164},
  pages = {111552},
  doi = {10.1016/j.patcog.2025.111552}
}
```

## License

[MIT](LICENSE)
