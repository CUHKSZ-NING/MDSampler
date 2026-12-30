import unittest

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from md_sampler import MDSampler


class SamplerTests(unittest.TestCase):
    def test_refit_perfect_confidence_and_scarce_negatives(self):
        model = MDSampler(DecisionTreeClassifier(), lambda X, y, **kw: (None, np.ones(X.shape[1])),
                          k_sup=1, k_semi=1)
        for n in (4, 3):
            X = np.array([[0]] * n + [[1]] * 4)
            y = np.array([0] * n + [1, 1, -1, -1])
            with np.errstate(divide="raise", invalid="raise"):
                model.fit(X, y)
            self.assertEqual(model.threshold, -1)
            self.assertEqual(model.threshold_, 1)
            self.assertEqual(np.shape(model.confidence_N), (1, n))
            counts = model.estimators[1].tree_.value[0, 0]
            np.testing.assert_allclose(counts / counts.sum(), [.5, .5])

    def test_voter_limit_is_per_call(self):
        class FixedModel:
            def __init__(self, p):
                self.p = p

            def predict_proba(self, X):
                return np.tile([1 - self.p, self.p], (len(X), 1))

        model = MDSampler(None, None)
        model.estimators = {0: FixedModel(0), 1: FixedModel(1)}
        np.testing.assert_allclose(model.predict_proba([[1]], n_voters=1), [[1, 0]])
        np.testing.assert_allclose(model.predict_proba([[1]]), [[.5, .5]])
