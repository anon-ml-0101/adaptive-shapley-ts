import contextlib
import io
import numpy as np
import shap

from explanations.kernelshap_adaptive_v1 import partition_setup


def balanced_linkage(n):
    """
    Linkage matrix of a balanced binary tree over n contiguous leaves.
    """

    rows = []

    def build(lo, hi):
        if hi - lo == 1:
            return lo
        middle = (lo + hi) // 2
        a, b = build(lo, middle), build(middle, hi)
        rows.append([a, b, float(hi - lo), hi - lo])
        return n + len(rows) - 1

    build(0, n)
    return np.array(rows, float)


def owen_values(predict, x, background, max_evals, output_index):
    """
    PartitionExplainer on one instance; returns (values, rows
    evaluated by predict).
    """

    counter = {"rows": 0}

    def counted(X):
        counter["rows"] += len(X)
        return predict(X)

    masker = shap.maskers.Partition(background, clustering=balanced_linkage(len(x)))
    explainer = shap.PartitionExplainer(counted, masker)
    with contextlib.redirect_stdout(io.StringIO()):
        explanation = explainer(x[None, :], max_evals=int(max_evals), silent=True)
    return np.asarray(explanation.values[0])[:, output_index], counter["rows"]


def partition_timesteps(setup, sample_index, budget):
    """
    Owen values per timestep for the predicted class, max_evals set so
    that max_evals x 20 <= budget.
    """

    x = setup["X_test_shap"][sample_index]
    output_index = int(np.argmax(setup["predict"](x[None, :])[0]))
    max_evals = budget // len(setup["background"])
    values, rows = owen_values(setup["predict"], x, setup["background"], max_evals, output_index)
    return {"values": values, "total_evaluations": rows, "max_evals": max_evals}


def partition_grouped(setup, sample_index, assignment, max_evals):
    """
    Owen values of the grouped game (binary group features, all-ones
    instance, all-zeros background, the group masking wrapper).
    Returns (values, model evaluations).
    """

    explained = partition_setup(setup, sample_index, np.asarray(assignment))
    ones = explained["X_test_shap"][sample_index]
    output_index = int(np.argmax(setup["predict"](setup["X_test_shap"][sample_index][None, :])[0]))
    explained["evaluation_counter"]["count"] = 0
    values, _ = owen_values(explained["predict"], ones, explained["background"], max_evals, output_index)
    return values, explained["evaluation_counter"]["count"]
