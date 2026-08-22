"""Calibration plots.

The visual counterpart to `winprob.eval.metrics`: the numbers say how badly
calibrated a model is, the reliability diagram says where.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy.typing as npt
from sklearn.calibration import calibration_curve


def plot_reliability(
    y_true: npt.ArrayLike,
    y_prob: npt.ArrayLike,
    n_bins: int = 10,
    save_path: str | Path | None = None,
) -> None:
    """Draws a reliability diagram against the perfect-calibration diagonal.

    Bins are uniform over [0, 1], unlike `brier_decomposition`, which bins over the
    observed range. Empty bins produce no point, so the line can have fewer than
    `n_bins` markers.

    Args:
        y_true: Labels, 0 or 1.
        y_prob: Predicted probability of class 1.
        n_bins: Number of bins along the x axis.
        save_path: Where to write a PNG. Without it the figure is shown instead,
            which blocks until the window is closed. Either way the figure is
            closed afterwards, so repeated calls do not pile up.
    """
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)

    plt.figure()
    plt.plot(prob_pred, prob_true, marker="o", label="Model")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfectly calibrated")
    plt.xlabel("Predicted Probability")
    plt.ylabel("True frequency")
    plt.legend()
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()
