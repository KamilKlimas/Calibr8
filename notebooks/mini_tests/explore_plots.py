import numpy as np

from winprob.eval.plots import plot_reliability

rng = np.random.default_rng(0)

p = rng.uniform(0, 1, size=20000)
y = rng.binomial(1, p)
plot_reliability(y, p, save_path="scratch_calibrated.png")

p_over = np.clip((p - 0.5) * 2 + 0.5, 0, 1)
plot_reliability(y, p_over, save_path="scratch_overconfident.png")
