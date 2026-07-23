from winprob.eval.metrics import brier_decomposition, compute_metrics

y_true = [0, 1, 1, 0]
y_prob = [0.1, 0.9, 0.8, 0.2]
print(compute_metrics(y_true, y_prob))
print(brier_decomposition(y_true, y_prob))

y_prob_zle = [0.9, 0.1, 0.2, 0.8]
print(compute_metrics(y_true, y_prob_zle))
print(brier_decomposition(y_true, y_prob_zle))
