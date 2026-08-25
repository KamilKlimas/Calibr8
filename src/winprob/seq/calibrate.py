import torch


def fit_temperature(
    logits: torch.Tensor,
    y_true: torch.Tensor,
    lr: float = 0.01,
    steps: int = 100,
) -> torch.Tensor:
    """Fits the scalar temperature that minimises log loss on the given logits.

    The optimised parameter is log(T) rather than T, which keeps the temperature
    positive without needing a constraint. T > 1 means the model was overconfident,
    and dividing by it cools the probabilities back toward the base rate.
    """
    logits = logits.detach().float()
    y_true = y_true.detach().float()

    log_temperature = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.Adam([log_temperature], lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    for _ in range(steps):
        optimizer.zero_grad()
        temperature = torch.exp(log_temperature)
        loss = loss_fn(logits / temperature, y_true)
        loss.backward()
        optimizer.step()

    return torch.exp(log_temperature).detach()


def fit_fold_temperatures(
    fold_logits: list[torch.Tensor],
    fold_targets: list[torch.Tensor],
    lr: float = 0.01,
    steps: int = 100,
) -> list[float]:
    """One temperature per fold, each fitted on the other folds' logits.

    Fold i never contributes a label to T[i], so applying T[i] to fold i keeps
    calibration out-of-fold in the same sense the model already is.
    """
    if len(fold_logits) != len(fold_targets):
        raise ValueError(
            f"Logit/target fold count mismatch (Fail-Loud): "
            f"{len(fold_logits)} vs {len(fold_targets)}."
        )

    n_folds = len(fold_logits)
    temperatures = []

    for i in range(n_folds):
        rest_logits = torch.cat([fold_logits[j] for j in range(n_folds) if j != i])
        rest_targets = torch.cat([fold_targets[j] for j in range(n_folds) if j != i])
        temperature = fit_temperature(rest_logits, rest_targets, lr=lr, steps=steps)
        temperatures.append(temperature.item())

    return temperatures
