import torch

from winprob.seq.dataset import FEATURE_COLUMNS
from winprob.seq.model import SequenceModel


def test_model_is_causal():
    torch.manual_seed(0)

    batch = 1
    T = 20
    F = len(FEATURE_COLUMNS)
    t = 10

    x_original = torch.randn(batch, T, F)
    x_modified = x_original.clone()

    x_modified[:, t + 1 :, :] = torch.randn_like(x_modified[:, t + 1 :, :])

    lenghts = torch.tensor([T] * batch)

    model = SequenceModel(input_size=F, hidden_size=64, num_layers=1)

    model.eval()

    with torch.no_grad():
        output_original = model(x_original, lenghts)
        output_modified = model(x_modified, lenghts)

    assert torch.allclose(
        output_original[:, : t + 1], output_modified[:, : t + 1], atol=1e-6
    ), "Model is not causal: prefix changed after modifying future inputs"

    assert not torch.allclose(
        output_original[:, t + 1 :], output_modified[:, t + 1 :], atol=1e-6
    ), "Future outputs should usually change when future inputs change"
