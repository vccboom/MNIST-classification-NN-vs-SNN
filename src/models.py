"""Fully connected classical (MLP) and spiking (LIF) networks.

Both models share the same topology ``784 -> hidden_sizes -> 10`` and therefore the
same number of trainable parameters (381,610 for one hidden layer of 480 units), so
that differences in accuracy come from the neuron model and the input encoding only.
"""
from typing import Sequence, Union

import snntorch as snn
import torch
import torch.nn as nn

ACTIVATIONS = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "leaky_relu": nn.LeakyReLU,
    "sigmoid": nn.Sigmoid,
}


class MLP(nn.Module):
    """Classical feed-forward network.

    ``activation`` may be a single name (used in every hidden layer) or one name per
    hidden layer. The softmax is applied implicitly by ``nn.CrossEntropyLoss``.
    """

    def __init__(
        self,
        num_inputs: int,
        hidden_sizes: Sequence[int],
        num_outputs: int,
        activation: Union[str, Sequence[str]] = "relu",
    ):
        super().__init__()
        if isinstance(activation, str):
            activation = [activation] * len(hidden_sizes)
        if len(activation) != len(hidden_sizes):
            raise ValueError("Need one activation per hidden layer.")
        unknown = set(activation) - set(ACTIVATIONS)
        if unknown:  # fail loudly instead of silently falling back to ReLU
            raise ValueError(f"Unknown activation(s) {unknown}; choose from {list(ACTIVATIONS)}")

        layers = []
        in_features = num_inputs
        for width, act in zip(hidden_sizes, activation):
            layers += [nn.Linear(in_features, width), ACTIVATIONS[act]()]
            in_features = width
        layers.append(nn.Linear(in_features, num_outputs))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpikingMLP(nn.Module):
    """Spiking network of leaky integrate-and-fire (LIF) neurons.

    Each layer is ``Linear -> snn.Leaky``. The membrane update implemented by
    snnTorch is ``U[t+1] = beta * U[t] + W X[t+1] - S[t] * threshold``
    (reset by subtraction). Gradients through the spike non-linearity use
    snnTorch's default arctan surrogate.

    ``forward`` expects spike trains of shape ``[num_steps, batch, num_inputs]`` and
    returns the output spikes and output membrane potentials, both of shape
    ``[num_steps, batch, num_outputs]``.
    """

    def __init__(
        self,
        num_inputs: int,
        hidden_sizes: Sequence[int],
        num_outputs: int,
        beta: float = 0.95,
    ):
        super().__init__()
        sizes = [num_inputs, *hidden_sizes, num_outputs]
        self.fc_layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.lif_layers = nn.ModuleList(snn.Leaky(beta=beta) for _ in self.fc_layers)

    def forward(self, x: torch.Tensor):
        mems = [lif.init_leaky() for lif in self.lif_layers]
        spk_rec, mem_rec = [], []

        for step in range(x.shape[0]):
            cur = x[step]
            for i, (fc, lif) in enumerate(zip(self.fc_layers, self.lif_layers)):
                cur, mems[i] = lif(fc(cur), mems[i])  # spikes feed the next layer
            spk_rec.append(cur)
            mem_rec.append(mems[-1])

        return torch.stack(spk_rec), torch.stack(mem_rec)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
