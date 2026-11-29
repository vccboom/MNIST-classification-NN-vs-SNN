"""Train and evaluate the spiking network on MNIST with rate or latency coding.

Examples (best thesis configurations, Table 7.3):

    python src/train_snn.py --encoding rate    --hidden 480 --steps 15 --epochs 2  --trials 100
    python src/train_snn.py --encoding latency --hidden 480 --steps 30 --epochs 10 --trials 100

Training: cross-entropy applied to the output membrane potential at every time step
and summed over time (Section 5.5.2 of the thesis), surrogate gradients through the
spike function, Adam optimiser.
Prediction: the output neuron with the most spikes (rate decoding).
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from snntorch import spikegen

from data import NUM_CLASSES, NUM_INPUTS, make_loaders
from models import SpikingMLP, count_parameters
from utils import append_row, get_device, set_seed

ENCODERS = {"rate": spikegen.rate, "latency": spikegen.latency}


def encode(images, encoding, num_steps):
    """[batch, 784] in [0, 1]  ->  spike trains [num_steps, batch, 784]."""
    return ENCODERS[encoding](images, num_steps=num_steps)


def run_trial(args, seed, device):
    generator = set_seed(seed)
    train_loader, test_loader = make_loaders(args.batch_size, args.data_dir, generator)
    net = SpikingMLP(NUM_INPUTS, args.hidden, NUM_CLASSES, beta=args.beta).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999))

    start = time.perf_counter()
    net.train()
    for epoch in range(args.epochs):
        for images, labels in train_loader:
            spikes = encode(images, args.encoding, args.steps).to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            _, mem_rec = net(spikes)
            loss = sum(criterion(mem_rec[t], labels) for t in range(args.steps))
            loss.backward()
            optimizer.step()
        if args.verbose:
            print(f"  epoch {epoch + 1}/{args.epochs}  loss {loss.item():.4f}")
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    net.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            spikes = encode(images, args.encoding, args.steps).to(device)
            labels = labels.to(device)
            spk_rec, _ = net(spikes)
            correct += (spk_rec.sum(dim=0).argmax(1) == labels).sum().item()
            total += labels.size(0)
    infer_time = time.perf_counter() - start

    return 100 * correct / total, count_parameters(net), train_time, infer_time


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoding", choices=list(ENCODERS), required=True)
    p.add_argument("--hidden", type=int, nargs="+", default=[480], help="hidden layer sizes")
    p.add_argument("--steps", type=int, default=25, help="simulation time steps")
    p.add_argument("--beta", type=float, default=0.95, help="membrane decay rate")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--trials", type=int, default=1, help="independent runs (thesis: 100)")
    p.add_argument("--seed", type=int, default=0, help="seed of the first trial")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results/runs/snn.csv")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    device = get_device()
    print(f"Device: {device} | SNN ({args.encoding}) hidden={args.hidden} "
          f"steps={args.steps} epochs={args.epochs}")

    accs, train_times, infer_times = [], [], []
    for t in range(args.trials):
        acc, n_params, tt, it = run_trial(args, args.seed + t, device)
        accs.append(acc); train_times.append(tt); infer_times.append(it)
        print(f"trial {t + 1}/{args.trials}: accuracy {acc:.2f}%  (train {tt:.1f}s)")

    print(f"\nMean accuracy {np.mean(accs):.2f}% +/- {np.std(accs):.2f} over {args.trials} trial(s)")
    append_row(args.out, {
        "model": f"SNN-{args.encoding}", "hidden_sizes": args.hidden, "num_steps": args.steps,
        "beta": args.beta, "lr": args.lr, "epochs": args.epochs, "batch_size": args.batch_size,
        "num_params": n_params, "trials": args.trials,
        "mean_accuracy": np.mean(accs), "std_accuracy": np.std(accs),
        "mean_train_time_s": np.mean(train_times), "mean_inference_time_s": np.mean(infer_times),
        "accuracies": [round(a, 2) for a in accs],
    })


if __name__ == "__main__":
    main()
