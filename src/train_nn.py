"""Train and evaluate the classical network on MNIST.

Example (best thesis configuration, Table 7.3):

    python src/train_nn.py --hidden 480 --activation relu --epochs 10 --trials 100

Each trial re-initialises the network with a different seed; the script prints the
mean and standard deviation of the test accuracy and appends one row per
configuration to ``--out``.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from data import NUM_CLASSES, NUM_INPUTS, make_loaders
from models import MLP, count_parameters
from utils import append_row, get_device, set_seed


def run_trial(args, seed, device):
    generator = set_seed(seed)
    train_loader, test_loader = make_loaders(args.batch_size, args.data_dir, generator)
    model = MLP(NUM_INPUTS, args.hidden, NUM_CLASSES, args.activation).to(device)
    criterion = nn.CrossEntropyLoss()
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    start = time.perf_counter()
    model.train()
    for epoch in range(args.epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        if args.verbose:
            print(f"  epoch {epoch + 1}/{args.epochs}  loss {loss.item():.4f}")
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()
            total += labels.size(0)
    infer_time = time.perf_counter() - start

    return 100 * correct / total, count_parameters(model), train_time, infer_time


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hidden", type=int, nargs="+", default=[480], help="hidden layer sizes")
    p.add_argument("--activation", nargs="+", default=["relu"],
                   help="relu | tanh | leaky_relu | sigmoid (one value, or one per layer)")
    p.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--trials", type=int, default=1, help="independent runs (thesis: 100)")
    p.add_argument("--seed", type=int, default=0, help="seed of the first trial")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results/runs/nn.csv")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    if len(args.activation) == 1:
        args.activation = args.activation[0]

    device = get_device()
    print(f"Device: {device} | NN hidden={args.hidden} act={args.activation} epochs={args.epochs}")

    accs, train_times, infer_times = [], [], []
    for t in range(args.trials):
        acc, n_params, tt, it = run_trial(args, args.seed + t, device)
        accs.append(acc); train_times.append(tt); infer_times.append(it)
        print(f"trial {t + 1}/{args.trials}: accuracy {acc:.2f}%  (train {tt:.1f}s)")

    print(f"\nMean accuracy {np.mean(accs):.2f}% +/- {np.std(accs):.2f} over {args.trials} trial(s)")
    append_row(args.out, {
        "model": "NN", "hidden_sizes": args.hidden, "activation": args.activation,
        "optimizer": args.optimizer, "lr": args.lr, "epochs": args.epochs,
        "batch_size": args.batch_size, "num_params": n_params, "trials": args.trials,
        "mean_accuracy": np.mean(accs), "std_accuracy": np.std(accs),
        "mean_train_time_s": np.mean(train_times), "mean_inference_time_s": np.mean(infer_times),
        "accuracies": [round(a, 2) for a in accs],
    })


if __name__ == "__main__":
    main()
