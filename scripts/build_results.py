"""Build the clean result tables and the figures from the raw experiment logs.

    python scripts/build_results.py

Reads   results/raw/*.csv   (the files written by the original thesis scripts in
legacy/thesis_scripts, run on the CADS "Leo Atrox" cluster, 100 trials each)
Writes  results/*.csv and figures/*.png

See results/README.md for the meaning of each file and the known issues in the raw
logs that this script corrects or flags.
"""
import ast
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, FIG = ROOT / "results" / "raw", ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# ---------------------------------------------------------------- styling
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
EPOCH_COLORS = {1: "#84b9f3", 2: "#338ced", 5: "#1b64be", 10: "#0e3d7e"}  # ordinal blue ramp
MODEL_COLORS = ["#257de0", "#f47230", "#00b894"]                            # categorical 1-3
EPOCH_MARKERS = {1: "o", 2: "s", 5: "^", 10: "D"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
})


def parse_list(s):
    return ast.literal_eval(s) if isinstance(s, str) else s


# ------------------------------------------------- 1. NN preliminary grid
# resultados_experimentos_NN.csv has no activation column. Rows were written in the
# deterministic order of legacy/thesis_scripts/NN_pruebas_cluster.py, so the
# activation can be reconstructed. That script also had an indexing bug: the 2nd
# hidden layer reused activation_list[0], so mixed pairs actually ran (a, a).
def nn_grid():
    df = pd.read_csv(RAW / "resultados_experimentos_NN.csv")
    acts = ["relu", "tanh", "leaky_relu", "sigmoid"]
    act_sets = [[a] for a in acts] + [list(c) for c in itertools.combinations(acts, 2)]
    hidden = [[n] for n in range(32, 513, 32)] + \
             [[a, b] for a in [2, 4, 8, 16, 32, 64, 128, 256, 512] for b in [2, 4, 8, 16, 32, 64, 128, 256, 512]]
    order = [(h, a, opt, ep) for h in hidden for a in act_sets if len(a) == len(h)
             for opt, ep in itertools.product(["adam", "sgd"], [1, 2])]
    assert len(order) == len(df)
    for i, (h, a, opt, ep) in enumerate(order):  # sanity-check the reconstruction
        assert parse_list(df.hidden_sizes[i]) == h and df.optimizer[i] == opt and df.num_epochs[i] == ep
    df.insert(3, "activation_requested", [str(a) for _, a, _, _ in order])
    df.insert(4, "activation_effective", [str([a[0]] * len(a)) for _, a, _, _ in order])
    df.to_csv(OUT / "nn_grid_1-2_epochs.csv", index=False)
    return df


# ------------------------------------------- 2. NN activations, 5-10 epochs
# In NN_pruebas_mas_capas_epocas_cluster.py the activation was spelled "sigmoide",
# not found in the dictionary, and .get(..., ReLU) silently fell back to ReLU.
def nn_activations():
    df = pd.read_csv(RAW / "resultados_experimentos_mas_capas_NN.csv")
    req = df.activation_list.map(parse_list)
    df["activation_list"] = req.map(lambda a: str(["sigmoid" if x == "sigmoide" else x for x in a]))
    df.insert(4, "activation_effective",
              req.map(lambda a: str(["relu" if x == "sigmoide" else x for x in a])))
    df.insert(5, "valid", ~req.map(lambda a: "sigmoide" in a))
    df.rename(columns={"activation_list": "activation_requested"}).to_csv(
        OUT / "nn_activations_5-10_epochs.csv", index=False)
    return df


# The SNN grids were run twice, independently (100 trials each):
#   run A = "similaraNN"  (1-3 hidden layers, short simulations)
#   run B = "ganadora280" (+ "_200_ts" extension; 480 units, longer simulations)
# The thesis tables/figures use run B wherever it exists and run A otherwise
# (only RC with 5-10 steps and the multi-layer topologies). Both runs are kept in the
# clean file; column `used_in_thesis` marks the rows that feed the figures.
def snn(name, code):
    runs = [("A", f"resultados_experimentos_SNN{code}_similaraNN.csv"),
            ("B", f"resultados_experimentos_SNN{code}_ganadora280.csv")]
    if code == "RC":
        runs.append(("B", "resultados_experimentos_SNNRC_ganadora280_200_ts.csv"))
    df = pd.concat([pd.read_csv(RAW / f).assign(run=r) for r, f in runs], ignore_index=True)
    key = ["hidden_sizes", "num_epochs", "num_steps"]
    df = df.sort_values(key + ["run"])
    df["used_in_thesis"] = ~df.duplicated(key, keep="last")  # run B wins ties
    df.to_csv(OUT / name, index=False)
    return df[df.used_in_thesis]


def timing():
    rows = []
    for model, f in [("NN", "NN_tiempo.csv"), ("SNN-latency", "SNN_LC_tiempo.csv")]:
        d = pd.read_csv(RAW / f).iloc[0]
        rows.append({"model": model, "hidden_sizes": d.hidden_sizes, "epochs": d.num_epochs,
                     "num_steps": d.get("num_steps", "-"), "mean_accuracy": d.mean_accuracy,
                     "std_accuracy": d.std_accuracy,
                     "mean_train_time_s": d["mean_train_time(s)"],
                     "mean_inference_time_s": d["mean_inference_time(s)"]})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "timing.csv", index=False)
    return out


# ------------------------------------------------------------------ figures
def pick(df, **kw):
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k].astype(str) == str(v)
    return df[m]


def fig_summary(summary):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    labels = summary.label
    bars = ax.bar(labels, summary.mean_accuracy, yerr=summary.std_accuracy, width=0.55,
                  color=MODEL_COLORS, edgecolor="white", linewidth=2,
                  error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 4})
    for b, m, s in zip(bars, summary.mean_accuracy, summary.std_accuracy):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 0.15, f"{m:.2f}%", ha="center", color=INK)
    ax.set_ylim(92, 99)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Best configuration per network (mean ± sd, 100 runs)", loc="left", color=INK)
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "accuracy_summary.png")
    plt.close(fig)


def fig_activations(grid, acts):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    names = ["relu", "tanh", "leaky_relu", "sigmoid"]
    for ep in [1, 2, 5, 10]:
        ys = []
        for a in names:
            if ep <= 2:
                r = pick(grid, hidden_sizes=[480], optimizer="adam", num_epochs=ep, activation_requested=[a])
            else:
                r = pick(acts, hidden_sizes=[480], optimizer="adam", num_epochs=ep, activation_list=[a])
                r = r[r.valid]
            ys.append(r.mean_accuracy.iloc[0] if len(r) else float("nan"))
        ax.plot(names, ys, color=EPOCH_COLORS[ep], marker=EPOCH_MARKERS[ep], label=f"{ep} epoch{'s' * (ep > 1)}")
    ax.set_xlabel("Activation function")
    ax.set_ylabel("Mean test accuracy (%)")
    ax.set_title("Classical NN, 1 hidden layer of 480 units", loc="left", color=INK)
    ax.legend(title="Epochs", loc="lower left")
    ax.annotate("sigmoid at 5/10 epochs not run\n(see results/README.md)", xy=(2.8, 97.35),
                ha="center", fontsize=8, color=INK_2)
    fig.savefig(FIG / "nn_activation_vs_epochs.png")
    plt.close(fig)


def fig_steps(df, title, fname):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    d = pick(df, hidden_sizes=[480])
    for ep in [1, 2, 5, 10]:
        e = d[d.num_epochs == ep].sort_values("num_steps")
        ax.plot(e.num_steps, e.mean_accuracy, color=EPOCH_COLORS[ep], marker=EPOCH_MARKERS[ep],
                label=f"{ep}")
    ax.set_xlabel("Simulation time steps")
    ax.set_ylabel("Mean test accuracy (%)")
    ax.set_title(title, loc="left", color=INK)
    ax.legend(title="Epochs", loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.savefig(FIG / fname)
    plt.close(fig)


def main():
    grid, acts = nn_grid(), nn_activations()
    rc = snn("snn_rate_coding.csv", "RC")
    lc = snn("snn_latency_coding.csv", "LC")
    timing()

    best = [
        ("NN (ReLU)", pick(acts, hidden_sizes=[480], optimizer="adam", num_epochs=10, activation_list=["relu"]), "-"),
        ("SNN rate coding", pick(rc, hidden_sizes=[480], num_epochs=2, num_steps=15), 15),
        ("SNN latency coding", pick(lc, hidden_sizes=[480], num_epochs=10, num_steps=30), 30),
    ]
    summary = pd.DataFrame([{
        "label": lab, "epochs": int(r.num_epochs.iloc[0]), "num_steps": steps,
        "num_params": int(r.num_params.iloc[0]),
        "mean_accuracy": r.mean_accuracy.iloc[0], "std_accuracy": r.std_accuracy.iloc[0],
    } for lab, r, steps in best])
    summary.round(2).to_csv(OUT / "summary.csv", index=False)
    print(summary.round(2).to_string(index=False))

    fig_summary(summary)
    fig_activations(grid, acts)
    fig_steps(rc, "SNN, rate coding: accuracy vs. time steps", "snn_rate_steps.png")
    fig_steps(lc, "SNN, latency coding: accuracy vs. time steps", "snn_latency_steps.png")
    print(f"Tables -> {OUT}\nFigures -> {FIG}")


if __name__ == "__main__":
    main()
