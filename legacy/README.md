# Legacy: original thesis scripts

These are the **exact scripts** that ran on the CADS *Leo Atrox* cluster and produced the logs
in `results/raw/`. They are kept unchanged for traceability. **For new experiments use
`src/`**, which implements the same models and training procedure in a clean, configurable and
seeded form.

| Script | Produced |
|---|---|
| `aux_generarPT.py` | `X_train.pt`, `y_train.pt`, `X_test.pt`, `y_test.pt` (MNIST scaled to [0, 1]) |
| `NN_pruebas_cluster.py` | `resultados_experimentos_NN.csv` (preliminary grid, 1–2 epochs) |
| `NN_pruebas_mas_capas_epocas_cluster.py` | `resultados_experimentos_mas_capas_NN.csv` (5–10 epochs) |
| `SNN_RC_pruebas.py` | `resultados_experimentos_SNNRC_*.csv` (rate coding) |
| `SNN_LC_pruebas.py` | `resultados_experimentos_SNNLC_*.csv` (latency coding) |
| `NN_tiempo.py`, `SNN_LC_tiempo.py`, `SNN_RC_tiempo.py` | `*_tiempo.csv` (timing) |

The output file name and the grid of time steps were edited by hand before each cluster job, so
the values currently in each script correspond only to its last run.

## Differences from `src/`

* **Bugs fixed in `src/`:** the `"sigmoide"` → silent ReLU fallback, and the activation index of
  the second hidden layer (both described in `results/README.md`). Both are left as they were
  in these scripts.
* **Seeding:** the original runs were not seeded, so `src/` cannot reproduce them bit for bit,
  only statistically.
* **Output threshold:** Section 5.6 of the thesis gives an output-layer threshold of 0.1, but
  these scripts (and `src/`) use snnTorch's default of 1.0 in every layer. The reported results
  correspond to 1.0.
