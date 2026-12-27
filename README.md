# Semi-DCSS

## Overview
Semi-Supervised Deep Clustering Algorithms using the DCSS.
Uses Constraints in the form of Must Link - Cannot Link
## Methods

All three methods use DCSS as their core. They differ only in the training loss.

| Method | Training loss | Notebook |
|---|---|---|
| DCSS | reconstruction + `sil_lambda` · (1 − soft silhouette) + `entr_lambda` · entropy | `notebooks/DCSS_Demo.ipynb` |
| Semi-Distance-DCSS | DCSS loss + `semi_lambda` · constraint loss | `notebooks/Semi-Distance-DCSS_Demo.ipynb` |
| Semi-Force-DCSS | DCSS loss + `attraction_lambda` · attraction + `repulsion_lambda` · repulsion | `notebooks/Semi-Force-DCSS_Demo.ipynb` |

Constraints come from the dataset labels: same label = must-link (+1), different label = cannot-link (−1).

| Term | Formula | Effect |
|---|---|---|
| Constraint loss (Semi-Distance-DCSS) | (1/B) · Σᵢⱼ Cᵢⱼ · dᵢⱼ² | Pulls must-link pairs together, pushes cannot-link pairs apart |
| Attraction (Semi-Force-DCSS) | (1/B) · Σᵢⱼ over must-link pairs of dᵢⱼ² | Pulls must-link pairs together |
| Repulsion (Semi-Force-DCSS) | (1/B) · Σᵢⱼ over cannot-link pairs of 1 / (2 + dᵢⱼ²) | Pushes cannot-link pairs apart |

- dᵢⱼ² is the squared Euclidean distance between points i and j in the latent space.
- Cᵢⱼ = +1 for must-link, −1 for cannot-link, 0 when i = j.
- B is the batch size. The sums run over all ordered pairs (i, j) in the batch, so each pair counts twice.

The loss terms are in `semi_dcss/Objectives.py`. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full training loops.

## Repository layout

```
Semi-DCSS/
├── semi_dcss/                  all code
│   ├── Autoencoder.py          model, pretraining and the three training loops
│   ├── Objectives.py           loss terms: soft silhouette, entropy, constraint losses
│   ├── RBF.py                  RBF layer (the clustering head)
│   ├── General_Functions.py    constraint and distance matrices, saving results
│   ├── Visualization.py        t-SNE plots
│   ├── Evaluation.py           ACC, purity, NMI, ARI
│   └── Datasets.py             dataset loaders
├── notebooks/                  one notebook per method: settings and run order
├── Datasets/                   dataset files
├── tests/                      test scripts for the constraint helpers
├── docs/                       architecture guide and notes
├── experiments/                experiment tracker (Excel)
├── Dockerfile
└── requirements.txt
```

## Setup

### Docker

You need Docker Desktop and Git.

```bash
git clone https://github.com/MarkosZachKarabinakis/Semi-DCSS.git
cd Semi-DCSS
docker build -t semi-dcss .
docker run --name semi-dcss -p 8888:8888 -v "${PWD}:/app" semi-dcss
```

With an NVIDIA GPU, add `--gpus all` after `docker run`. Without one, training runs on the CPU.

The repo is mounted at `/app`, so changes on your machine show up in the container straight away. JupyterLab prints a URL like `http://127.0.0.1:8888/lab?token=...`. Open it in your browser.

### Local installation

Use Python 3.10, the version in the Dockerfile.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

- `requirements.txt` pins the CUDA 12.8 builds of PyTorch (`+cu128`). They are not on PyPI, so `--extra-index-url` adds the PyTorch index.
- Without an NVIDIA GPU, install the CPU builds of `torch==2.7.1` and `torchvision==0.22.1` instead.
- pandas is pinned to 1.4.4 because saving results to Excel needs pandas < 2.

## Datasets

Set `dataset_name` in the notebook's **Load Dataset** cell. Put the dataset files in `Datasets/<folder>/`. These folders are git-ignored, so the files are not committed (Pendigits is already in the repo).

| `dataset_name` | Type | Clusters | Files in `Datasets/` |
|---|---|---|---|
| `emnist_mnist` | image | 10 | `Emnist/emnist-mnist-*` |
| `emnist_balanced_digits` | image | 10 | `Emnist/emnist-balanced-*` |
| `emnist_balanced_letters_A_J` | image | 10 | `Emnist/emnist-balanced-*` |
| `emnist_balanced_letters_K_T` | image | 10 | `Emnist/emnist-balanced-*` |
| `emnist_balanced_letters_U_Z` | image | 6 | `Emnist/emnist-balanced-*` |
| `pendigits` | tabular | 10 | `Pendigits/` (in the repo) |
| `har` | tabular | 6 | `Har/train.csv`, `Har/test.csv` |
| `waveform_v1` | tabular | 3 | `Waveform-v1/data.csv`, `Waveform-v1/labels.csv` |
| `synthetic` | tabular | 4 | none, generated in code |

- EMNIST needs the unzipped binary (idx) files from the [EMNIST dataset](https://www.nist.gov/itl/products-and-services/emnist-dataset).
- Set `n_clusters` to the number in the table. Set `is_mlp_ae = True` for tabular datasets and `False` for images.
- Train and test files are merged, so every run uses the whole dataset.

## Running an experiment

1. Open the notebook for the method (see [Methods](#methods)).
2. In **Load Dataset**, set `dataset_name`, `batch_size` and `n_clusters`.
3. In **Parameters**, set the rest. In Semi-Force-DCSS the λ values are in the **Lambdas** cell at the top.
   - `use_pretrain = True` pretrains the autoencoder and saves its weights. `False` loads saved weights.
4. Restart the kernel and run all cells in order. Semi-Distance-DCSS and Semi-Force-DCSS set the seed in **Global Variables**. Runs repeat only from a fresh kernel.
5. Results are saved in `Results/<dataset_name>/SSAE/<settings>/` (git-ignored):

   | Output | What it holds |
   |---|---|
   | `Data.xlsx` | One sheet per run: per-epoch losses and ACC, purity, NMI, ARI |
   | `Weigths/autoencoder_weights.pth` | Pretrained weights |
   | `Experiments/TSNE/` | t-SNE plot of the latent space |

6. Log the run in `experiments/ML Experiment Tracker.xlsx`.

## Tests

The scripts in `tests/` run the constraint helpers (`make_constraint_matrix`, `make_distance_matrix`, `make_sub_matrix`, `keep_value`, `semi_supervised_loss`) on small examples and print the inputs and outputs, so you can check them by eye. Run them from the repo root, for example inside the container:

```bash
docker exec -it semi-dcss python tests/test_constraint_matrix.py
```

## Docs

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): how the code is put together, the run sequence, the outputs and known traps.
- [`docs/notes/`](docs/notes/): working notes.

## Credits, citation and license

Semi-DCSS builds on the DCSS code from [gvardakas/Soft-Silhouette](https://github.com/gvardakas/Soft-Silhouette). If you use it, please cite the DCSS paper:

```bibtex
@article{vardakas2024deep,
  title={Deep Clustering Using the Soft Silhouette Score: Towards Compact and Well-Separated Clusters},
  author={Vardakas, Georgios and Papakostas, Ioannis and Likas, Aristidis},
  journal={arXiv preprint arXiv:2402.00608},
  year={2024}
}
```

MIT License: see [`LICENSE`](LICENSE) (copyright 2024 Giorgos Vardakas).
