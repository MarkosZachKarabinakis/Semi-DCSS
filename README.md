<div align="center">

# Semi-DCSS

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/assets/banner-dark-static.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/banner-light-static.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img src="docs/assets/banner-light.svg" width="100%" alt="Animation: scattered points get must-link and cannot-link constraints, then training pulls must-links together, pushes cannot-links apart and forms three clusters">
</picture>

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Docker](https://img.shields.io/badge/Docker-supported-2496ED?logo=docker&logoColor=white)](#docker)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[Overview](#overview) · [Methods](#methods) · [Layout](#repository-layout) · [Setup](#setup) · [Datasets](#datasets) · [Running](#running-an-experiment) · [Tests](#tests) · [Citation](#credits-citation-and-license)

</div>

---

## Overview

Semi-Supervised Deep Clustering Algorithms using the DCSS.
Uses Constraints in the form of Must Link - Cannot Link

```mermaid
flowchart LR
    A["Load dataset"] --> B["Pretrain autoencoder<br/>(reconstruction)"]
    B --> C["k-means init<br/>of the RBF centres"]
    C --> D["Train<br/>DCSS loss + constraint loss"]
    D --> E["Evaluate and save<br/>ACC · PUR · NMI · ARI · t-SNE"]
```

## Methods

All three methods use DCSS as their core. They differ only in the training loss.

| Method | Training loss | Notebook |
|---|---|---|
| **DCSS** | reconstruction + `sil_lambda` · (1 − soft silhouette) + `entr_lambda` · entropy | [`DCSS_Demo.ipynb`](notebooks/DCSS_Demo.ipynb) |
| **Semi-Distance-DCSS** | DCSS loss + `semi_lambda` · constraint loss | [`Semi-Distance-DCSS_Demo.ipynb`](notebooks/Semi-Distance-DCSS_Demo.ipynb) |
| **Semi-Force-DCSS** | DCSS loss + `attraction_lambda` · attraction + `repulsion_lambda` · repulsion | [`Semi-Force-DCSS_Demo.ipynb`](notebooks/Semi-Force-DCSS_Demo.ipynb) |

Constraints come from the dataset labels: same label = **must-link** (+1), different label = **cannot-link** (−1).

| Term | Formula | Effect |
|---|---|---|
| Constraint loss (Semi-Distance-DCSS) | $`\frac{1}{B}\sum_{i,j} C_{ij}\, d_{ij}^2`$ | Pulls must-link pairs together, pushes cannot-link pairs apart |
| Attraction (Semi-Force-DCSS) | $`\frac{1}{B}\sum_{(i,j)\,\in\,\text{ML}} d_{ij}^2`$ | Pulls must-link pairs together |
| Repulsion (Semi-Force-DCSS) | $`\frac{1}{B}\sum_{(i,j)\,\in\,\text{CL}} \frac{1}{2 + d_{ij}^2}`$ | Pushes cannot-link pairs apart |

- $`d_{ij}^2`$ is the squared Euclidean distance between points $`i`$ and $`j`$ in the latent space.
- $`C_{ij} = +1`$ for must-link, $`-1`$ for cannot-link, $`0`$ when $`i = j`$. ML and CL are the must-link and cannot-link pairs.
- $`B`$ is the batch size. The sums run over all ordered pairs $`(i, j)`$ in the batch, so each pair counts twice.

The loss terms are in [`semi_dcss/objectives.py`](semi_dcss/objectives.py). See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full training loops.

## Repository layout

```
Semi-DCSS/
├── semi_dcss/                  all code
│   ├── autoencoder.py          model, pretraining and the training loops
│   ├── objectives.py           loss terms
│   ├── rbf.py                  RBF layer (the clustering head)
│   ├── constraints.py          constraint and distance matrices
│   ├── general_functions.py    folders and saving results
│   ├── printing.py             per-epoch table printed during training
│   ├── visualization.py        t-SNE plots
│   ├── evaluation.py           ACC, purity, NMI, ARI
│   └── datasets.py             dataset loaders
├── notebooks/                  one notebook per method: settings and run order
├── datasets/                   dataset files
├── tests/                      test scripts for the constraint helpers
├── docs/                       architecture guide and notes
├── experiments/                experiment tracker (Excel)
├── Dockerfile
├── Makefile                    Docker setup commands (make setup-cpu / setup-gpu)
└── requirements.txt
```

## Setup

### Quick start with make

You need **Docker Desktop**, **Git** and **make** (on macOS, make comes with the Xcode Command Line Tools).

```bash
git clone https://github.com/MarkosZachKarabinakis/Semi-DCSS.git
cd Semi-DCSS
make setup-gpu    # or: make setup-cpu
```

`make setup-gpu` / `make setup-cpu` builds the image and starts JupyterLab, all in one go.

| Command | What it does |
|---|---|
| `make setup-cpu` / `make setup-gpu` | First-time setup: builds the image, then starts JupyterLab |
| `make build` | Builds (or rebuilds) the Docker image |
| `make start-cpu` / `make start-gpu` | Starts JupyterLab. Creates the container the first time, restarts the same container after that |
| `make` | Lists the commands |

> [!NOTE]
> - CPU and GPU use separate containers, `semi-dcss-cpu` and `semi-dcss-gpu`, because GPU access is fixed when a container is created.
> - Containers are kept. Stop one with `docker stop semi-dcss-cpu` (or `semi-dcss-gpu`), and `make start-cpu` / `make start-gpu` starts it again.

### Docker

The same setup by hand. You need **Docker Desktop** and **Git**.

```bash
# 1. Clone the repo
git clone https://github.com/MarkosZachKarabinakis/Semi-DCSS.git
cd Semi-DCSS

# 2. Build the image
docker build -t semi-dcss .

# 3. Start JupyterLab (CPU)
docker run --name semi-dcss-cpu -p 8888:8888 -v "${PWD}:/app" semi-dcss
```

> [!TIP]
> With an NVIDIA GPU, start it with `docker run --gpus all --name semi-dcss-gpu -p 8888:8888 -v "${PWD}:/app" semi-dcss` instead. Without a GPU, training runs on the CPU.

The repo is mounted at `/app`, so changes on your machine show up in the container straight away. JupyterLab prints a URL like `http://127.0.0.1:8888/lab?token=...`. Open it in your browser.

### Local installation

Use **Python 3.10**, the version in the Dockerfile.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

> [!NOTE]
> - `requirements.txt` pins the CUDA 12.8 builds of PyTorch (`+cu128`). They are not on PyPI, so `--extra-index-url` adds the PyTorch index.
> - Without an NVIDIA GPU, install the CPU builds of `torch==2.7.1` and `torchvision==0.22.1` instead.
> - pandas is pinned to 1.4.4 because saving results to Excel needs pandas < 2.

## Datasets

Set `dataset_name` in the notebook's **Load Dataset** cell. Put the dataset files in `datasets/<folder>/`. These folders are git-ignored, so the files are not committed (Pendigits is already in the repo).

| `dataset_name` | Type | Clusters | Files in `datasets/` |
|---|---|:---:|---|
| `emnist_mnist` | image | 10 | `Emnist/emnist-mnist-*` |
| `emnist_balanced_digits` | image | 10 | `Emnist/emnist-balanced-*` |
| `emnist_balanced_letters_A_J` | image | 10 | `Emnist/emnist-balanced-*` |
| `emnist_balanced_letters_K_T` | image | 10 | `Emnist/emnist-balanced-*` |
| `emnist_balanced_letters_U_Z` | image | 6 | `Emnist/emnist-balanced-*` |
| `pendigits` | tabular | 10 | `Pendigits/` (in the repo) |
| `har` | tabular | 6 | `Har/train.csv`, `Har/test.csv` |
| `waveform_v1` | tabular | 3 | `Waveform-v1/data.csv`, `Waveform-v1/labels.csv` |
| `synthetic` | tabular | 4 | none, generated in code |

> [!IMPORTANT]
> - EMNIST needs the gzipped files (`emnist-*-ubyte.gz`) from the [EMNIST dataset](https://www.nist.gov/itl/products-and-services/emnist-dataset). Keep them as `.gz`: the code reads them compressed.
> - Set `n_clusters` to the number in the table. Set `is_mlp_ae = True` for tabular datasets and `False` for images.
> - Train and test files are merged, so every run uses the whole dataset.

## Running an experiment

1. Open the notebook for the method (see [Methods](#methods)).
2. In **Load Dataset**, set `dataset_name`, `batch_size` and `n_clusters`.
3. In **Parameters**, set the rest. In Semi-Force-DCSS the λ values are in the **Lambdas** cell at the top.
   - `use_pretrain = True` pretrains the autoencoder and saves its weights. `False` loads saved weights.
4. Restart the kernel and run all cells in order.
5. Log the run in `experiments/ML Experiment Tracker.xlsx`.

> [!NOTE]
> Semi-Distance-DCSS and Semi-Force-DCSS set the seed in **Global Variables**. Runs repeat only from a fresh kernel.

Results are saved in `Results/<dataset_name>/SSAE/<settings>/` (git-ignored):

| Output | What it holds |
|---|---|
| `Data.xlsx` | One sheet per run: per-epoch losses and ACC, purity, NMI, ARI |
| `Weigths/autoencoder_weights.pth` | Pretrained weights |
| `Experiments/TSNE/` | t-SNE plot of the latent space |

## Tests

The scripts in `tests/` run the constraint helpers (`make_constraint_matrix`, `make_distance_matrix`, `make_sub_matrix`, `keep_value`, `semi_supervised_loss`) on small examples and print the inputs and outputs, so you can check them by eye. Run them from the repo root, for example inside the running container (`semi-dcss-cpu` or `semi-dcss-gpu`):

```bash
docker exec -it semi-dcss-cpu python tests/test_constraint_matrix.py
```

## Docs

| Doc | What's in it |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | How the code is put together, the run sequence, the outputs and known traps |
| [`docs/notes/`](docs/notes/) | Working notes |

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
