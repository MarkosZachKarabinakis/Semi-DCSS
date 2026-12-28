# Google Colab setup

How to run the three notebooks on a Colab GPU with your **Google AI Pro** plan. You put a copy of the project on Google Drive and Colab runs it from there. GitHub is not used.

Checked on 2026-12-28. Colab changes its GPUs, packages and menus over time. The "What was checked" table at the end says what each fact is based on.

> [!TIP]
> **Tested:** the whole guide was run in a container with Colab's exact Python and package versions (runtime 2026.10), using a folder laid out like your Drive. The EMNIST download cell and all 3 notebooks, with the setup, check and timer cells and the Save cell deleted, ran with no errors. See "What was checked" at the end.

> [!NOTE]
> Goal: a full notebook run in **5–10 minutes**. On your RTX 5080 desktop it took about 5. Colab run times have **not** been measured yet. Step 7 shows how to time a run.

---

## Overview

| # | Step | How often |
|---|---|---|
| 1 | Check your plan and compute units | Once |
| 2 | Upload the project to Google Drive | Once, then again when you change code |
| 3 | Open a notebook from Drive | Every run |
| 4 | Pick the GPU | Every run |
| 5 | Paste and run the setup cell | Every run |
| 6 | Paste and run the check cell | Every run |
| 7 | Skip the Save cell, run everything, time it | Every run |
| 8 | Keep the results, then disconnect | Every run |

Your Google Drive will look like this:

```
My Drive/
└── Semi-DCSS/
    ├── semi_dcss/      the code (uploaded)
    ├── notebooks/      the 3 notebooks (uploaded)
    ├── datasets/       Emnist/ with the 8 .gz files, Pendigits/ (uploaded)
    └── Results/        created by the runs
```

---

## 1. Plan and compute units

| What | Detail |
|---|---|
| Your plan | Google AI Pro: **200 Colab compute units a month** |
| Account | Sign in to [colab.research.google.com](https://colab.research.google.com) and [drive.google.com](https://drive.google.com) with the **same Google account** that has AI Pro. The units are added to it automatically |
| Free trial | The units are **not** included while a Google One plan is in its free trial |
| Balance and usage rate | **Runtime → View resources** shows your units left and how many units an hour the current runtime uses |
| When units run out | You drop back to the free tier (no premium GPUs) until the next month |

---

## 2. Upload the project to Google Drive

### 2a. The code and notebooks

1. On [drive.google.com](https://drive.google.com), click **New → New folder** and name it **`Semi-DCSS`**, in **My Drive**.
2. Open that folder. Click **New → Folder upload** and pick these folders from the project on your computer, one at a time:

| Upload | Needed? |
|---|---|
| `semi_dcss/` | Yes: the code |
| `notebooks/` | Yes: the 3 notebooks |
| `datasets/` | Yes: the data. EMNIST must be inside, see 2b |
| `tests/`, `docs/`, `experiments/`, Docker files, `.git`, `.idea` | No |

### 2b. EMNIST

The same 8 files cover all 5 EMNIST datasets:

| `dataset_name` | Files it reads | Samples | `n_clusters` | Labels |
|---|---|---|---|---|
| `emnist_balanced_digits` | `emnist-balanced-*` | 28,000 | 10 | 0–9 |
| `emnist_mnist` | `emnist-mnist-*` | 70,000 | 10 | 0–9 |
| `emnist_balanced_letters_A_J` | `emnist-balanced-*` | 28,000 | 10 | 10–19 |
| `emnist_balanced_letters_K_T` | `emnist-balanced-*` | 28,000 | 10 | 20–29 |
| `emnist_balanced_letters_U_Z` | `emnist-balanced-*` | 16,800 | **6** | 30–35 |

- The digits and all 3 letter sets are cut out of the **balanced** files. Only `emnist_mnist` uses the `mnist` files.
- `n_clusters` is set by hand in the Load Dataset cell. Set it to **6** for `emnist_balanced_letters_U_Z`.
- Sample counts were checked by loading each dataset in the Colab-like test.

`My Drive/Semi-DCSS/datasets/Emnist/` must hold these **8 files**, kept as `.gz`:

```
emnist-balanced-test-images-idx3-ubyte.gz    emnist-mnist-test-images-idx3-ubyte.gz
emnist-balanced-test-labels-idx1-ubyte.gz    emnist-mnist-test-labels-idx1-ubyte.gz
emnist-balanced-train-images-idx3-ubyte.gz   emnist-mnist-train-images-idx3-ubyte.gz
emnist-balanced-train-labels-idx1-ubyte.gz   emnist-mnist-train-labels-idx1-ubyte.gz
```

- **If your computer's `datasets/Emnist/` already has them:** they went up with `datasets/` in 2a. Nothing more to do.
- **If not:** let Colab download them straight into Drive:
  1. On Colab, click **File → New notebook in Drive**.
  2. A CPU runtime is enough for this: **Runtime → Change runtime type → CPU**.
  3. Paste this into a cell and run it. Allow Drive access when the pop-up asks.

```python
from google.colab import drive
drive.mount('/content/drive')

!mkdir -p /content/drive/MyDrive/Semi-DCSS/datasets/Emnist
!curl -L -o /content/gzip.zip https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip
!unzip -j /content/gzip.zip 'gzip/emnist-mnist-*-ubyte.gz' 'gzip/emnist-balanced-*-ubyte.gz' -d /content/drive/MyDrive/Semi-DCSS/datasets/Emnist
!ls /content/drive/MyDrive/Semi-DCSS/datasets/Emnist
```

The last line should list the 8 files above.

> [!IMPORTANT]
> **When you change code on your computer**, upload the changed file again into the same Drive folder and choose **Replace existing file**. Drive does not sync on its own. Then, in Colab, use **Runtime → Restart session** and run the setup cell again, so Python loads the new code.

---

## 3. Open a notebook from Drive

1. On [drive.google.com](https://drive.google.com), go to `My Drive/Semi-DCSS/notebooks/`.
2. Right-click the notebook → **Open with → Google Colaboratory**.
   If Google Colaboratory isn't in the list, choose **Connect more apps**, search for **Colaboratory** and install it. Then try again.

- The notebook opens with its old outputs. They are replaced as you run cells.
- Colab saves the notebook back to this Drive file. Your copy on your computer is not touched.

---

## 4. Pick the GPU

**Runtime → Change runtime type:**

| Setting | Choose |
|---|---|
| Hardware accelerator | **A100 GPU**. If it is greyed out, **L4 GPU** |
| Runtime version | **2026.10** (pinned, so packages don't change between sessions) |
| High-RAM | Not needed. The full `emnist_mnist` array is about 0.22 GB (70,000 × 784 float32) |

Google doesn't publish which GPUs each plan gets. It says only "more powerful GPUs, subject to availability". The dialog shows what you can pick.

| GPU | Memory | On AI Pro | Units/hour (unofficial) | Use it? |
|---|---|---|---|---|
| **A100** | 40 or 80 GB | Should be selectable, subject to availability | ~5.4–8.9 | **First choice.** The fastest GPU you can get. About 1–1.5 units per 10-minute run |
| **L4** | 24 GB | Should be selectable | ~1.5–2.3 | **Second choice.** If A100 is greyed out, or to save units. About 0.25–0.4 units per 10-minute run |
| T4 | 16 GB | Selectable | ~1.2 | Oldest and slowest. Unlikely to reach 5–10 minutes (not measured) |
| H100, G4 | 80 / 96 GB | **No.** Pro+ only since Aug 2026 | n/a | Not available |

- Memory is not a problem on any of them. The largest item is the Semi-Force constraint matrix: **4.90 GB** on the GPU (`emnist_mnist`).
- The units/hour figures come from user reports, not from Google. **Runtime → View resources** shows your real rate.

---

## 5. Setup cell (every session)

Add a code cell **above the first cell** of the notebook. Click the first cell, then press `Ctrl+M` then `A`, or use **Insert → Code cell** and move it up with the ↑ arrow. Paste this and run it. Allow Drive access when the pop-up asks.

```python
# Colab setup: run this first, every session
import os, time
from google.colab import drive
drive.mount('/content/drive')

# Move to the project folder on Drive (the notebook's own cells expect the project root)
%cd /content/drive/MyDrive/Semi-DCSS

# The one package Colab doesn't have
!pip install -q python-mnist==0.7

_t0 = time.time()  # timer for step 7
```

What it does:

| Part | Why |
|---|---|
| Mount Drive | Makes `My Drive` visible to the notebook at `/content/drive/MyDrive` |
| `%cd` | Colab starts in `/content`. The notebook's first cell only moves to the project root when the folder is called `notebooks`, so this cell does it instead. After that, `from semi_dcss...` works and `./datasets/` is found |
| `pip install python-mnist` | Not preinstalled on Colab. All the other packages are |

- `Results/` is created inside `My Drive/Semi-DCSS/`, so results stay after the session ends.
- If you named the Drive folder differently, change the `%cd` line to match.
- Running the cell twice in one session is safe.

---

## 6. Check cell (every session)

Add a second cell under the setup cell, paste this and run it:

```python
import os, sys, torch, numpy, pandas, sklearn
print('Python      ', sys.version.split()[0])
print('torch       ', torch.__version__, '| CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)
    print('GPU         ', gpu.name, f'| {gpu.total_memory / 1e9:.0f} GB')
print('CPU cores   ', os.cpu_count())
print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| scikit-learn', sklearn.__version__)
print('EMNIST files', len([f for f in os.listdir('datasets/Emnist') if f.endswith('.gz')]), '(expect 8)')
print('Working dir ', os.getcwd(), '(expect /content/drive/MyDrive/Semi-DCSS)')
```

| Line | Expect | If not |
|---|---|---|
| `CUDA` | `True` | The runtime has no GPU. Go back to step 4 |
| `GPU` | The GPU you picked | Step 4 |
| `scikit-learn` | `1.6.x` | 1.7 or higher breaks the Plot cell. Pin runtime version 2026.10 in step 4 |
| `EMNIST files` | `8` | Step 2b |
| `Working dir` | `/content/drive/MyDrive/Semi-DCSS` | Run the setup cell again. Check the folder name in step 2a |

---

## 7. Run the notebook and time it

1. **Delete the "Save Clustering Results" cell**, or put `#` in front of its line. It fails on Colab (see step 9), and **Run all** stops at the first error.
2. Add one cell at the very **bottom** of the notebook:
   ```python
   print(f'Total time: {(time.time() - _t0) / 60:.1f} min')
   ```
3. **Runtime → Run all**.
4. Keep the browser tab open until it finishes. Running with the tab closed (background execution) is for higher plans than AI Pro.
5. Read the total at the bottom. Colab also shows each cell's run time next to it.

Where the time goes:

| Cell | Runs on | A faster GPU helps? |
|---|---|---|
| Pretrain Autoencoder, Train Autoencoder | GPU (data loading on the CPU) | Yes, partly |
| Initialize the clustering layer (k-means, `n_init=100`) | CPU | No |
| Plot Clustering Results (t-SNE on 70,010 points: 70,000 samples + 10 centres) | CPU | No |

If the total is over 10 minutes on L4, try A100.

---

## 8. Keep the results, then disconnect

1. **File → Save** (`Ctrl+S`). With the Save cell skipped, the per-epoch table exists **only in the notebook output**.
2. The next run of the same notebook replaces those outputs. To keep a run, use **File → Save a copy in Drive** before running again.
3. Files written to `My Drive/Semi-DCSS/Results/`: the pretrained weights (`Weigths/autoencoder_weights.pth`) and the t-SNE PNG (see step 9 about its name).
4. **Runtime → Disconnect and delete runtime.** A connected runtime keeps using units, even when nothing is running.

---

## 9. How Colab differs from your Docker setup

| Package | Docker (`requirements.txt`) | Colab, runtime 2026.10 | Colab, latest |
|---|---|---|---|
| Python | 3.10 | 3.13.18 | 3.13.18 |
| torch | 2.7.1 (CUDA 12.8) | 2.11.0 (CUDA 13.0) | 2.14.1 (CUDA 13.0) |
| pandas | 1.4.4 | 2.2.3 | 2.2.3 |
| scikit-learn | 1.4.0 | 1.6.1 | 1.6.1 |
| numpy | 1.26.4 | 2.1.3 | 2.4.6 |
| matplotlib | 3.8.0 | 3.10.0 | 3.10.0 |
| python-mnist | 0.7 | not installed (setup cell adds it) | not installed |

What that changes:

| Cell | On Colab | Why |
|---|---|---|
| Save Clustering Results | **Fails** with `AttributeError: property 'book' of 'OpenpyxlWriter' object has no setter`. Skip it (step 7) | `general_functions.py:22` (`writer.book = ...`) and `:26` (`writer.save()`) need pandas < 2. Colab's oldest runtime has Python 3.12, and pandas < 2 has no install for Python 3.12 or later |
| Plot Clustering Results | **Works**, with a `FutureWarning` about `n_iter` | `visualization.py:42` uses `TSNE(n_iter=300)`. scikit-learn 1.6 warns. 1.7 or later would fail |
| Plot file name | Always **`Sheet_TSNE.png`**, overwritten on every run | The PNG is named after the last sheet of `Data.xlsx`. With Save skipped there is none, so an empty `Data.xlsx` with one sheet called `Sheet` is created. DCSS and Semi-Force use the same `Results` folder (same dataset and settings), so they overwrite each other's plot. Keep the plot from the notebook output, or rename the file after each run |
| Exact numbers | May differ from your desktop runs, even with seeds | PyTorch does not promise identical results across GPUs or PyTorch versions |

Nothing else in `semi_dcss/` uses a function that was removed in these package versions (checked by reading the code). The notebooks have not been run on Colab yet.

---

## 10. Traps checklist

- [ ] Same Google account for Drive, Colab and AI Pro. Units are not active during a free trial
- [ ] Drive folder is `My Drive/Semi-DCSS` with `semi_dcss/`, `notebooks/` and `datasets/` directly inside it
- [ ] GPU picked **before** the setup cell. Changing the runtime type starts a new runtime, so run the setup cell again
- [ ] Setup cell is the **first** cell, so **Run all** runs it first
- [ ] Save cell deleted or commented out
- [ ] Plot PNG is always `Sheet_TSNE.png` and gets overwritten. Keep the inline plot or rename the file
- [ ] Code changed on your computer: re-upload it, **Replace existing file**, **Restart session**
- [ ] **File → Save a copy in Drive** before rerunning a notebook whose outputs you want to keep
- [ ] **Disconnect and delete runtime** when done, so it stops using units
- [ ] `use_pretrain = False` loads weights from `My Drive/Semi-DCSS/Results/`. It finds them only if a run with the same settings saved them there first

---

## What was checked

| Fact | Based on |
|---|---|
| AI Pro = 200 compute units a month; same account; not in a free trial | Google AI plans page, Colab FAQ (official) |
| Colab package versions (latest and 2026.10), Python 3.13.18 | Colab's published runtime lists (`googlecolab/backend-info`), updated 2026-12-24 (official) |
| H100 and G4 limited to Pro+ | Colab team reply in `googlecolab/colabtools` issue #6076, Aug 2026 |
| Units per hour for each GPU | User reports on blogs (unofficial). Check **View resources** |
| pandas < 2 can't be installed on Python ≥ 3.12 | pandas install files on PyPI: 1.4.4 goes up to Python 3.10, 1.5.3 up to 3.11 |
| Save cell fails on pandas 2 | pandas 2.0 source: `ExcelWriter.book` can't be set, `save()` was removed |
| `TSNE(n_iter=...)` warns in 1.6, removed in 1.7 | scikit-learn 1.6.1 and 1.7.0 source |
| `python-mnist` 0.7 works on Python 3.13 | Its code imports only the standard library |
| EMNIST download link works | `biometrics.nist.gov/cs_links/EMNIST/gzip.zip` answered 200 (562 MB) on 2026-12-28 |
| 4.90 GB constraint matrix | Saved output of `Semi-Force-DCSS_Demo.ipynb` |
| Plot named `Sheet_TSNE.png` when Save is skipped | `general_functions.py`: `get_experiment_name` creates an empty workbook whose only sheet is `Sheet` |
| Paths work from the Drive folder | Notebook first cell, `datasets.py:11` (`./datasets/`), `autoencoder.py:378` (`Results/`): all relative to the working directory the setup cell sets |
| **Test run (2026-12-28)** | A Docker container with Python 3.13.18, torch 2.11.0, numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, matplotlib 3.10.0, IPython 7.34.0 (Colab runtime 2026.10). `google.colab.drive.mount` was simulated by a folder at `/content/drive/MyDrive`. The guide's cells were taken straight from this file |
| Test results | EMNIST download cell: 8 files. All 3 notebooks: no errors. Check cell as expected. `Constraint matrix size: 4.90 GB`. t-SNE `FutureWarning` shown. Files written: `Weigths/autoencoder_weights.pth`, an empty `Data.xlsx`, `Experiments/TSNE/Sheet_TSNE.png`. Semi-Force wrote into the same folder as DCSS. Save cell fails with the `AttributeError` above |
| How the test differed from a real run | CPU instead of GPU. 2 + 2 epochs instead of 100 + 100. Training on the first 2,048 samples (the full dataset was still loaded, and the Semi-Force matrix was built from all 70,000 labels) |
| **Not checked** | The real Colab GPU and CUDA, run times on Colab, the exact menu labels (Colab changes them), A100/L4 access on AI Pro (Google doesn't list GPUs per plan), the real Drive mount and its read speed |
