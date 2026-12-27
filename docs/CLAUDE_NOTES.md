# Claude notes: everything a new Claude session needs for Semi-DCSS

Written by Claude on 2026-12-27, at commit `81adcbe` on `main`.

## 0. How to use this file

1. Read this whole file first. Section 1 (the user and how to work with them) matters most.
2. Then read `docs/ARCHITECTURE.md` for the full code guide.
3. Line numbers drift whenever code changes. Check them with `grep -n` before quoting any of them.
4. This file holds context, not proof. Check every claim against the code before you repeat it.
5. When something here goes stale, update this file. Keep it in the same style.

---

## 1. The user and how to work with them

### Who they are

- Markos (GitHub: `MarkosZachKarabinakis`). This is their research project.
- They extend the DCSS paper code with pairwise must-link / cannot-link constraints.
- They are learning the original codebase while they extend it.
- They write fast and informally, with typos. Some of their code comments are in Greek, e.g. "ston mnist omos" = "on mnist though".
- Their IDE is PyCharm. They commit, push, open and merge PRs themselves.

### Hard rules

| Rule | Detail |
|---|---|
| Do exactly what is asked | Not more, not less. No extra refactors, renames, comments, docs or tests |
| Short, clear, direct | Answer first. No preamble, no restating the question, no padding. They have said "you are yapping too much" |
| No unrequested suggestions | No critique, "things worth exploring" or next steps they didn't ask for. Above all, no research critique unless they explicitly ask for it |
| Check before claiming | Verify every claim against the code. Say what is verified and what couldn't be checked |
| Proposal first | For changes with any scope, show a short proposal (a tree, a table, a list) and wait for a yes |
| Never touch git state | Don't commit, push, create branches or merge unless told to. They do it. When they ask for a branch, create it |
| Stale things: one line | If a change makes something else stale, say so in one line. Don't fix it unless asked |
| Report exactly | After a change: what changed (file, before/after if small), what you checked, what you couldn't check |
| "Explain" = very brief | When they ask to explain an issue, give the core in a few lines. Then stop |
| "You don't run it, I will" | Create the thing. Don't execute it |
| "Repeat the feature back to me" | Restate the feature in a short list before building it |
| No memory claims | Don't claim to remember previous sessions. Work from this file and the repo |

### What went wrong once (important history)

- On 2026-12-27 the user asked Claude to "act as my advisor ... we need to organise a bit now that we have some good results".
- Claude answered with a long critique of the research results and an experiment plan. What they wanted was to **organise the GitHub repo** (structure, docs, README).
- The user was extremely upset. They regard that answer as deliberate sabotage of their work: confusing, incorrect and intrusive. Claude said once that it was a misread, not intentional. The user disagrees, considers that view wrong, and has forgiven it on condition the good work continues.
- **Don't reopen or debate this.** If it comes up, acknowledge that the answer was wrong for the request, keep it to a line or two, and go back to the work.
- Since then the user has been very happy. What works: literal scope, short answers, proposal → yes → act, exact reports.

### What they like

- Tables, clear structure and visually appealing docs (badges, centred header, mermaid, GitHub alerts in the README).
- Seeing a feature before adopting it. For pretty printing they asked for a scratch notebook, then an example notebook to run in the container themselves, then the real integration.
- Docs written for humans: simple, direct, about how to use something, not how it works inside (see `docs/notes/PRETTY_PRINTING.md`).
- Minimal diffs, with the code kept as it was unless they ask for a change.

### How to read their phrases

| They say | They mean |
|---|---|
| "organise" | Repo structure, files, docs, naming. Not research |
| "updated and back to main" | They merged the PR and pulled. You're on a clean `main` |
| "make a new branch, mk-xyz" | Create the branch, work on it, don't commit |
| "implement the solution here" | Work on the current branch, which may be `main` |
| "do it with classes" | Wrap the functions as methods of a class, e.g. `Constraints` |
| "dont touch losses" | Leave `objectives.py` alone |
| "guide", "guide me", "help me understand" | Guide mode: explain and point to `file:line`, don't hand over the solution (see `docs/CLAUDE_SKILL.md`) |

### Answer format

- Plain words, short sentences, tables for rows of the same kind, `file:line` references.
- A concrete example beats a definition.
- If their guess is right, confirm it in the first line.
- If they overstate something about the code, say plainly where they are right and where it goes too far. That applies to the code, not to reopening the history above.

---

## 2. The project

- **Semi-DCSS:** semi-supervised deep clustering built on DCSS (Vardakas, Papakostas, Likas 2024, "Deep Clustering Using the Soft Silhouette Score", arXiv:2402.00608).
- The original code is `gvardakas/Soft-Silhouette`, MIT licensed, © 2024 Giorgos Vardakas. This repo is the user's copy. `origin` = `https://github.com/MarkosZachKarabinakis/Semi-DCSS.git`. There is no `upstream` remote.
- The README Overview text is the user's own and stays verbatim: "Semi-Supervised Deep Clustering Algorithms using the DCSS. Uses Constraints in the form of Must Link - Cannot Link".

### The three methods (official names)

| Method | Training function | Notebook | Extra loss |
|---|---|---|---|
| **DCSS** | `train_autoencoder()` | `notebooks/DCSS_Demo.ipynb` | none |
| **Semi-Distance-DCSS** | `train_semi_distance_autoencoder(semi_lambda)` | `notebooks/Semi-Distance-DCSS_Demo.ipynb` | `semi_lambda` · (1/B) Σᵢⱼ Cᵢⱼ dᵢⱼ² |
| **Semi-Force-DCSS** | `train_semi_force_autoencoder(constraint_matrix, attraction_lambda, repulsion_lambda)` | `notebooks/Semi-Force-DCSS_Demo.ipynb` | attraction (1/B) Σ_ML d² + repulsion (1/B) Σ_CL 1/(2 + d²) |

- DCSS loss: reconstruction MSE + `sil_lambda` · (1 − soft silhouette) + `entr_lambda` · entropy.
- Constraints come from the labels: same label = must-link (+1), different label = cannot-link (−1), 0 on the diagonal. Right now every pair gets a constraint.
- d² comes from `make_distance_matrix`, which returns **squared** distances despite its name. Sums run over ordered pairs, so each pair counts twice.
- The user once said Claude's repulsion formula was wrong. It matched the code; restating it precisely (as above, with the ordered-pairs note) settled it. Always derive formulas from `objectives.py`.
- Semi-Distance builds C per batch from the batch's labels. Semi-Force builds the full n×n int8 matrix once in the notebook: 4.90 GB for `emnist_mnist`, kept on the device. It takes the batch block with `make_sub_matrix`.
- Pipeline: load data → pretrain autoencoder (reconstruction) → k-means init of the RBF centres → train → evaluate (ACC, PUR, NMI, ARI), save Excel and t-SNE.
- Softmax temperature is 0.25, fixed in code (`autoencoder.py:73`).
- The name "Semi-DCSS" is the project, never a method label. The distance method is always "Semi-Distance-DCSS".

---

## 3. Repository layout and conventions

```
Semi-DCSS/
├── semi_dcss/                  the Python package (all code)
│   ├── __init__.py
│   ├── autoencoder.py          GenericAutoencoder, Autoencoder (MLP), CD_Autoencoder (CNN); pretrain, k-means init, 3 training loops
│   ├── objectives.py           soft_silhouette, entropy, semi_supervised_loss, attraction_force, repulsion_force  (CRLF line endings)
│   ├── rbf.py                  RBF layer (clustering head)
│   ├── constraints.py          class Constraints: make_constraint_matrix, make_distance_matrix, make_sub_matrix, keep_value
│   ├── printing.py             class EpochPrinter + column lists for the per-epoch table
│   ├── general_functions.py    General_Functions: Excel saving, plot paths, create_directory
│   ├── visualization.py        t-SNE and other plots
│   ├── evaluation.py           Evaluator: ACC, PUR, NMI, ARI
│   └── datasets.py             get_dataset(name, batch_size) and the get_<name>_np loaders
├── notebooks/                  DCSS_Demo, Semi-Distance-DCSS_Demo, Semi-Force-DCSS_Demo
├── datasets/                   Emnist/.gitkeep, Pendigits/pendigits.tra|.tes (only Pendigits is committed)
├── tests/                      5 print-only scripts (no asserts): constraint matrix, distance matrix, keep_value, semi loss, sub matrix
├── docs/
│   ├── ARCHITECTURE.md         full code guide: map, run sequence, training loops, data, outputs, traps, unused code
│   ├── CLAUDE_SKILL.md         working-style skill (guide mode / do-as-told mode)
│   ├── CLAUDE_NOTES.md         this file
│   ├── assets/                 README banner: banner-light.svg, banner-dark.svg + -static versions (reduced motion)
│   └── notes/
│       ├── NEGATIVE_SSIL_EPOCH0.md   guide-mode research note, paused (section 9)
│       └── PRETTY_PRINTING.md        how to add or remove printed columns
├── experiments/ML Experiment Tracker.xlsx   empty template; only the "Example" sheet has made-up rows
├── Dockerfile, Makefile, requirements.txt (CRLF), README.md, LICENSE, .gitignore, .dockerignore
```

Conventions:

- Package and module names are lowercase (`semi_dcss/autoencoder.py`). Imports look like `from semi_dcss.constraints import Constraints`.
- The first cell of every notebook switches to the repo root, then imports:
  ```python
  if os.path.basename(os.getcwd()) == 'notebooks':
      os.chdir('..')
  sys.path.insert(0, os.getcwd())
  ```
- All paths in code are relative to the repo root: `./datasets/`, `./Results/`. `datasets.py:11` has `folder_path = './datasets/'` (lowercase; Linux is case-sensitive).
- Lines marked `# markos` are deliberate user changes. Never flag them as bugs: `autoencoder.py:207` sums `Soft_Sil` without `sil_lambda`, `:277` sums it with `sil_lambda`. `:349` also sums it with `sil_lambda`, with no marker.
- `.gitignore`: `*.png`, `*.pyc`, `.ipynb_checkpoints/`, `datasets/*/`, `__pycache__`, `Results`, `.idea`. `.dockerignore`: `.venv/`.
- Branch names: `mk-<topic>`. Commit messages are short and lowercase ("adding pretty printing").

---

## 4. Code facts worth knowing

### Key locations (as of `81adcbe`)

| What | Where |
|---|---|
| Softmax temperature 0.25 | `autoencoder.py:73` (`forward_softMax`) |
| k-means init | `autoencoder.py:112` |
| Pretraining | `autoencoder.py:140` |
| DCSS loop | `autoencoder.py:165`. Printer at `:171`, `df_eval` row at `:225`, print at `:228` |
| Semi-Distance loop | `autoencoder.py:232`. Printer at `:238`, row at `:296`, print at `:297` |
| Semi-Force loop | `autoencoder.py:301`. Printer at `:307`, row at `:368`, print at `:369` |
| `set_path` | `autoencoder.py:373` |
| Losses | `objectives.py`: `soft_silhouette` :8, `entropy` :27, `semi_supervised_loss` :45, `attraction_force` :49, `repulsion_force` :53 |
| Constraint helpers | `constraints.py`: `make_constraint_matrix` :5, `make_distance_matrix` :31, `make_sub_matrix` :37, `keep_value` :40 |
| Pretty printing | `printing.py`: `EpochPrinter`; `METRICS`, `DCSS_COLUMNS`, `SEMI_DISTANCE_COLUMNS`, `SEMI_FORCE_COLUMNS` at the bottom |

### Logging and printing

- Every epoch prints one row of an aligned table (`EpochPrinter`), with the header once before the first row. The columns are grouped: Losses │ Constraint(s) │ Metrics.
- Loss values are **sums over batches**. `Avg Entropy` and `Avg SSil` (DCSS only) are means. ACC/PUR/NMI/ARI are computed once per epoch.
- In DCSS, `Cl L` and `Entropy` are ×λ and `SSil` is the plain sum. In both semi loops, `Cl L`, `Entropy`, `SSil`, `Semi L`, `Attr L` and `Rep L` are all ×λ.
- `df_eval` has 7 columns in all loops: `Rec_Loss, Cl_Loss, Soft_Sil, Accuracy, Purity, Nmi, Ari`. Entropy and the constraint terms are printed, not saved. The user said they don't care about what's saved right now.
- To add a column: add `(name, format[, width])` to the column list **and** `'name': value` to that loop's `printer.print_row(...)`. A missing value gives `KeyError` at the end of epoch 1. To remove a column, edit only the list. Full how-to: `docs/notes/PRETTY_PRINTING.md`.
- The user finds `printing.py` dense (tuples, one-line comprehensions). Claude offered a more readable rewrite with identical output. They haven't answered.
- The pretraining print (`Epoch: N, Loss: …`) is unchanged.

### Other facts

- `general_functions.py` has an unused `import torch`, left in on purpose when the constraint helpers moved out.
- `General_Functions().create_directory` is still used by `autoencoder.py` (weights folder).
- Traps (results folder naming, `Weigths` typo, `torch.load` without `map_location`, pandas < 2 for Excel, unseeded DCSS, etc.) are listed in `docs/ARCHITECTURE.md` section 8.

---

## 5. Environment, Docker and how to test

### This Mac

- Apple Silicon (arm64), macOS, zsh. No NVIDIA GPU.
- Host `python3` has **no torch**, so project code can't run on the host. Run it in Docker.
- The file system is case-insensitive. Renames that only change case need two steps: `git mv a.py tmp.py && git mv tmp.py A.py`.
- Real experiments run on a separate machine with an NVIDIA GPU (CUDA). `Results/` is not on this Mac. The only copy of results here is the saved output cells of the committed notebooks. **Rerunning a notebook erases its results**, so never suggest a rerun without checking that the outputs are recorded somewhere.

### Docker

- Image `semi-dcss` (python:3.10-slim, torch 2.7.1+cu128, pandas 1.4.4, python_mnist 0.7, jupyterlab). About 15.7 GB, already built on this Mac.
- Containers: `semi-dcss-cpu` (exists on this Mac) and `semi-dcss-gpu` (GPU machine). The repo is mounted at `/app`, the working directory. JupyterLab is on port 8888.
- Makefile targets: `make` (help), `setup-cpu` / `setup-gpu` (build, then start), `build`, `start-cpu` / `start-gpu` (create the first time, `docker start -a` after that), `check-docker`. **Containers are never removed**; the user wants that.
- GPU setup was never tested here. If the first `make start-gpu` fails, the container is left broken. Remove it with `docker rm semi-dcss-gpu` and try again.
- Start the CPU container in the background: `docker start semi-dcss-cpu`. Get the Jupyter token: `docker exec semi-dcss-cpu jupyter server list`. The token changes each start.

### Test recipes that worked

- **Tests:** `docker exec semi-dcss-cpu python tests/test_constraint_matrix.py`, and the same for the other 4.
- **Throwaway run without the main container**, with a heredoc. `-i` is required, or the script never reaches Python:
  ```bash
  docker run --rm -i -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/app" -w /app semi-dcss python - <<'EOF'
  ...python...
  EOF
  ```
- **Smoke test of the training loops:** Pendigits, `Autoencoder` (MLP), `n_epochs=2`, call each training function. This checks wiring only; the metrics mean nothing.
- **Run a notebook headless and keep its outputs:** `jupyter nbconvert --to notebook --execute --inplace X.ipynb` inside the container. Never do this on the 3 method notebooks (it erases results).
- **Static import check:** parse every `.py` and notebook with `ast`, and check that each `from semi_dcss.X import Y` resolves, matching file names case-sensitively (`os.listdir`, not `os.path.exists`, because macOS ignores case). Last result: 26 imports, no problems.

---

## 6. Datasets

- `dataset_name` maps to `get_<name>_np()` in `semi_dcss/datasets.py`. The table of names, classes and files is in the README and in `ARCHITECTURE.md` section 6.
- The notebooks use `emnist_mnist` (DCSS, Semi-Force) and `emnist_balanced_digits` (Semi-Distance). The user said MNIST is what they mainly care about.
- `digits` and `letters` both load EMNIST **balanced**. Only `emnist_mnist` loads different files. Letters keep their original labels (A–J = 10–19).
- Train and test files are merged. Everything is min-max scaled.

### EMNIST: what the code needs (verified)

- 8 files in `datasets/Emnist/`, kept **gzipped** (`python-mnist`'s `select_emnist()` sets `gz=True` and opens `<name>.gz`):
  - `emnist-mnist-{train,test}-images-idx3-ubyte.gz`, `emnist-mnist-{train,test}-labels-idx1-ubyte.gz`
  - `emnist-balanced-{train,test}-images-idx3-ubyte.gz`, `emnist-balanced-{train,test}-labels-idx1-ubyte.gz`
- Source: NIST's `https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip` (562 MB; files are inside a `gzip/` folder).
- Steps given to the user:
  ```bash
  cd ~/Downloads && curl -L -O https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip
  cd <repo> && unzip -j ~/Downloads/gzip.zip 'gzip/emnist-mnist-*-ubyte.gz' 'gzip/emnist-balanced-*-ubyte.gz' -d datasets/Emnist
  docker exec semi-dcss-cpu python -c "from semi_dcss.datasets import get_dataset; [print(n, get_dataset(n, 256)[2].shape) for n in ['emnist_mnist', 'emnist_balanced_digits']]"
  ```
  Expected: `emnist_mnist (70000, 1, 28, 28)` and `emnist_balanced_digits (28000, 1, 28, 28)`. These counts come from the EMNIST sizes and were not run.
- As of this writing, `datasets/Emnist/` on this Mac holds only `.gitkeep`.
- `datasets/*/` is git-ignored, so new dataset files don't get committed. The Pendigits files and `Emnist/.gitkeep` are tracked anyway.

---

## 7. Git and GitHub workflow

- Work happens on `mk-<topic>` branches or directly on `main` when the user says so. The user commits, pushes, opens the PR and merges it. Then they say "updated and back to main".
- PRs so far: #1 `mk-constraint-matrix`, #2 `mk-restructure`, #3 `mk-code-restructure`, #4 `mk-makefile`, #5 `mk-constraints-refactoring`.
- PyCharm warns about line separators on `objectives.py` and `requirements.txt`. They have CRLF endings from upstream; a moved file counts as new, so the warning shows up. Harmless. Explain it in two lines if asked.

---

## 8. Editing gotchas

- **Notebooks:** edit them as JSON. Load, change `cell["source"]` (a list of lines), and write back with `json.dumps(nb, indent=1, ensure_ascii=False) + "\n"` to keep the diff minimal. The last line of a cell has no trailing `\n`, so match on stripped line bodies.
- Never strip or change notebook **outputs** (they hold the results).
- **zsh:** quote globs in commands (`--include='*.md'`), or zsh errors out before the command runs.
- Don't chain a command that may fail (e.g. `git rev-parse` of a missing ref) in front of one that must run.
- `docs/notes/NEGATIVE_SSIL_EPOCH0.md` has **historical** line numbers. Don't "fix" them.
- After editing, check `git diff` for accidental changes (whitespace, line endings).

---

## 9. History

### Before 2026-12-27 (from git and notes)

- November to December 2026: the user added the constraint matrix, the semi-supervised (distance) loss, the attraction/repulsion forces, seeds, the Semi-Force notebook, tests and the experiment tracker.
- 2026-12-19: a guide-mode session (Claude as mentor asking questions) on why the soft silhouette is negative at epoch 0 in DCSS. The user changed the DCSS prints (`# markos` lines, `Avg Entropy`, `Avg SSil`). That note is **paused at Step 3, Q4** (`docs/notes/NEGATIVE_SSIL_EPOCH0.md`).
- `docs/CLAUDE_SKILL.md` (the working-style skill) was written in an earlier session.

### 2026-12-27 (this session), in order

1. The off-target "advisor" answer and the user's rejection (section 1).
2. Repo structure: code files from the repo root, `Datasets/` and `Evaluations/` → `semi_dcss/`; notebooks → `notebooks/`; `Code-Tests/` → `tests/`; docs → `docs/`; tracker → `experiments/`. The EMNIST placeholder `.gitgnore` (typo) became `.gitkeep`. The user deleted `TASKS.md` and `Constraint-Matrix_Demo.ipynb` themselves.
3. The user renamed `Datasets/` → `datasets/`. Claude fixed `datasets.py:11` to match (Linux is case-sensitive).
4. Rewrote `README.md` from scratch to the user's structure, then made it more visual. Method names: DCSS, Semi-Distance-DCSS, Semi-Force-DCSS. The formula table was checked by the user.
5. Rewrote `docs/ARCHITECTURE.md` for all 3 methods. Updated `docs/CLAUDE_SKILL.md`.
6. Notebook renames: one rename went to the wrong notebook and was swapped back with `git mv`.
7. Renamed the training functions: `train_semi_supervised_autoencoder` → `train_semi_distance_autoencoder`, `train_semi_forces_autoencoder` → `train_semi_force_autoencoder`. `train_autoencoder` (pure DCSS) is unchanged. Notebook call sites were updated.
8. Lowercased all module names, with two-step `git mv`.
9. Added the `Makefile` (setup/build/start, CPU/GPU, containers kept) and tested it on this Mac (CPU). It worked, including the restart path.
10. Moved the constraint helpers from `general_functions.py` into `semi_dcss/constraints.py` as `class Constraints`. Losses untouched. Only the Semi-Force notebook needed a change, because it builds the full matrix itself; the Semi-Distance notebook only calls the training method.
11. Pretty printing: a scratch notebook with options A (aligned table), B (with ▲/▼) and C (every 10th epoch). The user picked **Option A**, saw it run in an example notebook, then had it integrated (`printing.py` + `print_row` in the 3 loops). Scratch and example notebooks were deleted. Added `docs/notes/PRETTY_PRINTING.md`. Committed and pushed by the user.
12. EMNIST download guide given in chat (section 6). Not yet in the README.
13. This file.
14. README banner: an animated SVG (points scatter → constraints → clusters) in `docs/assets/`, light/dark plus static reduced-motion versions, shown with a `<picture>` block under the README title. The final SVGs were built in a separate session from a consultant's spec. Theme switching was checked in Chrome.
15. Cleanup: removed the v1 banner, the banner spec and the merged local branch `mk-constraints-refactoring`. Fixed `CLAUDE_SKILL.md` line refs and the method label in `ARCHITECTURE.md`.

---

## 10. What the saved notebook outputs show (on `main`, 2026-12-27)

Facts only, from the output cells. The epoch lines are still in the old `Ep: ...` format until the notebooks are rerun.

| Notebook | Dataset, seed | Epoch 0 | Epoch 99 |
|---|---|---|---|
| DCSS | `emnist_mnist`, no seed | ACC 0.84, NMI 0.78, Avg SSil −0.0796 | ACC 0.90, NMI 0.91, Avg SSil 0.4341 |
| Semi-Distance-DCSS | `emnist_balanced_digits`, 42, `semi_lambda` 0.8 | ACC 0.91, Semi L −369,822.76 | ACC 0.10, NMI 0.00, Semi L −22,780,765.35 |
| Semi-Force-DCSS | `emnist_mnist`, 6, λ 0.0005 / 0.0005 | ACC 0.90, NMI 0.89 | ACC 1.00, NMI 1.00 |

Don't comment on these unless the user asks.

---

## 11. Open items (raised, not answered or not requested)

| Item | Status |
|---|---|
| README has no download steps for EMNIST, HAR or Waveform | EMNIST steps exist only in chat (section 6). README steps vs Git LFS was asked, no answer |
| Readable rewrite of `printing.py` (named fields, comments, same output) | Offered, no answer |
| Unused `import torch` in `general_functions.py` | Mentioned only |
| Tests are print-only, with no asserts | Not raised as a task |
| `ML Experiment Tracker.xlsx` is an empty template | Not raised as a task |
| `NEGATIVE_SSIL_EPOCH0.md` guide session | Paused at Step 3, Q4 |
| `semi_dcss/__pycache__/` exists locally | Git-ignored, harmless |

---

## 12. Other Claude-side context

- **Auto-memory** (Claude Code, this Mac only, not in the repo): `~/.claude/projects/<this repo>/memory/`. Two entries:
  - *Scope and style:* answer only what's asked, short and direct; "organise" = repo structure, not research critique; what worked was proposal → yes → `git mv` → no commit → exact report.
  - *Results live in notebook outputs:* runs happen on a CUDA box; `Results/` isn't on this Mac; reruns erase results.
- **`docs/CLAUDE_SKILL.md`:** the working-style skill, with guide mode vs do-as-told mode, explanation style, the docs style and how to double-check. It agrees with section 1. When in doubt, section 1 of this file reflects the latest feedback.
- **Scratchpad scripts** from this session (the import checker, notebook generators) lived in a temporary folder and won't survive. Rebuild them from the descriptions in sections 5 and 8 if needed.
