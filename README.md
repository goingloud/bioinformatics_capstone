# Wesley's EEG pipeline (bioinformatics capstone)

Cleans and analyses EEG recorded during the Multi-Source Interference Task (MSIT) from the
[PEARL-Neuro dataset](https://openneuro.org/datasets/ds004796) on OpenNeuro. For each person it
preprocesses the EEG, removes artefacts with ICA + ICLabel,epochs and cleans with autoreject, 
then measures the N2, P3 and LSP ERP components for easy vshard trials. A group analysis compares 
conditions (paired t-tests) and APOE e4 carriers vs non-carriers (Welch t-tests).

**You don't need to download any data yourself.** The code fetches each person's files from
OpenNeuro the first time they're needed (about 300 MB per person).

---

## Quick start (macOS)

**Requires Python 3.11 or newer; tested with Python 3.12.** a standard
`venv` and `pip` make it delete cleanly once you're done since i doubt you want to keep these random big libraries.

### 1. Get the code

Either download it as a ZIP from GitHub (green **Code** button → **Download ZIP**) and
unzip it, or, if you have `git`:

```bash
git clone https://github.com/goingloud/bioinformatics_capstone.git
```

Then move into the project folder (adjust the path if you unzipped somewhere else; a ZIP
download unpacks to `bioinformatics_capstone-main`):

```bash
cd ~/Downloads/bioinformatics_capstone-main
```

### 2. Create an environment and install the packages

This makes a virtual environment in `.venv` inside the project, so nothing is installed
system-wide. (If `python3 --version` is older than 3.11, use e.g. `python3.12` instead.)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Then register the environment with Jupyter so the notebook finds it automatically:

```bash
python -m ipykernel install --user --name bioinformatics_capstone --display-name "bioinformatics_capstone"
```

> `source .venv/bin/activate` only lasts for the current Terminal window. In a new
> window, `cd` into the project folder and run it again before the commands below.
> Your prompt shows `(.venv)` when it's active.

### 3. Open the notebook

Demo I showed in class with a couple extra cells for the group stats at the end

```bash
jupyter lab notebooks/demo.ipynb
```

---

## Running the program

There are two ways in, and they share the same data and results.

### The notebook does step by step for one person(`notebooks/demo.ipynb`)

Walks one participant through every stage with a lot of detail: trial matching, raw vs preprocessed
EEG, the power spectrum before and after filtering, ICA components, autoreject, and the
easy vs hard ERPs with scalp maps. Useful for debugging or checking a partipular persons 
data but more than i want to see in a 80 person run

- Set `SUBJECT = 1` (in the first section) to choose a participant (1–79).
- Sections 1–5 run on their own and take **about 5 minutes** for one person, plus about a minute
  to download them the first time.
- **Section 6 (group analysis) needs the batch run below first.** It reads the saved results
  of everyone processed by `src/run.py`, so run that with at least 2 people (e.g.
  `python src/run.py 3`) before running section 6, or it stops with a "file not found"
  error.
- `INTERACTIVE = False` (the default) draws static plots in the notebook. Setting it to
  `True` opens MNE's interactive browser windows instead (scrollable EEG); this only works
  when running the notebook live on your own machine.

### The batch pipeline (`src/run.py`)

From the project folder, with the environment active:

```bash
python src/run.py 3     # the first 3 people (sub-01 to sub-03), downloading as needed
python src/run.py       # everyone: 79 people, about 7 hours and ~24 GB of data
```

Each person takes about 4–5 minutes, plus about a minute to download. The output includes some
`RuntimeWarning` lines from MNE (e.g. "Did not find any channels.tsv"); these are expected and
harmless. At the end it prints the group statistics and saves to
`raw_data/derivatives/msit_pipeline/`:

| File | Contents |
|------|----------|
| `cohort.tsv` | one row per person: age, sex, APOE e4 count, exclusion reason, QC counts, ERP measures |
| `results.tsv` | hard vs easy paired t-tests for each ERP measure |
| `results_apoe.tsv` | conflict effect (hard − easy), APOE e4 carriers vs non-carriers |
| `erp_measures.png` | bar chart of the measures by condition |
| `sub-XX/` | each person's trials, cleaned epochs and ERPs |

Reruns pick up where they left off: people already cleaned aren't cleaned again.
The APOE comparison needs at least 2 carriers, and the first carrier is sub-32, so run
`python src/run.py 35` or more to get it.

---

## Project layout

```
notebooks/demo.ipynb   step-by-step walkthrough of one person
src/run.py             batch pipeline: download, process, group statistics
src/subject.py         Subject / Cohort data model; the only module that reads or writes files
src/processing.py      trial matching, cleaning, epochs, ERP measures (settings at the top)
src/analysis.py        group statistics and the summary figure
requirements.txt       Python packages (pip)
environment.yml        the same packages for conda (an alternative to steps 1 and 3)
raw_data/              created on first run: the downloaded dataset and all outputs
```
