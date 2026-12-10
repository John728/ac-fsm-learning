# Continual finite-state model learning with neuronal assemblies

Start with **[paper.ipynb](paper.ipynb)**. It walks through the submitted paper's
four-area model, parameters, lexicon and Figures 1–5, and writes PNG/PDF figures
to `output/`. The notebook is committed with readable outputs.

## What is reproducible

The original simulation scripts and raw result caches were excluded by the old
`.gitignore` (`scripts/*`, `scripts`, `data`). They were absent from the checkout,
Git history/objects and the local recycling bin checked on 10 December 2026.

- **Default:** redraw the published figures from retained rounded aggregate
  tables and displayed matrices. This reproduces the reported curves, not the
  underlying simulations. Original figure assets remain alongside the summaries.
- **Fresh simulations:** set `RUN_FRESH = True` in the notebook. The reconstructed
  model executes capacity, independent extension, lexical extension and input
  corruption experiments, including a frozen-core control. `PROFILE = "smoke"`
  is a functional check; `"paper"` uses the submission's replication counts and
  training budgets. These are new measurements; exact original graph generation,
  seed schedules and some evaluation details are unavailable.
- **Retained neuron IDs:** the notebook independently measures preservation in
  five population recordings. These belong to a separate prefix-gated lexical
  capture, not the missing raw data for every published figure.

Do not describe the default run as a fresh empirical reproduction. Do not use
fresh reconstructed measurements to silently replace submission results.

## Install and run

Python 3.11 or newer. Clone `pyac` alongside this repository and use commit
`2ac1e3b` (recorded in `artifacts/provenance.json`). No public package release is
assumed. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ../pyac
python -m pip install -r requirements.txt
jupyter lab paper.ipynb
```

Keep the notebook at the repository root. Run all cells in order. The default
run requires no network or dictionary download and no model training. Fresh
full runs are sequential and may take hours. Outputs stay in ignored `output/`;
reference artifacts are never overwritten. The tested package versions
for this cleanup are recorded in `artifacts/validation.json`; this is a tested
configuration, not a cross-platform lockfile.

## Layout

```text
paper.ipynb            narrative, parameters, figures and experiment entry point
model.py               four-area construction, training, decoding and metrics
experiments.py         reconstructed experimental protocols
plots.py               figure rendering from explicit data
requirements.txt       notebook dependencies
checks/                focused model/provenance checks
artifacts/
  published_summary.json  transcribed means, SDs and displayed matrices
  lexicon.json            exact recovered 28+8 pronunciations
  provenance.json         source hashes, pyac revision and known discrepancies
  validation.json         checks actually performed during cleanup
  reference/              original figures and source result notes
  populations/            five retained captures and original manifests
REVISION_PLAN.md       reviewer work plan and acceptance criteria
```

Older notebooks, diagnostic sweeps, plotting trials and unrelated results were
removed from the active tree. They remain recoverable from Git commit `6e97f94`.
The old README's binary-DFA and five-area results are not the submitted paper's
four-area experiments.

## Scientific issues to resolve before revision

1. **Figure 3 protocol:** published values match the prefix-gated table, although
   the manuscript says plasticity was active throughout extension. The saved
   unfrozen table differs. Both records are retained; neither is silently chosen
   as the true manuscript protocol.
2. **Evaluation mismatch:** population-corruption clean accuracy is 95.0%, while
   lexical clean recognition is 99.3%. Original evaluation code is missing.
3. **Figure 5 interpretation:** pre-extension suffix rows are displayed as zeros.
   Actual retained recordings can evoke suffix populations before extension;
   these zeros do not prove new State populations were created by learning.
4. **State counts:** 52 states/51 transitions before extension, 64/63 afterwards,
   counting the root. Exactly 12 states and transitions are added.

The model learns prefix-history representations and does not explicitly merge
functionally equivalent histories. Terminal labels do not feed back into the
State–Transition circuit. Capacity, retention and readout are separate metrics.
See [REVISION_PLAN.md](REVISION_PLAN.md) before starting new reviewer experiments.

## Focused checks

Install the development extra from the adjacent simulator, then run:

```bash
python -m pip install -e '../pyac[dev]'
python -m pytest checks
python -m ruff check model.py experiments.py plots.py checks
```

These checks protect frozen evaluation, output supervision boundaries, exact
corruption counts, the recovered corpus and reference-artifact integrity. They
do not assert a desired scientific accuracy.
