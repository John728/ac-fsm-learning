# Continual finite-state learning with interpretable neuronal assemblies

**For the manuscript, start with [manuscript_figures.ipynb](manuscript_figures.ipynb).**
It renders the five [TeX-ready PDFs](figures/) from tracked measurements.
See [FIGURES.md](FIGURES.md) for data sources, protocols and interpretation.
Run `python -m revision.manuscript` for PDF export alone.

## Supporting experiments

Open **[reviewer_audit.ipynb](reviewer_audit.ipynb)** for the final reviewer-by-reviewer
audit and targeted checks: trained-core freezing, readout learning rate, gentler
state-capacity learning, a two-symbol automaton, and a literal nested phoneme
chain. See [AUDIT_SYNTHESIS.md](revision/AUDIT_SYNTHESIS.md) for measured findings
and [REVIEWER_RESPONSE_MAP.md](revision/REVIEWER_RESPONSE_MAP.md) for all numbered
comments, exact claim limits, and remaining manuscript edits. The separate
[AUDIT_PROTOCOL.md](revision/AUDIT_PROTOCOL.md) identifies the adaptive readout check.

Open **[continual_finetuning_and_r31.ipynb](continual_finetuning_and_r31.ipynb)** for
the latest joint retention/noise tuning and the direct R3.1 test of converging
histories and counting cycles. It includes all exploratory settings, frozen
selection, fresh confirmation, actual State populations and publication figures.
See [FOLLOWUP_SYNTHESIS.md](revision/FOLLOWUP_SYNTHESIS.md) for the conclusions and
manuscript-ready wording, and [FOLLOWUP_PROTOCOL.md](revision/FOLLOWUP_PROTOCOL.md)
for the declared plans and adaptive additions.

Open **[continual_tuning.ipynb](continual_tuning.ipynb)** for the parameter-only
follow-up: lower learning rates, session schedules, larger neuronal areas and
training exposure. It includes the full discovery screen, locked selection,
independent confirmation, publication figures and a cell for tuning parameters.
The measured conclusions are in [TUNING_SYNTHESIS.md](revision/TUNING_SYNTHESIS.md).

Open **[reviewer_studies.ipynb](reviewer_studies.ipynb)** for the new experiments,
paper figures, numerical tables and interpretation for the manuscript rewrite.
The four-area Assembly Calculus model is unchanged: the studies vary data,
training exposure and State-area size, and add matched experimental controls.

The notebook covers state readability/capacity, ten successive learning sessions,
eight successive phoneme extensions, paired neuron-code corruption, every
single phoneme edit against an edit-distance decoder, and a paired prefix-transfer
experiment. Acquisition, retention, state separation and population preservation
are measured separately.

## Install and open

Python 3.11 or newer. Keep the `pyac` repository alongside this checkout, using
commit `2ac1e3b` for the recorded experiments.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ../pyac
python -m pip install -r requirements.txt
jupyter lab reviewer_audit.ipynb
```

Use `jupyter lab continual_tuning.ipynb` to open the parameter follow-up instead.
All four revision notebooks normally read their portable saved results and regenerate figures.
The follow-up plans and all measured runs live in `revision/tuning_results/`;
its design is recorded in [TUNING_PROTOCOL.md](revision/TUNING_PROTOCOL.md).
For a fresh recomputation, move both `runs.json.gz` and `lexical_runs.json.gz`
out of `revision/tuning_results/` before enabling its experiment switch.
The saved [manifest](revision/tuning_results/manifest.json) records the environment
and artifact hashes. The prior reviewer-study archive is independent.

Start Jupyter at the repository root. Default execution reads the saved results
and regenerates the figures; it requires no model training, dictionary download
or external service. Set `RUN_EXPERIMENTS = True` to execute the declared studies;
completed configurations are reused. For a full fresh recomputation, temporarily
move `revision/results/runs.json.gz` out of the results directory before enabling
that switch; completed per-run checkpoints are normally packed and removed.
The full grid is a substantial CPU job.
An optional C compiler accelerates normalization; otherwise the same operations use
NumPy/SciPy. `revision/PROTOCOL.md` records the data generation, budgets, controls and analysis
choices, including the separately declared exposure follow-up.

## Results and figures

- [Final audit figure collection](revision/audit_figures/reviewer_audit_figures.pdf):
  five vector figures with individual PDFs and 350-dpi PNGs alongside them.
  `revision/audit_results/` contains all 60 conditions, execution sources, plans
  and integrity manifest. Default notebook execution uses these saved archives;
  fresh training requires moving `runs.json.gz`, `chain_runs.json.gz` and
  `readout_runs.json.gz` out of that directory before enabling `RUN_EXPERIMENTS`.

- [Latest follow-up figure collection](revision/followup_figures/followup_figures.pdf):
  vector PDFs and 350-dpi PNGs; rates/exposure, proportional size, R3.1 behavior,
  state decoding and recorded populations. Packed measurements and source
  provenance are in `revision/followup_results/`. To recompute this notebook's
  simulations, move its `runs.json.gz` out of that directory and enable
  `RUN_EXPERIMENTS`; every locked plan is then run with bounded workers.
- [Parameter-study figure collection](revision/tuning_figures/continual_tuning_figures.pdf):
  vector PDF plots, with individual PDFs and 350-dpi PNGs beside it.
- [Methods and reviewer coverage](revision/MANUSCRIPT_NOTES.md): text to adapt for
  the manuscript and a comment-by-comment evidence map.
- [Scientific synthesis](revision/SYNTHESIS.md): measured findings, consequences
  for the claims, reviewer coverage and manuscript-ready numerical paragraphs.
- [Figure collection](revision/figures/paper_figures.pdf): all paper figures in
  one PDF. Individual vector PDFs and 350-dpi PNGs are in `revision/figures/`.
- `revision/results/runs.json.gz`: portable raw per-run results, including every
  seed and the full successive-learning accuracy matrices.
- `revision/results/summary.json`: descriptive means, sample SDs and paired
  summaries. Repeated words/noise draws do not inflate the network sample size.
- `revision/results/campus_populations.npz`: actual neuron IDs for the illustrative
  population comparison, with its protocol in `campus_example.json`.
- `revision/results/manifest.json`: artifact integrity and verification record.

All results are conditional on the declared model, finite vocabularies and
training budgets. The synthesis reports limitations and negative results as well
as improvements. No new plasticity rule, inhibition mechanism, feedback path or
acoustic speech-recognition pipeline is introduced.

## Code

`revision/core.py` calls the existing `pyac` simulator directly. `studies.py` runs
the primary studies; `followup.py` contains the acquisition-based exposure
comparison; `report.py` renders the figures and summaries. `run.py` is a bounded
local process runner with configuration-keyed checkpoints. The notebooks use
these functions rather than duplicating simulation code. The latest experiment
worker is `revision/joint_followup.py`; its report and artifact verification are
`followup_report.py` and `followup_artifacts.py`. The earlier `followup.py` remains
the original acquisition-stopping experiment.

The earlier [paper.ipynb](paper.ipynb), its three helper modules and `artifacts/`
preserve the first-submission figures, summaries and recordings as reference
material. They are separate from the new reviewer-study measurements. Earlier
prototypes and diagnostics remain recoverable from Git commit `6e97f94`.

## Checks

```bash
python -m pip install -e '../pyac[dev]'
python -m pytest checks
```

Checks protect frozen evaluation, literal frozen-core controls, supervision
boundaries, corruption counts, graph/corpus construction and artifact integrity.
The new measurement wrapper was also checked against direct simulator calls for
identical neuronal populations and weights. See `revision/literature.md` for the
primary literature used to guide the measurements and interpretation.
