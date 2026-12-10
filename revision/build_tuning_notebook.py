"""Build the reproducible parameter-only continual-learning notebook."""

from pathlib import Path

import nbformat as n

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(n.v4.new_markdown_cell(s))


def code(s):
    cells.append(n.v4.new_code_cell(s))


md("""# Continual learning with smaller rates, rate schedules and larger areas

This follow-up asks whether the paper's existing four-area AC model can retain
successively added sequences better through parameter changes alone. It keeps
multiplicative Hebbian plasticity, incoming L1 normalization, fixed-k competition,
the connection graph, terminal supervision and the absence of replay. It changes
core/readout rates, their session schedules, area sizes and declared exposure.

The earlier reviewer study remains in `reviewer_studies.ipynb`; its negative
results are retained. Here, discovery streams select settings **before** independent
confirmation. The complete selection history and failed settings are included.
`revision/TUNING_PROTOCOL.md` records the design and adaptations.""")
code("""from pathlib import Path
import json, os, sys
import numpy as np
from IPython.display import Image, Markdown, display
ROOT = Path.cwd().resolve()
assert (ROOT / "revision/tuning.py").exists(), "Start Jupyter at the repository root"
sys.path.insert(0, str(ROOT))
from revision.tuning import campaign, load, OUT
from revision import tuning_report as report

# Default execution regenerates all tables and figures from portable measured runs.
# Enabling this switch reruns missing configurations, using completed runs as cache.
RUN_EXPERIMENTS = False
WORKERS = 6
PLAN_FILES = ["screen_plan.json", "additional_screen_plan.json", "followup_plan.json",
              "confirmation_plan.json", "stress_plan.json"]
if RUN_EXPERIMENTS:
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for name in PLAN_FILES:
        path = OUT / name
        if path.exists():
            campaign(json.loads(path.read_text()), WORKERS)
    from revision.lexical_tuning import campaign as lexical_campaign
    lexical_campaign(WORKERS)
    lexical_campaign(WORKERS, moderate=True)
runs = load()
summary = report.render(runs)
from revision.lexical_tuning import load as load_lexical
print("Completed simulations:", len(runs)+len(load_lexical()), "(synthetic:",len(runs),"; vocabulary:",len(load_lexical()),")")
print("Stages:", {s: sum(r["configuration"]["stage"]==s for r in runs)
                   for s in sorted({r["configuration"]["stage"] for r in runs})})

def pm(s, factor=100):
    return f"{factor*s['mean']:.1f} ± {factor*s['sd']:.1f}"
def table(header, rows):
    display(Markdown("| " + " | ".join(header) + " |\\n|" + "|".join(["---"]*len(header)) + "|\\n" +
                     "\\n".join("| " + " | ".join(map(str,row)) + " |" for row in rows)))
def figure(name, caption):
    path=ROOT/"revision/tuning_figures"/(name+".png")
    if path.exists():
        display(Image(filename=str(path)))
        display(Markdown(caption))""")
md("""## Settings and measurement

Input has 2,000 neurons; Transition, State and Output ordinarily have 2,000 each.
All active populations have k=30 neurons. Core connections have p=0.2; connections
to Output have p=0.4. Original rates are core 0.003 and readout 0.40. Increasing
area size normally keeps k and p fixed. A separate proportional-size check
doubles all four areas to 4,000 neurons and k to 60. Graphs at different sizes
are not nested and neuron/edge counts change. Comparisons at the same size share graph seeds and
input streams. There is no Output feedback into State or Transition.

Eight base labels receive six epochs. Ten sessions introduce two labels each,
including shared prefixes, internal branches and previously unused root symbols.
Each evaluation considers **all seen labels**, including earlier additions.
Base lengths 6 and 20 separate shorter and longer histories; selected continuations
grow beyond those lengths. Full generated sequences are saved per run.

Fixed exposure uses 12 epochs per session. Where specified, acquisition stopping
checks only the current two new labels, stopping when both are correct without
ties, with a maximum of 48 epochs. It never consults old-label retention for
stopping. Rates are changed by replacing the simulator's actual immutable
parameter records; they do not merely change a wrapper flag. No cap is clamped
inside State or Transition. The exploratory `core_stopped` exposure freezes core
updates after first acquisition but continues Output teaching to twelve epochs.
Both core and total epochs are saved.

Strict recognition means the correct label is the **unique** best Output match.
Top-1 and tie-fractional scores are also saved. Noise replaces 20% of each input
population with other neurons, retaining its declared k. Noise draws are paired across
settings and averaged within network. Curves and error bars show mean ± sample
SD across networks, not across words or noise draws. Evaluation changes no weights.""")
md("""## 1. Discovery: what actually helps?

The first screen uses two network/stream pairs and fixed exposure. The additional
four joint-rate profiles were declared after the first 12 screen runs and before
any confirmation. This is exploratory evidence; the five independent confirmation
pairs supply the main result. Frozen random core is a diagnostic, never a selected
learned-model remedy.""")
code("""figure("01_discovery", "**Figure 1. Complete fixed-budget parameter screen.** All panels use the same two discovery instances, 28 final labels and twelve epochs per new session. They show final recognition, acquisition of each new pair, and final recognition under population-code corruption. Error bars are sample SD. Slower acquisition must be distinguished from retention.")
rows=[]
for s in summary:
    if s["stage"]=="screen":
        rows.append([s["profile"],pm(s["final_all"]),pm(s["final_base"]),
                     pm(s["acquisition"]),pm(s["base_noisy"]),pm(s["noisy"])])
table(["Setting","Final all (%)","Final original base (%)","New acquisition/session (%)",
       "Initial noisy base (%)","Final noisy all (%)"],rows)""")
md("""## 2. Longer sequences and enough exposure to learn

Selected constant, scheduled and competitive size settings are checked on the
same two discovery pairs at length 20. Fixed-budget and acquisition-stopped
comparisons reveal whether a slower rate only appears to preserve old labels by
failing to learn the new ones. All settings below remain exploratory.""")
code("""rows=[]
for s in summary:
    if s["stage"]=="followup":
        rows.append([s["profile"],s["exposure"],pm(s["initial_base"]),pm(s["final_all"]),
                     pm(s["final_base"]),pm(s["acquisition"]),pm(s["noisy"]),pm(s["core_epochs"],1),pm(s["epochs"],1)])
table(["Setting","Exposure","Initial base (%)","Final all (%)","Final base (%)",
       "New acquisition/session (%)","Final noisy (%)","Core epochs/session","Total epochs/session"],rows)
selection=json.loads((OUT/"selection.json").read_text())
display(Markdown("**Selection frozen before confirmation:**\\n\\n" + selection["rationale"]))
table(["Confirmation condition","Exposure","Maximum epochs"],
      [[c["profile"]["name"],c["exposure"],c["maximum_epochs"]] for c in selection["conditions"]])""")
md("""## 3. Independent confirmation

Five fresh network/stream pairs (52001–52005 / 62001–62005) are shared across
conditions and lengths. No setting is replaced based on these results. Ten
noise draws per word are averaged within each network. Plot all-label retention,
the original cohort and every introduction cohort separately: each answers a
different question.""")
code("""figure("02_confirmation", "**Figure 2. Independent retention curves.** All seen labels (top) and original eight-label cohort (bottom) after each addition session. Bands are ±1 sample SD across five paired instances. Session zero is the base-training endpoint.")
rows=[]
for s in summary:
    if s["stage"]=="confirmation":
        rows.append([s["profile"],s["length"],s["exposure"],pm(s["initial_base"]),
                     pm(s["final_all"]),pm(s["final_old"]),pm(s["final_base"]),pm(s["acquisition"])])
table(["Setting","Base length","Exposure","Initial base (%)","Final all (%)",
       "Final old (%)","Final original base (%)","New acquisition/session (%)"],rows)""")
code("""figure("03_tradeoffs", "**Figure 3. Acquisition, robustness and exposure.** A useful setting must still acquire new labels; strict clean acquisition and recognition after input-neuron corruption are distinct measures. Error bars are sample SD over five networks. Exposure uses no old labels for stopping.")
figure("04_cohort_retention", "**Figure 4. Recognition of every introduction cohort in the original fixed, constant-reduced and inverse-reduced conditions.** Cell values are averaged strict recognition across the five instances. Cohort zero contains the original eight labels; later cohorts contain two labels each. Future cohorts are masked. All panels share a 0–100% scale.")""")
md("""## 4. Twenty successive addition sessions

The locked schedule is also tested on five further fresh pairs (54001–54005 /
64001–64005), with 48 final labels and three noise draws per word. New root
branches continue every third session; the extended generator exactly preserves
the original first ten sessions. These data do not change the selected setting.""")
code("""figure("05_twenty_sessions", "**Figure 5. Twenty-session stress test.** The selected parameter/exposure schedule is unchanged. Each panel averages five fresh instances; bands are sample SD. Vocabulary grows from eight to 48 labels, with seven genuinely new root symbols. This measures finite retention under further load, not indefinite memory.")
rows=[]
for s in summary:
    if s["stage"]=="stress":
        rows.append([s["length"],pm(s["final_all"]),pm(s["final_base"]),pm(s["acquisition"]),pm(s["noisy"])])
table(["Base length","Final all (%)","Final original base (%)","New acquisition/session (%)","Final noisy (%)"],rows)""")
md("""## 5. Direct comparison on the paper's phoneme vocabulary

This separate fixed comparison uses five further fresh network/word-order pairs
(55001–55005 / 65001–65005). The two learned conditions share **bit-identical
base weights** after 25 epochs on the same 28 words. They differ only during the
eight successive word additions: keep core beta 0.003, or reduce it to
0.0001/session. Output beta stays 0.40. Every new word receives twenty
presentations, with no stopping, replay or prefix gating. A literal frozen-random
core receives the same number of presentations. The cohort-specific noise result motivated a separate prospective test of a
moderate constant core rate 0.001 after base training, versus original 0.003, on
five further pairs (56001–56005 / 66001–66005). All conditions are retained and
the second comparison is kept separate. Ten 20%-replacement noise trials per word are paired
across conditions, with all 36 words competing at final evaluation.""")
code("""from revision.tuning_report import lexical_summary
figure("06_phoneme_rate_schedule", "**Figure 6. Post-base core-rate reduction on the paper's vocabulary.** Base-word clean recognition across eight additions, followed by final noisy recognition of the original and added words separately. Means and sample SD use five paired networks. Both learned conditions start from identical base weights and have identical training exposure; only the extension core learning-rate schedule changes.")
figure("07_phoneme_moderate_rate", "**Figure 7. A milder constant-rate reduction.** Five further fresh paired networks compare original core rate 0.003 with post-base core rate 0.001. Base weights and training exposure match exactly within each pair. Noisy recognition is separated by original versus added words, so an overall average cannot hide weaker new-word robustness.")
lexical_results=lexical_summary()
table(["Condition","Initial base (%)","Final base (%)","All eight additions (%)","All 36 words (%)","Noisy original words (%)","Noisy added words (%)","Final noisy all (%)"],
      [[s["condition"],pm(s["initial_base"]),pm(s["final_base"]),pm(s["extensions"]),pm(s["final_all"]),pm(s["noisy_base"]),pm(s["noisy_extensions"]),pm(s["noisy"])]
       for s in lexical_results])""")
md("## 6. Scope of the result and manuscript consequences")
code("""display(Markdown((ROOT/"revision/TUNING_SYNTHESIS.md").read_text()))""")
md("""## 7. Tune a parameter without modifying the simulator

The following cell is disabled by default. Use a fresh seed when investigating a
new choice; do not mix exploratory settings into the locked confirmation table.
Profiles expose the base core rate, extension core/readout rates, schedule and
area sizes and active population size. Base readout rate stays 0.40. Supported schedules are
`constant`, `inverse_core`, `inverse` and `geometric`; exact definitions are in
`revision/tuning.py`. The returned object includes per-label scores, acquisition
curves, populations' preservation, noisy recognition and actual exposure.""")
code("""from revision.tuning import profiles, run
CUSTOM_RUN = False
CUSTOM_PROFILE = dict(profiles()[0], name="custom", base_core=0.0001,
                      core=0.0001, output=0.40, schedule="inverse_core",
                      ni=2000, na=2000, ns=2000, no=2000, k=30)
CUSTOM_CONFIGURATION = dict(stage="custom", profile=CUSTOM_PROFILE,
                            seed=53001, stream_seed=63001, length=6,
                            exposure="stopped", maximum_epochs=48, noise_trials=10)
if CUSTOM_RUN:
    custom_result=run(CUSTOM_CONFIGURATION)
    print(report.metrics(custom_result))""")
md("""## Provenance and literature

`revision/tuning_results/runs.json.gz` preserves every measured run, including the
full cohort accuracy matrix and generated stream. `lexical_runs.json.gz`
preserves all 25 direct phoneme-vocabulary comparisons. Plan files, locked selection,
executed sources and a hash manifest accompany it. Tests check original-model
parity, actual core/readout rate replacement, literal core freezing and frozen
evaluation. Vector PDF and 350-dpi PNG figures are regenerated above.

The interpretation follows the original [Assembly Calculus model](https://doi.org/10.1073/pnas.2001893117)
and distinguishes acquisition from forgetting as emphasized by
[Riemannian Walk](https://arxiv.org/abs/1801.10112). No retention algorithm from
that paper is implemented. [Assembly sequence computation](https://proceedings.mlr.press/v237/dabagia24a.html)
is the closest model literature; different supervision protocols must remain
explicit. See `revision/literature.md` for the broader reviewer-study context.""")

notebook = n.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    },
)
n.write(notebook, ROOT / "continual_tuning.ipynb")
print("Wrote", len(cells), "cells")
