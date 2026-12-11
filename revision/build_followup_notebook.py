"""Build a readable, data-first notebook for the joint tuning and R3.1 tests."""

from pathlib import Path

import nbformat as n

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(n.v4.new_markdown_cell(s))


def code(s):
    cells.append(n.v4.new_code_cell(s))


md("""# Fine-tuning continual recognition and testing genuine finite-state structure

This notebook asks two separate questions about the paper's unchanged four-area
Assembly Calculus model:

1. Can extension learning rates and teaching exposure jointly preserve old words
   and make new words robust to input noise?
2. **R3.1:** Do neural populations represent reusable finite states beyond unique
   prefixes, including converging histories and cycles?

No new area, AC learning rule, replay, prefix gate or intermediate state clamp is
introduced. Earlier experiments remain in `reviewer_studies.ipynb` and
`continual_tuning.ipynb`. The prospective design and adaptive follow-up boundary
are recorded in `revision/FOLLOWUP_PROTOCOL.md`. All completed settings are retained.
Default execution rebuilds the figures from portable measured results.""")
code("""from pathlib import Path
import json, os, sys
import numpy as np
from IPython.display import Image, Markdown, display
ROOT=Path.cwd().resolve()
assert (ROOT/"revision/joint_followup.py").exists(), "Open Jupyter at the repository root"
sys.path.insert(0,str(ROOT))
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
from revision.joint_followup import load, campaign, OUT
from revision import followup_report as report

RUN_EXPERIMENTS=False
WORKERS=8
if RUN_EXPERIMENTS:
    for filename in ("discovery_plan.json","additional_discovery_plan.json","confirmation_plan.json","size_discovery_plan.json","size_confirmation_plan.json","r31_plan.json"):
        if (OUT/filename).exists():
            campaign(json.loads((OUT/filename).read_text()),WORKERS)
runs=load()
from revision.followup_artifacts import verify
verification=verify(runs)
summary=report.render(runs)
print("Completed simulations:",len(runs))

def pm(s):
    return f"{100*s['mean']:.1f} ± {100*s['sd']:.1f}"
def table(header,rows):
    display(Markdown("| "+" | ".join(header)+" |\\n|"+"|".join(["---"]*len(header))+"|\\n"+
                     "\\n".join("| "+" | ".join(map(str,r))+" |" for r in rows)))
def figure(name,caption):
    display(Image(filename=str(ROOT/"revision/followup_figures"/(name+".png"))))
    display(Markdown(caption))""")
md("""## 1. Joint retention and robustness

Use the actual paper vocabulary: 28 base words and eight additions. Input,
Transition, State and Output each have N=2,000 neurons with k=30 active. Core
connection probability is .2 and Output connection probability .4. The graph is
Input→Transition, State→Transition, Transition→State, State→State, State→Output
and Transition→Output. Incoming L1 normalization accompanies plastic updates.
Input symbols and terminal labels use predefined disjoint k-neuron encoders;
State and Transition memberships are never clamped. Base training
ordinarily uses 25 epochs, core rate .003 and readout rate .4. Then each addition receives
only its own training presentations. Old words are never replayed. All settings
for a seed, N/k setting and base-training budget have bit-identical base weights; addition order
is paired across all settings. The adaptive check also trains the base for 50
epochs, and tests readout .2 for the 40-presentation condition. These are declared
in the protocol before independent confirmation.

Discovery uses two network/order pairs and three noise trials per word. It varies
extension core rate and presentations together, including inverse-square-root
schedules. Noise replaces 20% of active Input neurons **at every symbol**.

Selection uses only discovery results. At most two additional settings are frozen
before five fresh paired networks/orders, with ten noise trials per word. The
additional base-50/readout-.2 checks are explicitly adaptive and exploratory.
Base and extension clean recall must both reach 95% when feasible; among these,
maximize the weaker of base clean and new-word noisy recall. The practical joint
target additionally requires 75% new-word noisy recall. The two fixed controls are
original .003/20 and the previously tested .001/20. This is parameter tuning,
not proof that catastrophic interference has been generally solved.""")
code("""figure("01_joint_discovery", "**Figure 1. Complete paired discovery screen.** Rates are extension core rates; × denotes presentations of each new word. Readout rate is .4 except the explicitly marked O .2 condition; base training is 25 epochs unless marked base 50. Mean ± sample SD across two networks; dashed lines mark the declared clean/noisy targets. These exploratory results do not provide independent confirmation.")
rows=[]
for s in summary['discovery']:
    rows.append([report.label_condition(s['condition']),pm(s['base_clean']),pm(s['new_clean']),pm(s['base_noise']),pm(s['new_noise'])])
table(['Extension rate; presentations','Old clean (%)','All new clean (%)','Old noisy (%)','All new noisy (%)'],rows)
selection=json.loads((OUT/'selection.json').read_text())
print('Frozen additional settings:',selection['names'])""")
code("""figure("02_joint_confirmation", "**Figure 2. Independent confirmation.** Base-word trajectories, final clean recall of all eight additions, and noisy recall of all eight additions are separate. Shading/error bars are sample SD across five paired networks; dots are individual networks. Each setting has its own matched original control. The final new-word metric includes every earlier addition, not just the most recent one.")
table(['Setting','Initial base (%)','Final old clean (%)','All new clean (%)','Old noisy (%)','All new noisy (%)'],
      [[report.label_condition(s['condition']),pm(s['initial_base']),pm(s['base_clean']),pm(s['new_clean']),pm(s['base_noise']),pm(s['new_noise'])] for s in summary['confirmation']])
for s in summary['confirmation']:
    ok=s['base_clean']['mean']>=.95 and s['new_clean']['mean']>=.95 and s['new_noise']['mean']>=.75
    print(s['name'],'meets all three mean targets:',ok)
contrasts=json.loads((OUT/'contrasts.json').read_text())
table(['Setting vs original','Outcome','Paired change (pp)','95% t interval (pp)'],
      [[s['condition'],s['metric'],f"{100*s['paired_difference']['mean']:+.1f}",
        f"[{100*(s['paired_difference']['mean']-s['paired_difference']['ci95_halfwidth']):+.1f}, {100*(s['paired_difference']['mean']+s['paired_difference']['ci95_halfwidth']):+.1f}]"] for s in contrasts if s['condition']!='r0.003_e20'])""")
md("""## 2. R3.1: known automata, unknown internal populations

The reviewer asks whether different histories can converge to a reusable state,
and whether a loop returns to that state. Prefix-tree recognition alone cannot
answer this. We test three known target automata:

| Task | Hidden states | Transition on a | Transition on b | Terminal acceptance |
|---|---:|---|---|---|
| Last symbol | 2 | State “last was a” | State “last was b” | Last symbol was a |
| Parity of a | 2 | Toggle | Self-loop | Even number of a symbols |
| Count a modulo 3 | 3 | Advance around cycle | Self-loop | Count divisible by 3 |

**Only a terminal yes/no output is taught.** No hidden-state identity is supplied
to State or Transition. Multiple histories share an output class, unlike the
paper's unique word identities. This diagnostic therefore tests an extension of
the *task*, using the same model and terminal teaching mechanism. Output has no
feedback into the recurrent core. Ground-truth hidden states are used only for
analysis.

Train every nonempty binary string of length 1–4 (30 strings), for 50 shuffled
epochs. Test all 480 strings of lengths 5–8 and 24 distinct strings per true state
at each length 12, 20 and 40. The tests have no overlap with training. Original
core .003, reduced .0001 and frozen random core share network seeds; all retain
readout learning .4. Five fresh networks per setting/task. Checkpoints at 0, 10
and 50 epochs are retained, including actual population memberships.

For binary predictions, equal weight is given to acceptance and rejection; chance
is 50%, including modulo three. The separately recorded macro-average over true
states would give a constant rejector 2/3 on modulo three and is **not** the
balanced binary score shown here.""")
code("""figure("03_r31_behavior", "**Figure 3. Behavioral generalization.** Binary balanced strict accuracy after 50 epochs; a tie is an error. Mean ± SD across five networks. Training-history success and longer-history performance are reported separately. The dashed line is the constant-class balanced baseline, 50%. The explicit target automata give 100% by construction and are ground truth, not fitted neural baselines.")
table(['Automaton','Core setting','Train (%)','Unseen 5–8 (%)','Length 12 (%)','Length 20 (%)','Length 40 (%)'],
      [[report.TASKS[t],report.MODELS[m]]+[pm(next(s['balanced'] for s in summary['r31'] if s['task']==t and s['name']==m and s['epoch']==50 and s['split']==sp)) for sp in ['train','unseen','length12','length20','length40']]
       for t in report.TASKS for m in report.MODELS])""")
md("""## 3. Does classification correspond to reusable internal states?

Classification alone can succeed without one population per automaton state.
Fit one State-population centroid for each true state using training histories
only, then decode the state of held-out histories by population overlap with
these centroids. This is an **offline probe**; its true-state labels never enter
AC learning. Accuracy is macro-averaged across true states, including all three
states of the modulo-three task. A decoder tie is an error. Training-history
decoding is in-sample because its caps fit the centroids; only held-out decoding
tests generalization.

Also compare actual State caps of different held-out histories matched on length
and final symbol. Equivalent-history overlap must be compared with
inequivalent-history overlap: a population that collapses for every history
has perfect “reuse” but cannot represent the target machine. For the last-symbol
control, equivalent versus different states is necessarily also a comparison
of final input symbols; this positive control is matched only on length. The
counting tasks additionally match final symbol.""")
code("""figure("04_r31_state_decoding", "**Figure 4. State decoding on unseen histories.** Centroids use training histories only. Dashed lines are 1/number-of-states (50% or 33.3%). Mean ± SD across networks. This is a probe of population information, not an added model readout or an explicit automaton extraction algorithm.")
figure("05_r31_convergence", "**Figure 5. Direct convergence on unseen histories.** Every binary length-5 string is included (32 histories), grouped by final symbol for display only. The same original-rate network is shown before and after training; seed 59001 was declared in advance. Each entry uses actual recorded State neuron IDs. Bright blocks show input-driven convergence, which aligns with the last-symbol task. Hidden-state labels were never clamped.")
figure("06_r31_matched_histories", "**Figure 6. Equivalent versus different hidden states.** The last-symbol positive control matches history length only; matching its final symbol would also fix its target state. Parity and modulo-three pairs match both length and final symbol. Similar overlap in the two groups indicates that shared population membership does not specifically track target-state equivalence. Pair scores are averaged within each network first; SD is across five networks.")
figure("07_r31_cycle_populations", "**Figure 7. Actual population returns around cycles.** Input is a, aa, …, a²⁰. Every entry is intersection size divided by k for the final State caps; rightmost panels show target-state equivalence. The same prospectively declared seed 59001 is shown for both tasks and every model, without selecting a successful example. These small matrices are diagnostic raster images embedded in vector PDFs.")""")
md("""## Proportional network size

A separate exploratory check doubles every area from N=2,000/k=30 to N=4,000/k=60,
keeping k/N=.015. This changes both area size and active population size and roughly
quadruples the potential synapses; it is not a size-only causal intervention.
Two original/reduced extension rates use the same discovery word orders. Its own
selection is frozen separately: only a setting passing all three joint targets
receives five fresh confirmation networks, matched with the corresponding 2,000/30
control already in the main confirmation. Failed size settings remain reported.""")
code("""figure("08_proportional_size", "**Figure 8. Proportional enlargement on the paper vocabulary.** Both N and k double, all four areas change, and graphs/encoders across sizes are not nested. Defaults are 25 base epochs, 20 presentations per addition and readout .4. The title identifies exploratory versus independent confirmation evidence. Dashed lines mark the declared targets.")
for phase in ['size_discovery','size_confirmation']:
    if summary[phase]:
        print(phase)
        table(['Setting','Old clean (%)','All new clean (%)','All new noisy (%)'],
              [[s['name'],pm(s['base_clean']),pm(s['new_clean']),pm(s['new_noise'])] for s in summary[phase]])
print('Size selection:',json.loads((OUT/'size_selection.json').read_text())['selected'])""")
md("""## Interpretation and limitations

The rate/exposure screen identifies a stability/robustness tradeoff. Lowering the
extension rate preserves more old words but weakens noisy recognition of new
ones. Longer teaching restores roughly the original cumulative core plasticity
and the original forgetting. Neither independently confirmed longer-exposure
candidate escapes this tradeoff. Extra base epochs reduced initial recognition
in discovery, and proportional enlargement also missed the joint target.

R3.1 has a concrete positive result: unseen histories converge into populations
corresponding to the last input symbol. In the declared example network, `aaa`
and `baa` have exactly the same 30-neuron State cap, as do `aa` and `aaa` (a
self-loop). These illustrative training histories are complemented by complete
held-out length-5 matrices and five-network tests. Parity and modulo-three
counting do not generalize reliably. The evidence supports input-driven state
convergence; general task-dependent state recovery is not demonstrated.

All three automata use identical input strings and shuffle orders, differing
only in terminal labels. Recorded State memberships on the shared training, unseen 5–8 and loop
histories are identical across tasks for each matched seed, rate and checkpoint. Terminal supervision trains Output,
but cannot guide recurrent learning toward the desired equivalence classes.
The last-symbol result therefore demonstrates input-driven convergence, not
automatic discovery of arbitrary task-specific minimal states.

Read `revision/FOLLOWUP_SYNTHESIS.md` for the measured conclusions and proposed
paper wording. A finite stream is not indefinite retention. Two discovery seeds
and five confirmation seeds constrain precision; confidence intervals use paired
network differences, not words or noise draws as independent samples. These
simple synthetic automata do not exhaust finite-state learning, and an offline
centroid decoder is one diagnostic rather than a proof of state equivalence.

The distinction between behavior and state abstraction follows the evaluation
concerns in [Weiss, Goldberg & Yahav, ICML 2018](https://proceedings.mlr.press/v80/weiss18a.html).
Their extraction procedure is not added here. No claim of minimal-FSM recovery
follows from recognizable prefix populations or successful terminal outputs.

## Reproducibility and parameters

Set `RUN_EXPERIMENTS=True` to execute missing configurations from the locked plan
files. Portable packed runs count as completed; to rerun every simulation, move
only `revision/followup_results/runs.json.gz` out of the checkout before execution.
Measured records include configurations, word order, cohort scores, actual R3.1
populations and source hashes. Source ZIP and manifest preserve the execution
code; no raw model snapshots are required to regenerate figures. Failed settings
remain in the archive. All reported evaluation leaves network weights unchanged.""")
code("""display(verification)
# To explore a new parameter setting, keep its records separate from the locked plans:
# from revision.joint_followup import lexical
# custom=dict(task="lexical", phase="custom", seed=60001, order_seed=70001,
#             condition=dict(name="custom",beta=.002,epochs=20,schedule="constant",
#                            n=2000,k=30,base_epochs=25,output=.4),
#             noise_trials=10)
# result=lexical(custom)  # Explicit new simulation; not a cached paper result.
# report.lexical_metrics(result)""")
nb = n.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
    },
)
n.write(nb, ROOT / "continual_finetuning_and_r31.ipynb")
print("Notebook cells", len(cells))
