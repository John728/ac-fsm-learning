"""Build the reviewer-study notebook from measured run files and figure code."""

from pathlib import Path

import nbformat as n

ROOT = Path(__file__).resolve().parents[1]
c = []


def md(s):
    c.append(n.v4.new_markdown_cell(s))


def code(s):
    c.append(n.v4.new_code_cell(s))


md("""# Reviewer studies: interpretable neuronal assemblies during continual sequence learning

This notebook evaluates the paper's **unchanged four-area AC model** and organizes the evidence for the rewritten manuscript. It separates state stability, state separation, acquisition, retention and structural preservation. All results below are computed from new simulations; no published summary arrays are used.

The study responds to four experimental requests: State-size/frozen-core capacity comparisons (R3.2/R4.6), successive learning without replay (R3.3/R4.7), repeated phoneme extensions (R4.5/R4.10), and population/whole-symbol robustness with a symbolic decoder (R3.5/R4.9). Additional measurements reuse these runs. The model is unchanged; there are no new plasticity rules, feedback pathways or inhibition mechanisms.""")
code("""from pathlib import Path
import json, os, sys, subprocess
import numpy as np
from IPython.display import Image, Markdown, display
ROOT = Path.cwd().resolve()
assert (ROOT / "revision/studies.py").is_file(), "Start Jupyter from the repository root"
sys.path.insert(0, str(ROOT))
from revision import report

# All simulation settings and seed lists are defined in revision/run.py and PROTOCOL.md.
# Finished results are validated/reused, so rerunning the notebook normally renders in seconds.
RUN_EXPERIMENTS = False
WORKERS = 6
# Optional extra configurations can be copied from revision.run.configs() and edited.
# Example: {"study":"capacity","q":32,"alphabet":8,"ns":4000,
#           "topology_seed":11,"seed":41101,"beta":0.003}
EXTRA_CONFIGURATIONS = []  # Keep empty when regenerating the declared paper figures.
if RUN_EXPERIMENTS:
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable,"-m","revision.run","--workers",str(WORKERS)],check=True,env=env)
    subprocess.run([sys.executable,"-m","revision.followup"],check=True,env=env)
    for configuration in EXTRA_CONFIGURATIONS:
        subprocess.run([sys.executable,"-m","revision.run","--worker",json.dumps(configuration)],check=True,env=env)

runs = report.load()
summary = report.summarize(runs)
report.render_all(runs)
print("Completed simulations:", summary["completed_runs"])

def pm(stat, scale=100, digits=None):
    digits=(3 if scale==1 else 1) if digits is None else digits
    return f"{scale*stat['mean']:.{digits}f} ± {scale*stat['sd']:.{digits}f}"
def table(header, rows):
    display(Markdown("| " + " | ".join(header) + " |\\n|" + "|".join(["---"]*len(header)) + "|\\n" +
                     "\\n".join("| " + " | ".join(map(str,row)) + " |" for row in rows)))
def figure(name, caption):
    display(Image(filename=str(ROOT/"revision/figures"/(name+".png"))))
    display(Markdown(caption))""")
md("""## Model and experimental controls

Input I, Transition A and Output O contain 2,000 neurons. State S contains 2,000 neurons except in the requested 4,000/8,000-neuron intervention. Every active dynamic area selects k=30 winners. Directed connections have p=0.2 in the core and p=0.4 to Output. Hebbian rates are 0.003 and 0.40; incoming L1 normalization follows plastic updates. Each input symbol updates A then S. The terminal label is taught once after the complete sequence. Output has no feedback into the core.

Input and Output codes are predefined disjoint seeded populations; State and Transition identities are never clamped. Frozen controls share the same initial graph, disable core plasticity **and core normalization**, and still train Output. Frozen evaluation disables both plasticity and normalization. The measurement wrapper uses `pyac` directly; population traces and final weights were checked against direct simulator calls.

Top-1 decoding uses the first reference in a tie. **Unique-correct** accuracy counts ties as unresolved. **Tie-fractional** accuracy assigns 1/t to the correct class when t classes tie. The whole-phoneme comparison uses tie-fractional accuracy for both decoders to avoid arbitrary vocabulary-order advantages. Curves show mean ± one sample standard deviation across five paired network/dataset instances. Corruption trials are averaged within each network before computing variability.""")
md("""## 1. State readability, State size and alphabet diversity

Capacity runs use five paired topology/network instances. Random binary tree topology is held fixed across alphabet conditions; sibling edges retain distinct symbols even with a binary alphabet. Q includes the empty root, which is omitted from state decoding. Each model trains for 25 epochs; epoch-25 populations are decoded against epoch-24 references. This assesses trained history representations under continuing learning, not an unseen-string classification test.

The State-size intervention changes only State, keeping k, the other area sizes, connection probabilities and plasticity fixed. It also changes incoming connectivity statistics; it should not be interpreted as a universal memory-capacity scaling law. Actual paths, prefix visits, number of leaves and symbol updates are saved alongside every run. A fixed number of epochs does not equalize total symbol exposure across tree sizes; these curves should not be presented as an exposure-controlled capacity law.""")
code("""figure("01_capacity", "**Figure 1. Readability and representation geometry.** (a) Direct state decoding across tree size. (b) The requested State-size intervention at Q=64, with ties treated as unresolved. (c) Same-state stability, nearest-rival overlap and their margin for the plastic core. (d) Alphabet diversity at Q=32. Shading is ±1 SD over paired graph/network instances.")
rows=[]
for r in sorted(summary["capacity"],key=lambda r:(r["alphabet"],r["q"],r["ns"],r["beta"])):
    rows.append([r["q"],r["alphabet"],r["ns"],"plastic" if r["beta"] else "frozen",pm(r["accuracy"]),pm(r["strict"]),pm(r["terminal"])])
table(["Q","Alphabet","State neurons","Core","State top-1 (%)","Unique-correct (%)","Terminal (%)"],rows)""")
md(
    """**Interpretation.** Stability alone does not establish distinct state identities. A frozen deterministic core can give identical reference/query populations without learning. The learned core must therefore be assessed for separation and robustness alongside stability. A State-only enlargement may leave collisions unresolved; both State and Transition readouts are shown for that intervention. Independent uniform k-neuron populations give expected pairwise overlap k/N, while the maximum rival overlap also depends on how many populations are compared; the saved matched random-population reference separates this effect from learning-induced collisions."""
)
md("""## 2. Ten successive learning sessions without replay

Each network first learns eight base sequences, then receives two new sequences in each of ten sessions. Additions include prefix extensions, internal branches and four genuinely new root branches using reserved initial symbols. Selected continuations grow beyond the base length while sharing an established four-symbol prefix. Base length 20 retains the paper's long-sequence setting; length 6 supplies a shorter-history control. The actual growing prefix counts are reported below. No old sequence is replayed during training; frozen evaluation is used only for measurement. Trajectory preservation averages overlap over old sequence positions against each sequence's introduction checkpoint; repeated shared prefixes therefore contribute at each occurrence.

The primary exposure-controlled study uses 12 epochs per new session. Comparators are an untrained random core with learned Output, and a learned core frozen after base acquisition. All classifiers face the same growing candidate vocabulary. A control that preserves all State populations can still lose word recognition through Output competition; these are distinct outcomes.""")
code("""figure("02_successive_learning", "**Figure 2. Acquisition, retention and structural preservation.** (a,b) Recognition on old sequences and acquisition of the current additions under fixed session budgets. (c) Old trajectories compared with their populations at introduction. The average pools all earlier cohorts, so its composition changes across sessions; base-only recognition is reported below. (d) Recognition of each introduction cohort after subsequent sessions; unavailable future cohorts are masked.")
rows=[]
for r in summary["continual"]:
    rows.append([r["length"],r["control"],pm(r["base"]),pm(r["final_old"]),pm(r["final_base"]),pm(r["final_new"]),pm(r["original_preservation"],1),pm(r["forgetting"])])
table(["Base length","Control","Initial base (%)","Final old (%)","Final base (%)","Final new (%)","Original overlap","Forgetting (pp)"],rows)""")
code("""table(["Base length","Final prefix states, root included","Exactly distinct State populations (%)"],
      [[r["length"],pm({**r["prefix_count"],"mean":r["prefix_count"]["mean"]+1},1,1),pm(r["distinct_fraction"])]
       for r in summary["continual"] if r["control"]=="learned"])""")
md("""## 3. Training exposure as a diagnostic

The first fixed-budget stream motivated a bounded exposure follow-up. The AC equations, initial networks and sequence streams are unchanged. A session ends when both new labels are recognized correctly **without ties**, with a maximum of 12 epochs. Old-label retention is never used for stopping. Seed 41100 is the exploratory instance; the other four declared instances provide confirmation. The fixed-budget study remains visible in full.

This tests whether retention depends on unnecessary exposure after successful acquisition. It is a training-protocol comparison, not a new AC learning rule or a guarantee of indefinite retention.""")
code(
    """figure("07_exposure_followup", "**Figure 3. Exposure and retention.** Dashed lines use 12 epochs per session; solid lines stop on strict new-label acquisition. Both use identical streams and initial networks. The first panel isolates the original eight-word cohort, the second pools all earlier labels, and the third reports exposure chosen using only the new labels. These measures can reveal different retention effects.")"""
)
md("""## 4. Successive phoneme-sequence learning

The exact 28 base pronunciations and eight extensions are stored in `artifacts/lexicon.json`. There are 52 states/51 transitions initially and 64/63 after extension, counting the root. Exactly 12 states/transitions are added. The eight new words are introduced one at a time in seeded orders, without replay; each receives 20 presentations. A batch condition with the same per-word exposure is also measured.

Fully active plasticity is compared with an explicitly named oracle control that gates core plasticity on known prefixes. We separately measure old-word recognition, old-population preservation, shared-prefix reuse and suffix-population overlap before versus after learning. A suffix response that already exists before teaching is measured rather than represented by a zero row.""")
code("""figure("03_phoneme_extensions", "**Figure 4. Repeated word acquisition and population reuse.** (a) Base-word retention and acquisition of the current addition across eight extension sessions. Prefix gating is an oracle control. (b) Per-word established-prefix reuse and the measured before/after overlap of the suffix response. Word order varies across seeded runs; no suffix response is zeroed for display.")
rows=[]
for r in summary["lexical"]:
    rows.append(["plastic" if r["beta"] else "random",r["protocol"],pm(r["base"]),pm(r["retention"]),pm(r["all_extension_recognition"]),pm(r["old"]),pm(r["preservation"],1)])
table(["Core","Protocol","Initial base (%)","Final base (%)","All eight extensions (%)","Final old (%)","Old-path overlap"],rows)""")
code("""from revision.core import longest, prefixes
lexicon=json.loads((ROOT/"artifacts/lexicon.json").read_text())
base_sequences={w:tuple(lexicon["pronunciations"][w]) for w in lexicon["base_words"]}
known=set(prefixes(base_sequences))
rows=[]
for word in lexicon["extension_words"]:
    sequence=tuple(lexicon["pronunciations"][word]);m=longest(sequence,known)
    measured=[w for run in runs["lexical"] if run["configuration"]["beta"]==.003
              for session in run["extensions"]["successive_unfrozen"]["sessions"]
              for w in session["words"] if w["word"]==word]
    rows.append([word," ".join(sequence[:m])," ".join(sequence[m:]),
                 str(min(w["prefix_length"] for w in measured))+"–"+str(max(w["prefix_length"] for w in measured)),
                 pm(report.stats([w["prefix_reuse"] for w in measured]),1),
                 pm(report.stats([w["suffix_prepost"] for w in measured]),1)])
table(["Word","Prefix in base lexicon","Remaining phonemes","Prefix length at introduction","Prefix reuse","Suffix before/after"],rows)""")
md("""### A measured camp-to-campus example

The following illustration is a separate seed-41100 recording: train the base vocabulary for 25 epochs, then present campus 20 times with plasticity active throughout and no replay. Every displayed value is computed from recorded neuron IDs. State rows use post-acquisition reference populations; Output rows use predefined target populations. Before-learning suffix responses are not masked.

Identical clean State membership does not mean that synaptic weights did not change. It also does not establish that learning created a previously absent suffix population. The new terminal association and the evoked State trajectory are measured separately.""")
code("""figure("08_recorded_populations", "**Recorded population illustration.** Actual State-reference and Output-target overlaps before/after one campus acquisition. The dotted boundary marks the four-phoneme camp prefix. The example supports the measured interpretation in the synthesis; it is one illustration, not an additional independent five-seed performance estimate.")
example = json.loads((ROOT / "revision/results/campus_example.json").read_text())
print("Prefix membership preserved:", example["same_prefix_membership"])
print("Suffix membership before/after:", example["suffix_prepost_membership"])
print("Old recognition:", example["old_before"]["accuracy"], "→", example["old_after"]["accuracy"])
print("Campus recognition:", example["campus"]["accuracy"])""")
md("""## 5. Paired corruption of the neuronal input code

For each corrupted symbol, the same intended neurons are removed across three conditions: erasure, random-neuron replacement and competing-symbol replacement. Trials are paired across learned/frozen networks. Replacement conditions preserve k; erasure deliberately reduces input activity and is a diagnostic. Seven corruption levels and ten trials per word are evaluated on the 28 base words.

The erasure comparison tests whether lost intended activity can explain similar random/competing degradation. Comparable accuracies alone cannot prove a unique internal mechanism. All evaluation probes are checked to leave weights unchanged.""")
code("""figure("04_population_robustness", "**Figure 5. Behaviour and population similarity under paired input corruption.** (a) Word recognition and (b) overlap with the corresponding clean State trajectory. Removal-only activity is distinguished from fixed-k replacement. Learned and frozen controls use identical initial connectivity and paired corruption streams.")
rows=[]
for r in summary["noise"]:
    if r["rho"] in (0,.2,.4,.6):rows.append(["plastic" if r["beta"] else "random",r["mode"],r["rho"],pm(r["accuracy"]),pm(r["overlap"],1)])
table(["Core","Corruption","Fraction","Recognition (%)","State overlap"],rows)""")
md("""## 6. Every possible single phoneme edit and a symbolic decoder

Every single deletion, insertion and nonidentity substitution is enumerated using the fixed phoneme alphabet. Words are equally weighted; valid edit operations are uniformly weighted within each word. Repeated observed strings keep their generative probability mass. Both neural and minimum-edit-distance lexicon decoders receive the identical strings and candidate vocabulary.

Expected accuracy under uniform tie breaking is reported for both methods. An exact channel ambiguity ceiling is computed by choosing the most probable source word for each observed string under this declared single-edit distribution. This ceiling is not an accuracy prediction for arbitrary speech errors. No acoustic recognition claim is made.""")
code("""figure("05_whole_phoneme_errors", "**Figure 6. Recognition after one whole-phoneme edit.** Bars compare plastic and random neuronal cores with minimum unit-edit-distance lexicon decoding. Accuracy is macro-averaged over words and averaged fairly over ties. Black marks show the exact ambiguity ceiling of the specified edit channel; SD bars describe variation across neural networks.")
rows=[]
for r in summary["edits"]:rows.append(["plastic" if r["beta"] else "random",r["kind"],pm(r["neural"]),pm(r["trie"]),pm(r["ceiling"]),pm(r["neural_ties"])])
table(["Core","Edit","Neuronal (%)","Edit-distance (%)","Channel ceiling (%)","Neuronal ties (%)"],rows)""")
md("""## 7. Does an established prefix help a new continuation?

From the same base checkpoint, independently train a new length-20 sequence with either an established length-10 prefix or an unfamiliar length-10 prefix. Both conditions have the **same length-10 suffix and same terminal target**. Record 16 training presentations and ten paired 20%-corrupted test realizations at every epoch. Old-word retention is measured afterwards. Five paired networks are used.

This separates measured population reuse from a functional transfer claim. It can support a benefit, show no clear benefit, or expose a trade-off. The small paired study does not isolate every possible prefix-content/curriculum effect and is not used to change the AC model.""")
code("""figure("06_functional_reuse", "**Figure 7. Acquisition with established and unfamiliar prefixes.** (a) Clean new-label acquisition and (b) recognition under 20% neuron substitution. Both conditions start from the identical checkpoint and use the same suffix. Curves include every predeclared epoch.")
rows=[]
for name in ("established","unfamiliar"):
    r=summary["reuse"][name];rows.append([name,pm(r["first_clean_acquisition_censored17"],1,1),pm(r["noisy_epoch1"]),pm(r["noisy_epoch16"]),pm(r["old_retention"])])
table(["Prefix","First clean acquisition","Noisy epoch 1 (%)","Noisy epoch 16 (%)","Final old (%)"],rows)
diff=summary["reuse"]["paired_final_noisy_advantage"]
print("Observed paired final noisy advantage, percentage points:",100*diff["mean"])
display(Markdown("Both endpoints are at ceiling; zero sample variance does not establish equivalence."))""")
md("""## Synthesis for the manuscript

The generated `revision/SYNTHESIS.md` interprets the completed results, recommends which figures belong in the main paper, and maps each conclusion to reviewer requests. Statistical variability is reported across independent graph/network instances; individual words, states and repeated noise draws do not inflate the network sample size.

This evidence supports claims only for the tested prefix structures, vocabularies, learning budgets and corruption distributions. High stability does not imply separation; clean recognition does not imply noise tolerance; successful acquisition does not imply preservation; and a readable representation is not an explicitly minimized automaton.

## Literature guiding the analysis

- [Papadimitriou et al. (2020)](https://doi.org/10.1073/pnas.2001893117): assembly operations and their model assumptions.
- [Dabagia et al. (2024)](https://proceedings.mlr.press/v237/dabagia24a.html): assembly sequences and trained finite-state constructions; clarify the difference in intermediate-state supervision.
- [Lopez-Paz and Ranzato (2017)](https://arxiv.org/abs/1706.08840) and [Chaudhry et al. (2018)](https://arxiv.org/abs/1801.10112): session accuracy matrices and separation of acquisition from forgetting.
- [Madar et al. (2019)](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006932): explicit coding/measurement assumptions when discussing population separation.
- [Fusi and Abbott (2007)](https://doi.org/10.1038/nn1859): exposure and finite-memory considerations; its quantitative theory is not assumed to apply directly here.

The reviewer-suggested Cheng and Yang papers are assessed in `revision/literature.md`. Their approaches are discussed without importing new AC mechanisms or unrelated benchmark pipelines.""")
closing = c.pop().source
introduction, literature = closing.split("## Literature guiding the analysis", 1)
md(introduction)
code('display(Markdown((ROOT / "revision/SYNTHESIS.md").read_text()))')
md("## Literature guiding the analysis" + literature)
nb = n.v4.new_notebook(
    cells=c,
    metadata={
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        },
        "language_info": {"name": "python"},
    },
)
n.write(nb, ROOT / "reviewer_studies.ipynb")
print("Wrote", len(c), "cells")
