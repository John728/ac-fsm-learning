"""Build a short, results-first notebook for the final reviewer audit."""

from pathlib import Path

import nbformat as n

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(n.v4.new_markdown_cell(s))


def code(s):
    cells.append(n.v4.new_code_cell(s))


md("""# Final reviewer audit: simple checks within the submitted model

This notebook closes specific gaps found when rereading **all numbered reviewer
comments**, without changing AC equations or adding a new model. The prospective
plans are in `revision/AUDIT_PROTOCOL.md`; every completed condition is retained.
The response map is `revision/REVIEWER_RESPONSE_MAP.md`. Earlier experiments and
locked selections remain independent. These are targeted fresh follow-up tests,
not a new hyperparameter search or universal optimality claim.

Default execution reads portable saved measurements, verifies provenance, and
regenerates the tables and publication figures. Five network instances are the
replicate unit; error bars and ± values show sample SD, not uncertainty across
individual words or test strings.""")
code("""from pathlib import Path
import os, sys, json
ROOT=Path.cwd().resolve()
assert (ROOT/'revision/reviewer_audit.py').exists(), 'Start Jupyter at the repository root'
sys.path.insert(0,str(ROOT))
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
from IPython.display import display, Markdown, Image
from revision import reviewer_audit as experiment
from revision import audit_report as report
from revision.audit_artifacts import verify
RUN_EXPERIMENTS=False
WORKERS=8
if RUN_EXPERIMENTS:
    if not (experiment.OUT/'runs.json.gz').exists():
        experiment.campaign(WORKERS)
    if not (experiment.OUT/'chain_runs.json.gz').exists():
        import subprocess
        subprocess.run([sys.executable,'-m','revision.audit_chain'],check=True)
    if not (experiment.OUT/'readout_runs.json.gz').exists():
        import subprocess
        subprocess.run([sys.executable,'-m','revision.audit_readout'],check=True)
verification=verify()
summary=report.render()
print(verification)
def pm(s): return f"{100*s['mean']:.1f} ± {100*s['sd']:.1f}"
def table(header,rows):
    display(Markdown('| '+' | '.join(header)+' |\\n|'+'|'.join(['---']*len(header))+'|\\n'+'\\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)))
def figure(name,caption):
    display(Image(filename=str(report.FIG/(name+'.png'))))
    display(Markdown(caption))""")
md("""## 1. Can a simpler control preserve retention and noise tolerance together?

Five fresh network/order pairs, original 28+8 word vocabulary. All four conditions
restore **identical trained base weights**: 25 epochs at core .003 / Output .4.
Extensions receive twenty presentations each, without replay. Only extension
core/Output rates change. Freezing means freezing the **trained** core, while
Output remains plastic. All eight additions and all candidate labels seen so
far are included. Noise replaces 20% of active neurons **at each input symbol**;
ten draws per word are averaged within network. This is not phoneme edit noise.

The .1 Output condition has fewer effective readout updates at the same exposure;
its failure is under this budget, not a claim that a low readout rate can never
learn. Freezing is an ablation/operating restriction, not a new recurrent learning
mechanism.""")
code("""figure('01_retention_controls','**Figure 1. Fresh matched lexical controls.** Mean ± sample SD across five paired networks. Original: core .003 / Output .4; reduced: .001/.4; freeze trained core: 0/.4; Output .1: .003/.1. Noise uses neuron replacement, not whole-symbol errors.')
table(['Extension setting','Initial old','Final old clean','All new clean','Old noisy','All new noisy'],[[report.NAMES[name]]+[pm(s[k]) for k in ['initial_base','base_clean','new_clean','base_noise','new_noise']] for name,s in summary['lexical'].items()])""")
md("""## 2. State capacity: test the learning rate before adding more neurons

Repeat Q=64, alphabet=8, State N=2000 and k=30 on the same five original topology/
network pairs, changing core beta to .0001. Compare with the archived .003 and
literal frozen-random controls. All use 25 epochs and the same reference procedure:
epoch-24 reference populations versus epoch-25 populations on the **same trained
prefixes**. This measures readability, not held-out sequence generalization.
A frozen deterministic representation is expected to match itself well, so high
readability alone does not prove a benefit of learning.""")
code("""figure('02_capacity_rate','**Figure 2. Learning-rate contribution to readability.** Five paired graphs; State N=2000, k=30, alphabet=8, Q=64 including inactive root. Unique-correct readout treats overlap ties as unresolved. Same-state stability and maximum-rival similarity are separate measurements.')
table(['Core rate','Unique-correct readout','Same-state overlap','Nearest-rival overlap'],[[name]+[pm(s[k]) for k in ['strict','same','nearest']] for name,s in summary['capacity'].items()])""")
md("""## 3. R3.1: a task requiring two symbols

Classify whether a string ends in **ab**. The minimal target DFA has three states:
ends in a; ends in ab; neither. Unlike the last-symbol positive control, seeing
the last symbol alone is insufficient. Train only terminal yes/no labels on all
30 strings of lengths 1–4, fifty shuffled epochs. Test all 480 unseen strings of
lengths 5–8 and 24 samples per true state at each length 12/20/40. Three core
conditions use five fresh paired networks; Output beta remains .4. An explicitly
adaptive paired follow-up tests Output .1 at core .003, after the initial
State/readout mismatch was observed. Its recurrent caps are required to match
the original .4 Output runs exactly. No further rates are selected.

The last-symbol-only rule “yes if final symbol is b” reaches **83.3% balanced
accuracy** on exhaustive lengths 5–8 and 75% on the state-balanced longer samples.
A constant-label rule reaches 50%; an exact symbolic DFA reaches 100%. These are
different reference points. State-centroid decoding uses true states only in an
offline probe fit on training histories; it never changes the neuronal network.
Output receives both State and Transition, so successful classification alone
would not establish that State has recovered the three-state machine.""")
code("""figure('03_two_symbol_dfa','**Figure 3. Ends-in-ab held-out behavior and State decoding.** Five paired networks, epoch 50; mean ± sample SD. Dashed behavior curve is the fixed last-symbol rule; dotted references are 50% constant-label balanced accuracy and 1/3 State-decoding chance. All training/epoch-10 outcomes are retained below.')
table(['Core','Epoch','Split','Balanced recognition','State decoding','Last-symbol rule'],[[s['name'],s['epoch'],s['split'],pm(s['balanced']),pm(s['decode']),pm(s['last_symbol'])] for s in summary['dfa']])""")
md("""### A clearer positive R3.1 result: observed two-symbol suffix states

Post-run inspection found a regularity stronger than a high probe score: across
all five original-rate networks, every recorded held-out history with the same
last two symbols evokes the **same exact State cap**, and the four suffixes have
four distinct caps. Every tested one-symbol continuation follows the expected
suffix shift. The random and reduced-rate controls are analysed identically.
The plot uses seed 61001 (the lowest planned seed) for illustration; all-network
checks, not that illustration, establish the result.

This interpretation is explicitly post-run. The circuit forms an input-driven
four-state suffix representation, without being told those state identities.
It is not the minimal three-state ends-in-ab machine: aa and ba remain distinct
although both correspond to the same target DFA state. Its native terminal
classifier also remains imperfect. This strengthens the internal-representation
claim while preserving the limits on target-dependent FSM learning.""")
code("""figure('05_observed_suffix_states','**Figure 5. Recorded non-prefix State structure.** Black marks active neurons in the four 30-neuron caps of seed 61001. Histories ending in the same two symbols share an exact cap across all retained unseen lengths 5–8 and sampled lengths 12/20/40, in all five original-rate networks. Each of 448 observed one-symbol transitions per network follows the suffix-state table. This is an observed finite test result, not an arbitrary-length proof or a minimal target DFA.')
table(['Core','Seed','Caps per suffix','Total distinct caps','Four distinct suffix states','Transition checks','Violations'],[[s['name'],s['seed'],s['caps_per_suffix'],s['distinct_caps'],s['distinct_four_states'],s['observed_transition_checks'],s['transition_failures']] for s in summary['suffix_machine']])""")
md("""## 4. R4.10: a literal nested word extension

The original eight additions are siblings/extensions of existing words, not a
three-word chain. Here teach **camp → campus → campuses**, with campus and then
campuses each receiving twenty presentations after the usual 28-word base.
The CMU dictionary's second campuses pronunciation is used (stress removed):
K AE M P AH S IH Z. Five fresh networks compare .003, .001 and frozen trained
core, all with Output .4, without replay. Encoders reserve the original 36 labels
plus campuses; candidates grow from 28 to 30. This small separate task does not
replace the eight-addition or twenty-session studies.

Measure recognition after both additions and compare actual pre/post State and
Transition memberships. Average the two session overlap values within network
before computing variability across networks. Existing caps may be reused even
when the new output association or its noise tolerance changes.""")
code("""figure('04_nested_chain','**Figure 4. Final recognition after campus then campuses.** Five fresh paired networks; clean and 20%-neuron-replacement results. Error bars are sample SD, with ten noise draws per word averaged within each network. A clean ceiling in this short chain is not evidence of indefinite retention.')
table(['Core','Base clean','Base noisy','camp noisy','campus noisy','campuses noisy'],[[name,pm(s['base_clean']),pm(s['base_noise'])]+[pm(s[w]['noise']) for w in ['camp','campus','campuses']] for name,s in summary['chain'].items()])
table(['Core','Area','Prefix reuse','Suffix pre/post','Parent preservation'],[[name,area]+[pm(s['reuse'][area][k]) for k in ['prefix_reuse','suffix_prepost','parent_preservation']] for name,s in summary['chain'].items() for area in ['state','transition']])""")
md("""## 5. Check the earlier evidence against the exact reviewer requests

The original eight words have only one- or two-phoneme suffixes. Their individual
reuse values answer the request for explicit measurements, but cannot establish
a general suffix-length law. Prefix-tree counts and learned-cap counts are
different: 52 states/51 edges before, 64/63 after, including the empty root.

For the previous last-symbol task, group *distinct equal-length histories with
exactly equal State caps*, then check both one-symbol continuations in the saved
exhaustive test set. Zero violations supports consistency on these observed
transitions. It does not turn input-driven convergence into label-dependent
minimization; equal caps imply equal subsequent deterministic updates. No new
training or selective example search is used for these archive analyses.""")
code("""table(['Word','Prefix lengths','Suffix lengths','Prefix reuse','Suffix pre/post'],[[s['word'],s['prefix_lengths'],s['suffix_lengths'],pm(s['prefix_reuse']),pm(s['suffix_prepost'])] for s in summary['reuse']])
table(['Core','Seed','Exact equal-history pairs','Continuation checks','Violations'],[[s[k] for k in ['name','seed','exact_equal_pairs','one_symbol_continuation_checks','failures']] for s in summary['continuation']])
display(Markdown((ROOT/'revision/AUDIT_SYNTHESIS.md').read_text()))""")
nb = n.v4.new_notebook(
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
n.write(nb, ROOT / "reviewer_audit.ipynb")
