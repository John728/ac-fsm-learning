# Fine-tuning and R3.1: measured findings for the rewrite

111 completed configurations, 11 December 2026. The four-area graph, multiplicative
Hebbian rule, incoming L1 normalization and terminal-only teaching are unchanged.
There is no replay or intermediate-state clamp. Earlier studies and their frozen
selections remain intact.

The new work establishes a useful positive R3.1 result: different histories can
converge to the same neuronal State cap, and a simple self-loop is observed. It
also sets a clear limit: the tested protocol does not learn reliable parity or
modulo-three counting. Continued parameter tuning improves clean retention but
does not eliminate the retention/robustness tradeoff.

## What was run

- 21 rate/exposure/base-budget settings on two paired discovery network/order
  instances: 42 runs, including every failed setting and the declared adaptive
  base-50/readout-.2 checks.
- Four settings on five fresh paired network/order instances: 20 confirmation
  runs. Two choices were frozen before these runs, alongside original .003/20
  and prior .001/20 controls. The selection was not replaced after confirmation.
- Two proportional-size settings on the same two discovery instances: four runs.
  Neither passed its prospective joint target, so no size confirmation was run.
- Three known automata, three core conditions and five paired networks: 45 runs,
  with recorded populations at initialization, epoch 10 and epoch 50.

The lexical experiment uses the actual 28 base words plus eight additions. Base
training ordinarily uses core .003, readout .4 and 25 epochs. Each addition is
taught alone; no old word is used for learning or stopping after base training.
Noise replaces 20% of active Input neurons at every symbol. Ten noise trials per
word are averaged within each confirmation network. All labels seen so far are
candidates. The headline new-word scores include all eight additions, not only
the last one. Error bars and tables report sample SD across networks, not across
words or corruption draws.

## Independent confirmation: the tradeoff remains

Every setting begins with the same base weights within a paired network, and
initial base recognition is 98.6 ± 2.0%. Readout rate remains .4.

| Extension core rate; presentations per word | Final original words, clean (%) | All eight additions, clean (%) | Original words, noisy (%) | All eight additions, noisy (%) |
|---|---:|---:|---:|---:|
| 0.003; 20× | 85.0 ± 4.7 | 100.0 ± 0.0 | 88.7 ± 2.0 | 80.0 ± 6.9 |
| 0.001; 20× | 95.0 ± 3.2 | 100.0 ± 0.0 | 90.1 ± 1.5 | 65.8 ± 2.7 |
| 0.0015; 40× | 85.0 ± 4.7 | 100.0 ± 0.0 | 88.7 ± 2.0 | 82.8 ± 5.4 |
| 0.002; 30× | 85.0 ± 4.7 | 100.0 ± 0.0 | 88.7 ± 2.0 | 82.5 ± 5.8 |

Reducing the extension rate threefold increases final base recognition by **10.00
percentage points**, with a paired 95% t interval of **[0.39, 19.61]** points.
New-word noisy recall falls by **14.25 points**, interval **[-23.47, -5.03]**.
These are descriptive small-sample intervals, not a multiple-comparison claim.
None of the four confirmed settings meets all three declared mean targets:
95% old clean, 95% new clean and 75% new noisy recognition.

The longer-exposure choices improve new-word noisy recognition modestly: .0015/40
by 2.75 points [0.73, 4.77], and .002/30 by 2.50 [0.95, 4.05], relative to .003/20.
They provide **no base-retention gain**: every base word has the same strict
recognition outcome at every recorded session in all five paired networks.

The nominal core-plasticity budgets are approximately equal:
.003×20 = .002×30 = .0015×40 = .06. Rate times exposure is only a first-order
summary of multiplicative, normalized, population-dependent updates. Nevertheless,
the observed equality of retention trajectories explains why simply adding
teaching to a smaller rate fails to escape the tradeoff. The .001/20 condition
spends one third of that nominal budget and preserves more old words, while new
noise tolerance is weaker.

The earlier independently confirmed decaying-rate clean-retention result remains
valid in `continual_tuning.ipynb`. Its clean success should be accompanied by its
measured noisy-new-word limitation. Do not pool those earlier seeds with the new
confirmation seeds or describe cross-campaign differences as paired effects.

## Failed alternatives are informative

Doubling initial base exposure is not a remedy in this screen. On the same two
discovery networks, base-25 initial recognition is 96.4 ± 5.1%; base-50 initial
recognition falls to 82.1 ± 5.1%. More Hebbian training is not monotonically better
under the tested normalization and competition. This is exploratory evidence,
not a universal stopping rule. Lowering readout .4 to .2 for the .001/40 condition
does not improve its measured clean/noisy cohort means on these two instances.

The proportional-size check doubles **both** N and k in all four areas, retaining
k/N=.015. It roughly quadruples potential synapses, changes encoders and uses
non-nested graphs. Its matched discovery comparison is:

| N / k | Extension core | Original clean (%) | All additions clean (%) | All additions noisy (%) |
|---|---:|---:|---:|---:|
| 2000 / 30 | 0.001 | 89.3 | 100.0 | 56.2 |
| 4000 / 60 | 0.001 | 91.1 | 93.8 | 70.8 |
| 2000 / 30 | 0.003 | 87.5 | 100.0 | 79.2 |
| 4000 / 60 | 0.003 | 78.6 | 100.0 | 91.7 |

These are **two-network discovery means**, not the five-network confirmation
above. Enlargement improves noisy-new-word recognition at both tested rates,
but .003 loses more old words, while .001 misses both acquisition and noisy
thresholds. Neither meets the joint target. This does not establish that larger
areas never help; it shows that this proportional enlargement is not an all-round
solution on these streams. The original fixed-k State-size capacity experiment
is a separate intervention and should retain its original interpretation.

## R3.1: convergence works in a simple case; counting cycles do not

Train all 30 nonempty binary strings of lengths 1-4, supplying only a terminal
accept/reject label. The target hidden-state identities are never supplied to
State or Transition. Test all 480 strings of lengths 5-8, and 24 distinct strings
per true state at each length 12, 20 and 40. Thus terminal label sharing is a new
diagnostic task, distinct from the paper's unique word-identity outputs, while
the neural graph and teaching operations are the same.

The tasks are last-symbol-is-a (two states), parity of the number of a symbols
(two states; a toggles, b self-loops), and count-a modulo three (three states;
a advances the cycle, b self-loops). Five graph seeds are paired across original
core .003, reduced core .0001 and a literal frozen random core. All retain output
learning .4. Recognition is strict: ties count as failures. Binary balanced
accuracy gives equal weight to acceptance and rejection; reject subclasses are
weighted by their actual sample counts. A constant-class classifier therefore
scores 50%, including modulo three.

| Target task / core | Binary balanced accuracy, unseen 5-8 (%) | Binary balanced accuracy, length 40 (%) | Hidden-state decoding, unseen 5-8 (%) |
|---|---:|---:|---:|
| Last symbol / .003 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Last symbol / .0001 | 100.0 ± 0.0 | 100.0 ± 0.0 | 98.5 ± 1.0 |
| Last symbol / frozen random | 97.8 ± 1.3 | 97.1 ± 1.1 | 86.0 ± 2.6 |
| Parity / .003 | 40.0 ± 22.4 | 40.0 ± 22.4 | 50.0 ± 0.0 |
| Parity / .0001 | 49.9 ± 0.1 | 51.2 ± 4.1 | 47.6 ± 1.8 |
| Parity / frozen random | 49.5 ± 0.5 | 47.1 ± 4.1 | 45.8 ± 2.8 |
| Modulo three / .003 | 45.1 ± 11.2 | 45.4 ± 10.8 | 33.2 ± 0.1 |
| Modulo three / .0001 | 50.1 ± 1.0 | 51.2 ± 0.5 | 34.4 ± 1.8 |
| Modulo three / frozen random | 49.7 ± 1.2 | 46.9 ± 6.5 | 32.1 ± 1.6 |

The original model solves the last-symbol task perfectly on every tested length
and all five networks. Its distinct histories form State populations with
**93.1 ± 2.1%** overlap for equivalent target states, versus **15.7 ± 7.8%** for
different states, matched on history length. Frozen random populations give
2.54 ± .07% versus 1.76 ± .07%. The matching condition differs from the counting
tasks because fixing the last symbol would also fix the positive control's state.

The actual memberships give a concrete example in the declared representative
network, seed 59001: `aaa` and `baa` have exactly the same 30 State neurons.
`aa` and `aaa` also have identical caps, demonstrating an observed self-loop.
These illustrative history pairs were inspected after the run; the seed and
five-network analysis were fixed in advance. The convergence figure includes
every unseen length-5 string, rather than selected successful histories.

In parity and modulo three, equivalent-history overlap is essentially the same
as inequivalent-history overlap after matching length and final input symbol.
The original core settles into input-dominated populations: along repeated a,
it does not produce the alternating or three-phase returns of the target
machines. Reducing core plasticity preserves richer history-specific caps but
does not give reliable counting generalization. Scores below the 50% constant
benchmark should be read with the strict tie rule in mind, not as evidence of an
anti-learning law.

The offline centroid decoder is fit only on training histories and macro-averages
across true states. Its chance references are 50% and 33.3%. Training-history
scores are in-sample and can be 100% even for frozen random features; they are
not evidence of learned FSM structure. The held-out results are the relevant
probe. Output also receives Transition activity, so State decoding alone does
not establish causal necessity for terminal classification.

## Why the distinction matters

All three tasks present **identical inputs in identical training orders**, with
only terminal labels changed. Recorded State caps on shared training, unseen and
loop histories are identical across tasks for every matched seed/rate and all
three checkpoints. This is also checked directly by training matched small
networks with different terminal targets: recurrent weights remain identical,
while output weights change.

Terminal teaching therefore cannot direct recurrent learning toward a chosen
label-dependent equivalence relation in this architecture. The last-symbol
convergence is an input-driven property that happens to align with that target.
It supports a limited non-prefix example; it does not demonstrate general
functional state merging, minimal-FSM induction or a universal inability of AC
to compute finite-state functions. Other input curricula and other prescribed
AC constructions are different questions.

## Consequences for the paper

The paper becomes stronger through a clearer empirical contribution:

- R3.1 now has actual non-prefix experiments, an inspectable convergence/self-loop
  example, unseen-history tests and counting counterexamples. Keep the limited
  positive result and the scope boundary together.
- R3.3 / sustained learning: keep clean acquisition and retention, and explicitly
  report noisy performance of earlier additions. Slower learning does not count
  as improvement if new examples remain undertrained.
- R3.2 / capacity: separate fixed-k capacity from proportional N/k changes, and
  retain the exploratory status of the latter.
- R4.11 / equivalent states: explain that there is no explicit task-dependent
  state-merging operation, even though input-driven convergence can occur.

Use the established decaying-rate result for bounded clean continual acquisition,
with its noise limitation. Use the new threefold-rate comparison to show the
retention/robustness tradeoff. A compact main-text convergence figure and the
behavioral generalization figure directly answer R3.1; the full tuning screen,
centroid probe and cycle matrices can be supplementary. There is no need to
introduce an AC extension or a new architectural contribution.

### Manuscript-ready continual-learning paragraph

Across five paired network and word-order instances, reducing extension core
plasticity from .003 to .001 increased final recognition of the 28 original
words from 85.0 ± 4.7% to 95.0 ± 3.2%, while all eight additions retained 100%
clean recognition. Under 20% input-population replacement at every symbol,
recognition of the additions decreased from 80.0 ± 6.9% to 65.8 ± 2.7%.
Compensating for a smaller learning rate with additional presentations recovered
noisy-new-word performance but restored the original base-word forgetting.
These results support controlled clean continual acquisition and identify a
stability/robustness tradeoff under the tested learning rule and normalization.

### Manuscript-ready R3.1 paragraph

A terminal-supervised two-state last-symbol task produced 100% recognition on
unseen histories through length 40 across five networks. Histories sharing the
target state formed highly overlapping State populations, and exact cap reuse
and a self-loop were observed in the representative network. In contrast, parity
and modulo-three counting did not generalize reliably. Since the recurrent core
receives no output feedback, its populations are invariant to the terminal
labeling rule for an identical input curriculum. These experiments demonstrate
input-driven convergence beyond unique prefixes while leaving general
task-dependent finite-state recovery unsupported.

## Literature and reproducibility

[Weiss, Goldberg and Yahav (ICML 2018)](https://proceedings.mlr.press/v80/weiss18a.html)
use exact learning and abstraction to extract automata from recurrent networks.
Their distinction between behavior and an abstraction of internal dynamics
motivates testing terminal predictions and populations separately; their
extraction algorithm is not added here.

[Dabagia, Papadimitriou and Vempala (ALT 2024)](https://proceedings.mlr.press/v237/dabagia24a.html)
establish AC computation with sequences, including FSM learning under appropriate
presentation patterns. Our terminal-only classification diagnostic does not test
all such constructions or contradict that broader expressivity result.

`continual_finetuning_and_r31.ipynb` regenerates every table and plot from the
portable 111-configuration archive. `revision/FOLLOWUP_PROTOCOL.md` records the
prospective choices and adaptive additions. Source hashes, the execution-source
ZIP, frozen selections, actual R3.1 caps and artifact manifest make the results
inspectable. Source ZIP versions retain their execution-time module names; the
final reusable worker is `revision/joint_followup.py`.
