# Final reviewer audit: what became clearer

12 December 2026. Completed **60 new conditions**: 20 lexical controls, five
capacity-rate checks, 15 initial two-symbol automaton conditions, 15 nested-chain
conditions and five explicitly adaptive readout-rate checks. These are 35 saved
jobs because each matched lexical/chain job restores one base checkpoint across
its conditions. Earlier studies and their frozen selections are unchanged.

The audit checked the original review document and submitted paper, not just the
consolidated notes. Every numbered request has an evidence/action entry in
`REVIEWER_RESPONSE_MAP.md`. The model is unchanged. No outcome-dependent further
parameter search was made after the single declared adaptive readout check.

## 1. A simple rate change substantially improves capacity readability

At Q=64, alphabet=8, State N=2000 and k=30, on the same five topology/network pairs:

| Core rate | Unique-correct State readout (%) | Same-state overlap (%) | Nearest-rival overlap (%) |
|---|---:|---:|---:|
| Frozen random | 100.0 ± 0.0 | 100.0 ± 0.0 | 17.6 ± 1.2 |
| .0001 | **94.3 ± 6.3** | 90.9 ± 6.9 | **16.4 ± 1.2** |
| Original .003 | 50.2 ± 17.2 | 93.6 ± 1.7 | 85.7 ± 5.6 |

The gentle rate produces much less overlap with the most similar rival while
remaining somewhat less stable between epochs. This separates two different
failure modes: collisions between histories and movement of a history's cap.
It is a useful simple intervention, with no extra neurons or new learning rule.

**R3.2/R4.6:** the original bad readout is not adequately explained by too few
available neurons. At this load it is strongly dependent on the learning setting.
The earlier fixed-k State-size sweep remains a valid negative size intervention,
but its interpretation must now include the rate dependence. High frozen-core
readability also remains essential: matching a deterministic representation to
itself is easy and does not establish an advantage of recurrent learning.
These measurements match epoch-25 trained prefixes to epoch-24 references, not
held-out histories. No optimal rate or universal capacity law is established.

## 2. A stronger positive answer to R3.1: actual four-state suffix structure

The last-symbol example already demonstrated convergence and a self-loop. The
new ends-in-ab task requires information about **two** symbols. Its target
acceptance DFA has three minimal states; terminal yes/no labels are the only
teaching signal, and the recurrent circuit receives no label feedback.

At the original core rate, all five networks produced **exactly four distinct
State caps across all 696 recorded held-out histories** (all 480 length-5–8
strings plus 216 longer samples). Each cap corresponds exactly to one final pair:
aa, ab, ba or bb. Within each network, histories with the same final pair have
identical membership, across the tested lengths through 40. For every one-symbol
continuation from exhaustive lengths 5–7, the observed next cap matches the suffix
shift: **448/448 checks per network, 2,240/2,240 in total**. These transition checks
are deterministic observations, not 2,240 independent statistical replicates.

The reduced and frozen-random cores each retain 696 distinct caps in this same
set. Their observed history-specific features have not converged to the four
suffix populations. An offline centroid probe, fit on training histories only,
decodes the three target states from the original-rate State populations with
**100% held-out accuracy in all five networks**, including sampled length 40.
The frozen-random control gives 56.6 ± 4.1% on lengths 5–8; three-state chance is
33.3%. Thus, this new test supplies a learning-related representational benefit
beyond clean prefix readability.

The four-suffix interpretation was found **after** examining the run results;
its structural analysis uses every saved held-out history and all five seeds,
with no additional network training. It is not a prospective success criterion
or a state identity supplied to the circuit. Figure 5 displays actual neuron IDs
from the lowest planned seed, 61001, as an illustration of the all-network result.

There are two important limits:

- It is a **nonminimal, input-driven** representation. aa and ba remain different
  caps even though they belong to the same state of the three-state target DFA.
  Terminal targets cannot choose the recurrent equivalence relation.
- The model's own terminal classifier is imperfect. Original-rate binary balanced
  accuracy is 80.0 ± 18.3% on unseen lengths 5–8 and 75.0 ± 17.7% at length 40.
  The last-symbol-only rule already scores 83.3% and 75% on those respective test
  distributions. A useful State representation is not identical to successfully
  learning the requested output rule.

The single adaptive Output-rate reduction (.4→.1), with recurrent input training
and all actual State/Transition caps verified identical, lowers these output
scores to 70.0 ± 18.3% and 65.0 ± 13.7%. It does not fix the readout. No further
rates were selected using these outcomes. The earlier parity/modulo-three
failures are not overturned.

**R3.1/R4.11:** the paper can now demonstrate observed non-prefix finite-context
state convergence and consistent transitions in the submitted architecture.
It should not claim reliable arbitrary-FSM classification, label-dependent state
merging, minimal automaton induction or arbitrary-length recovery. The internal
four-state result is stronger evidence than the simple last-symbol example;
keep its native-output limitation beside it.

The old last-symbol archive was additionally checked: all 25,088 observed
one-symbol continuations from distinct equal-length histories with identical
caps agree (five original-rate networks). Reduced/frozen controls have no such
exact-equal history pairs; zero checks in those controls is not positive evidence.

## 3. Literal nested word extensions work, with the same robustness limit

The original eight additions are extensions of base words, but not a three-word
chain. In particular learner and learning are siblings of learn. To answer the
reviewer's nested-suffix example directly, the new diagnostic uses
**camp → campus → campuses**, without replay, on five fresh networks. Campus and
campuses receive twenty presentations each after the normal 28-word base.

All three settings (.003, .001 and freezing the trained core) retain **100% clean
recognition of all three chain words after both additions**. Original-rate final
recognition of the complete base is 97.9 ± 2.0%.

| Extension core setting | camp noisy (%) | campus noisy (%) | campuses noisy (%) |
|---|---:|---:|---:|
| Original .003 | 100.0 ± 0.0 | **100.0 ± 0.0** | 62.0 ± 20.5 |
| Reduced .001 | 100.0 ± 0.0 | 54.0 ± 8.9 | 38.0 ± 21.7 |
| Frozen trained core | 100.0 ± 0.0 | 22.0 ± 16.4 | 24.0 ± 5.5 |

Noise replaces 20% of the active Input neurons per phoneme; ten trials per word
are averaged within each network. This is not whole-phoneme error or audio.
The chosen campuses pronunciation is the CMU dictionary's second variant,
K AE1 M P AH0 S IH0 Z, with stress removed as in the original experiment.

Prefix membership, parent preservation and novel-suffix pre/post membership
are all unchanged in State **and** Transition for both additions in every tested
setting. Clean membership can remain exactly the same while noise tolerance
changes substantially. The additions learn new terminal associations and modify
weights over already evocable clean trajectories; they do not demonstrate
recruitment of previously absent suffix caps.

**R4.10:** there is now a literal nested-chain result, not just a suggestion that
one should work. Its scope is deliberately small; do not present two additions
as long-term retention or general morphological productivity. The separate
successive-learning studies supply the longer-stream evidence. The original
per-word archive confirms prefix reuse for all eight additions, whose new
suffixes span only 1–2 phonemes; this is too narrow to infer a suffix-length law.

## 4. Simpler retention controls do not remove the tradeoff

Five fresh paired lexical networks share identical base weights across the four
conditions. Initial base recognition is 95.7 ± 3.0%, making the initial quality
visible rather than silently comparing different starts.

| Extension core / Output | Final base clean (%) | All eight additions clean (%) | All additions noisy (%) |
|---|---:|---:|---:|
| .003 / .4 | 87.9 ± 3.2 | 100.0 ± 0.0 | 80.5 ± 4.7 |
| .001 / .4 | 91.4 ± 2.0 | 100.0 ± 0.0 | 61.0 ± 3.9 |
| Freeze trained core / .4 | **95.7 ± 3.0** | 100.0 ± 0.0 | 59.0 ± 6.7 |
| .003 / .1 | 87.9 ± 3.2 | 27.5 ± 18.5 | 3.2 ± 3.3 |

Freezing the trained core preserves its initial base recognition and still learns
all eight clean new labels, but newly learned noise robustness is weaker. Simply
lowering the Output rate with the same twenty presentations undertrains new
associations and does not improve old clean recognition. This budget-limited
failure is not a universal impossibility result for readout tuning.

**AE.2/R3.3:** there is no newly demonstrated setting that combines strong old
clean retention and strong new noisy recognition on the eight-addition stream.
The earlier decreasing-rate clean-retention and twenty-session results remain
valid. Keep their noise limitation visible and avoid combining clean results
from one regime with robustness from another. Freezing is a diagnostic or an
operating restriction, not evidence for ongoing recurrent representation learning.

## 5. What to put in the rewrite

A compact evidence package now addresses the main experimental requests:

1. Original capacity/size/frozen comparison, with the new gentle-rate condition.
2. Successive synthetic learning and the previously confirmed decreasing-rate
   regime, reporting original-base, all-earlier and newly introduced labels.
3. Eight lexical additions plus a small nested-chain panel/table.
4. Paired population corruption, erasure and whole-symbol edits against the
   symbolic decoder, retaining the symbolic advantage.
5. Four observed suffix populations and transitions, beside held-out behavior
   and the counting counterexamples. The full centroid and tuning tables belong
   in the supplement/notebooks.

All numbered comments are mapped, including editorial requests that experiments
cannot complete. In particular the paper still needs clearer q/S/A/O notation,
encoder/readout/update details, an explicit distinction between reference
readability and held-out testing, a concise related-work section, exact subfigure
references, and removal of repeated/unsupported claims. The audit also found the
submitted closest-prior-work entry has its first two authors reversed; correct it
to Dabagia, Papadimitriou and Vempala using the journal record.

Cheng's local supervised block objectives and Yang's multifractal spiking
analysis can be discussed accurately and briefly; neither calls for extending
AC or adding an unmatched benchmark. Primary sources were checked during this
audit and are linked in the response map.

**The paper is stronger:** a simple capacity adjustment works; a clearer actual
non-prefix internal representation is demonstrated; and the nested extension
request has a direct positive answer. Its remaining limits are output-rule
learning, long-term retention/robustness together, and absence of task-dependent
minimization. Those limits should be stated explicitly rather than described as
reviewer concerns that have been experimentally eliminated.
