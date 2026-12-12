# Final reviewer audit: targeted checks

Declared 12 December 2026, before the following new measurements. This is a
follow-up to the completed studies, not independent confirmation of a newly
selected optimum. Keep the original four-area graph, encoders, update order,
Hebbian rule and normalization. No replay, state supervision or new AC mechanism.
Earlier campaigns and their locked selections are unchanged.

1. **Retention versus noise:** five fresh paired network/order instances
   60001–60005 / 70001–70005; original 28+8 vocabulary, base .003/.4 for 25 epochs.
   Restore the exact same trained base for four extension settings: core/output
   .003/.4, .001/.4, 0/.4 (freeze the learned core, not a random core), and .003/.1.
   Each addition receives 20 presentations; ten 20%-neuron-replacement trials per
   word at the end. All additions are measured, not just the latest. Report all
   four conditions without reselection. A freezing benefit is a control/operating
   restriction, not evidence for continual recurrent representation learning.
2. **Capacity at gentler plasticity:** repeat the existing Q=64, alphabet=8,
   State N=2000, k=30 capacity condition at beta=.0001, with the original five
   topology/network pairs. Compare to archived original .003 and frozen controls.
   Same 25 epochs, topology, reference/evaluation procedure. No held-out-history
   generalization claim from readability. This isolates rate, not a capacity law.
3. **Beyond a last-symbol positive control:** learn a three-state DFA accepting
   strings ending in `ab`, with terminal yes/no labels only. Five fresh paired
   networks 61001–61005, core .003/.0001/0, Output .4. Same exhaustive training
   strings lengths 1–4 and 50 shuffled epochs as the earlier R3.1 diagnostic.
   Record epochs 0, 10, 50, all unseen lengths 5–8, and 24 distinct samples per
   true state at each length 12/20/40. Report binary balanced strict accuracy,
   train-only centroid State decoding, matched-length/final-symbol overlaps and
   actual State/Transition caps. A last-symbol-only baseline must be reported:
   this imbalanced task permits better than 50% balanced accuracy from the last
   symbol. Chance decoding is 1/3. No outcome-dependent additional tuning.

Reanalyse existing archives for R3.1 convergence consistency and word-by-word
prefix/suffix reuse, including the actual nested word-extension chains. Audit
all numbered comments against the original review PDF and submitted manuscript;
separate experimental answers, claim restrictions and unfinished editorial work.
Save raw results and reproducible figures in a separate audit bundle/notebook.

## Additional coverage gap identified before chain measurements

The original eight additions are siblings/extensions of base words, not a true
three-word chain: `learner` and `learning` both extend `learn`. The synthetic warm
stream also reuses an initial prefix rather than always the entire preceding
sequence. Directly address R4.10 with `camp → campus → campuses`, using the CMU
pronunciation `K AE1 M P AH0 S IH0 Z` (stress removed as in the existing lexicon).
Run five fresh pairs 62001–62005, base 28 words trained .003/.4 for 25 epochs;
then campus and campuses in that order, 20 presentations each, no replay.
Compare original .003, reduced .001 and frozen learned core, all with Output .4.
Report clean/noisy cohorts, recognition of the parent after the child is added,
and prefix/suffix pre/post State and Transition membership. This is a small
nested-chain diagnostic, separate from the eight-addition stream, not a claim
of long-term phonological productivity. Encoders reserve the existing 36 labels
plus campuses; candidate labels grow from 28 to 30. All 15 outcomes are kept.
Source: https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict

## Adaptive readout check, declared before its measurements

The first four completed original-rate ends-in-ab networks give 100% held-out
State decoding, while three classify only by the final symbol. This motivates
one specific readout intervention, not a broad search: repeat the five original
61001–61005 network/order pairs at core .003 and **Output .1**, with the same
initial graph/encoders, 50 epochs and every input presentation unchanged. The
recurrent populations must match the .4 Output condition exactly; only terminal
association updates differ. Keep all five outcomes and do not select another
rate based on these results. This paired adaptive diagnostic is not independent
confirmation of an optimum; it tests whether gentler readout alone is useful.

## Post-run structural analysis (no additional model training)

After examining the ends-in-ab results, all five original-rate networks show
one stable cap per final two-symbol suffix on the retained held-out histories.
Audit this pattern across every saved unseen/long history and both one-symbol
continuations from exhaustive length-5–7 histories. Report all three core
conditions. The four-suffix interpretation is a post-run analysis, not a target
state identity supplied during training or a predeclared success criterion.
Use the lowest seed (61001) for a population illustration; the five-network
count and transition checks carry the quantitative conclusion. Do not equate
four observed suffix states with the minimal three-state acceptance DFA.
