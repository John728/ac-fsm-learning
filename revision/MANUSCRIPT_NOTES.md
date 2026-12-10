# Notes for rewriting this paper

The later [learning-rate and size follow-up](TUNING_SYNTHESIS.md), presented in
[continual_tuning.ipynb](../continual_tuning.ipynb), establishes stronger clean
retention under reduced and decreasing core plasticity, with an explicit
retention–robustness trade-off. The results below describe the original reviewer
campaign at its declared settings.

Keep the accepted paper's four-area model and research question. Use the new
experiments to qualify its claims and answer the reviewers. The executed notebook
and measured synthesis are the numerical authorities; this document supplies
Methods text and a coverage map, not additional experimental findings.

## Methods text to adapt

Each sequence begins with empty activity in all four areas. Input symbols and
terminal labels are assigned disjoint, seeded populations of 30 neurons in their
respective 2,000-neuron areas. These encoders are predefined; intermediate State
and Transition populations are never supplied. Every potential directed synapse
is sampled independently with probability 0.2 in the core and 0.4 in the readout.
Existing weights start at one before normalization; recurrent self-synapses are
excluded. There is no intrinsic neuronal noise, refractoriness, or output feedback
in this experiment. Competition selects the 30 neurons with greatest input.

For each symbol, the clamped Input population and previous State population
activate Transition; Transition and previous State then activate State. The two
updates are sequential, with activity in the other areas retained. On a training
update, existing active-pre/active-post synapses are multiplied by 1+beta, where
beta=0.003 in the core and 0.40 on the two readout projections. Incoming weights
are then normalized across all source areas separately for each target neuron.
After the final symbol, the target Output population is forced for one readout
update. Output has no projections back into the core. Thus terminal supervision
teaches a sequence identity without specifying its intermediate trajectory.

At evaluation, both plasticity and normalization are disabled. A complete input
sequence is presented once, and its label is the predefined Output population
with greatest intersection with the resulting 30 active Output neurons. Top-1
accuracy chooses the first candidate in a tie; unique-correct accuracy treats ties
as unresolved. The whole-phoneme comparison uses expected correctness under
uniform tie breaking for both neuronal and symbolic decoders. The candidate set
grows as labels are introduced, and no task identifier is supplied to the decoder.

The capacity experiment trains terminal leaf sequences from binary prefix trees
for 25 shuffled epochs. State populations evoked after epoch 25 are matched by
maximum overlap to epoch-24 references. Q includes the empty root, which has no
active learned reference and is omitted from decoding. The same prefix histories
are used for reference and evaluation; this is a representation-readability
measurement, not a held-out sequence-generalization test. Tree instances, paths,
leaf counts, prefix visits and symbol-update counts are retained with the results.

Five independently seeded topology/network pairs are used per capacity condition;
five input-stream/network pairs are used per successive-learning condition.
The topology is paired across alphabet sizes. State-size conditions retain the
same seeds and all other hyperparameters, but their sampled neural graphs are
not nested. Increasing State size changes expected synaptic input statistics as
well as the number of available neurons. No compensating probability or
plasticity adjustment is made. These finite interventions do not establish a
universal capacity law or an optimal alphabet/state trade-off.

Network-level means and sample standard deviations summarize variability.
Perturbation trials and words are averaged within each network first. The exact
symbolic decoder and channel ceiling are deterministic on the retained lexicon;
their repeated values across neuronal seeds are not five independent symbolic
experiments. Paired differences use the same streams and initializations, with
small-sample t intervals reported descriptively. The acquisition-stopping
follow-up was motivated by the first fixed-budget stream; the remaining four
streams provide a separate confirmation subset. All declared outcomes are kept.

## Reviewer coverage and manuscript action

| Request | Evidence or text | Action in the rewrite |
|---|---|---|
| AE.1, R2.7, R3.1, R4.11: contribution and overclaims | Frozen-core comparisons; recorded pre/post populations; functional-reuse comparison | Claim directly inspectable prefix-history representations. Readability alone does not demonstrate a learning effect. Do not claim state minimization, general FSM recovery, or neural creation from a previously unlabelled heatmap row. |
| R3.2, R4.6: capacity and State size | Figure 01; exact topology and exposure records | Separate same-state stability from distinct-state separation. Explain Q=32 as a fixed intermediate test size, not an inferred optimum. |
| AE.2, R3.3, R4.7: sustained learning | Figures 02 and 07; full per-label accuracy matrices | Report original-base and pooled-old recognition, current acquisition, and preservation since introduction. Explain the changing cohort composition. Include both fixed and acquisition-based exposure protocols. |
| R4.5, R4.10: phoneme extensions | Figure 03; notebook prefix/suffix table; exact lexicon | Name all eight words; give 52/51 base and 64/63 extended state/transition counts including the root. Distinguish ordinary plasticity from oracle prefix gating. |
| R3.5, R4.9, AE.4: robustness and baselines | Figures 04 and 05; all single edits; exact ambiguity ceiling | Distinguish neuron-code corruption from whole-symbol errors. Report the edit-distance advantage. Erasure is a lower-activity diagnostic; input loss and added distractors both matter. |
| R4.7: unrelated overlap reference | Independent uniform-population null in capacity results | Expected normalized overlap of two independent uniform k-populations is k/N: 0.015 at 2,000, 0.0075 at 4,000 and 0.00375 at 8,000. Maximum-rival overlap additionally depends on the number of competitors. Agreement with the pairwise reference is not proof of independence. |
| R2.1–R2.4: representations and notation | Methods text above and population recordings | Use abstract q, neuronal S and Transition A distinctly; use O for Output. State predefined encoder construction and terminal label/tie rules once. |
| AE.3, R2.5–R2.6, R4.1, R4.3–R4.4: implementation and supervision | Protocol; simulator-equivalence and frozen-evaluation checks; notebook and raw results | Give update order, initialization, Hebbian rule and normalization explicitly. Describe terminal supervision and why it cannot clamp intermediate states. |
| AE.5, R3.4: references | literature.md | Use the closest assembly-sequence paper and focused evaluation references. Discuss the suggested block-wise training and spiking-statistics work proportionately; do not import their algorithms or imply biological validation. |
| R4.2, R4.8: presentation | Editorial revision | Define acronyms once; cite exact panels; remove repeated contribution paragraphs. |

## Narrative and figure budget

Lead with the model's inspectability and the distinction between stability,
separation, robustness and interference. The most direct evidence for a benefit
of core learning is the paired corruption study. The State-size intervention
answers the capacity question; successive acquisition answers the continual
question and exposes its limits. Phoneme results are a structured discrete-sequence
case study, not acoustic recognition.

Keep all eight generated figures in the notebook. For the main paper, prioritize
capacity, successive learning with its exposure diagnostic, and the two levels of
corruption. Keep detailed prefix-transfer curves and the single-network heatmap
as supporting evidence unless needed for a specific claim. Include the phoneme
extension table in the main text or supplement. Allocate space by removing
repeated motivation and background, not by hiding unfavorable controls.

The final claims and numerical paragraphs belong in SYNTHESIS.md. A stronger
paper is one whose stated contribution survives these controls, even when the
result requires a narrower claim.

Trajectory-overlap summaries average over sequence positions, including repeated
occurrences of shared prefixes. Capacity readability instead uses one reference
per distinct non-root abstract history. This distinction should accompany the
metric definitions. The 6-symbol stream is a shorter-history control for the
paper's 20-symbol base setting; the stored growing prefix counts specify the
actual task load rather than relying on length alone.
