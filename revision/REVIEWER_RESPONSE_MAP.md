# Reviewer-by-reviewer response map for the rewrite

Audited against the original **Reviewer Comments and Responses.pdf** and submitted
paper on 12 December 2026. This is a concrete revision package, not a statement
that the manuscript or response letter has already been edited. Numerical
answers come from the executed notebooks and their retained raw measurements.
The additional audit is specified in `AUDIT_PROTOCOL.md`; results are in
`AUDIT_SYNTHESIS.md` and `reviewer_audit.ipynb`.

## Associate editor

| ID | What must be answered | Evidence and exact manuscript action |
|---|---|---|
| AE.1 | Support claims or narrow them. | Use measured state readability, bounded continual retention and population-code robustness. Explain that terminal associations can be acquired over already evocable trajectories. Keep the non-prefix positive example alongside counting failures. Remove claims of arbitrary/minimal FSM recovery, newly created suffix populations without a pre-training comparison, and general transfer advantage. |
| AE.2 | Strengthen continual validation. | Ten- and twenty-session synthetic streams include continuing new root branches; eight successive lexical additions and the literal nested chain are separate tests. Report new acquisition, original-base retention, retention of all earlier additions, noisy cohorts and trajectory preservation. Give the rate schedule, exposure and stopping rule for each result. |
| AE.3 | Technical clarity and reproducibility. | Four executed study notebooks, portable raw results, source hashes and code checks are available. Adapt the Methods specification below; give the public code URL and a pinned commit in the final paper. Do not call training-history readability a held-out test. |
| AE.4 | Additional baselines. | Include literal frozen-random core, trained-then-frozen core, edit-distance lexicon decoder and exact symbolic/reference rules for automata. These address specific questions. The suggested image classifier is discussed, not presented as a matched sequence baseline. |
| AE.5 | Relevant references only. | Use the reference-by-reference decisions below. Do not inflate Related Work with algorithms not compared or with biological validation not performed. |

## Reviewer 1

Updated on 20 December after receipt of the detailed comments.
See [the five-figure notebook](../manuscript_figures.ipynb) and [figure notes](../FIGURES.md).

- Separate shared-prefix and post-branch overlap in Fig. 3(b). Show old paths before and after training as a third measurement. Replace the gated aggregate in the text and define the two segment denominators.
- Track successive additions in Fig. 3(c). Report all-seen strict accuracy and separate old-label recognition, original-eight retention and trajectory preservation in the response. See the [matched schedule confirmation](TUNING_SYNTHESIS.md).
- Compare frozen random cores with trained readouts on both tasks. The notebook reports the size sweep and both single-addition conditions. Fig. 3(c) includes the frozen stream.
- For convergence and loops, use the [suffix audit](AUDIT_SYNTHESIS.md) alongside R3.1. Histories ending in aa or baa share the aa population, and appending a preserves it within tested lengths. The observed four suffix populations refine the three-state solution. Native classification remains imperfect.

## Reviewer 2

| ID | What must be answered | Evidence and exact manuscript action |
|---|---|---|
| R2.1 | Abstract state versus neuronal population; Transition interpretation. | Define abstract history/state q separately from active State cap S and Transition cap A. For prefix data q indexes an input history; for the diagnostic automata q is an external ground-truth state used only in analysis. A is an emergent response to previous S and current input, not a supplied transition identity. A task-equivalence map into S is not assumed to exist. |
| R2.2 | Which codes are predefined, their size and overlap. | Give seeded disjoint k=30 Input and Output codes in their respective N=2000 areas; reserve codes for the vocabulary but restrict candidates to labels seen so far. State/Transition memberships emerge. No encoder is learned from raw speech. State N varies only where explicitly indicated. |
| R2.3 | Prediction rule, terminal label, ties. | For word tasks the label is word identity; automata use terminal acceptance. Decode by overlap with predefined Output codes. Main strict recognition rejects tied maxima, including zero-overlap ties. Identify legacy top-1 metrics separately; the symbol-edit baseline uses uniform-tie expected correctness for both decoders. State the candidate set and chance reference per experiment. |
| R2.4 | W ambiguity. | Rename the Output area O, retaining indexed W matrices for weights, in all equations, figures and captions. This remains a manuscript-wide editorial task. |
| R2.5 | Initialization/update/data/reference/test details. | Explicitly give six directed projections, p, weights, normalization, sequential updates, reset and freezing. Capacity: terminal leaves trained 25 epochs, epoch-24 prefix references matched against epoch-25 same-prefix observations; no separate history test. R3.1: lengths 1–4 train, lengths 5–8 exhaustive held-out and sampled longer histories. Save seeds, label orders and training budgets. |
| R2.6 | Partial supervision and its effect. | Use “without intermediate-state supervision.” Input codes are supplied and terminal targets train only readout projections. Absence of Output feedback, rather than delayed target presentation alone, isolates recurrent learning from label identities. Matched different-label controls demonstrate this. |
| R2.7 | Reduce repetition; sharpen contribution. | One contribution statement in Introduction; one focused prior-work comparison; Methods defines operations; Results gives evidence; Discussion interprets scope/limits. Remove repeated claims of new-state recruitment and general FSM induction. The experiments cannot substitute for this editorial restructuring. |

## Reviewer 3

| ID | What must be answered | Evidence and exact manuscript action |
|---|---|---|
| R3.1 | Non-prefix convergence or loop, otherwise narrow claims. | Last-symbol task has held-out success, exact State-cap convergence and an observed self-loop; continuation consistency is audited. Parity/modulo-three failures remain visible. The additional ends-in-ab task requires more than the final symbol and includes an appropriate last-symbol baseline. Its original-rate core forms four exact two-symbol suffix caps across all retained held-out histories in all five networks, with correct observed suffix transitions. Its own terminal classifier remains imperfect; lowering Output rate does not fix it. This is post-run evidence of a nonminimal, input-driven suffix representation. Separate output behavior from State recovery because Output also receives Transition activity. Do not infer general FSM induction from a local task. |
| R3.2 | Larger State at fixed k; frozen-core readability; Cheng comparison. | Existing five-pair State-size sweep holds k=30; frozen-core readability is included. Additional matched .0001-rate Q=64 experiment tests learning-induced collisions. Increasing N also changes graph statistics; no universal capacity law follows. Discuss Cheng's supervised local-block objectives and image tasks as related work, not an unmatched accuracy comparison. |
| R3.3 | Successive additions and separate structural measures. | Ten/twenty synthetic sessions and eight lexical sessions replace single-checkpoint reasoning. Report original-base and all-earlier-label cohorts separately. Show old-trajectory preservation, shared-prefix reuse and novel-suffix pre/post membership, using explicit reference times. Old-state overlap alone does not prove behavioral retention. |
| R3.4 | Alternative population models and stronger related work. | Briefly discuss Yang's multifractal analysis of interspike intervals as a complementary measurement of spiking networks, not a required AC modification or an empirical comparator. Explain why the current fixed-k population model does not provide those interspike-time observations. Include the closest assembly-sequence work and focused automaton-extraction context. |
| R3.5 | Whole-symbol edits and prefix-tree decoder. | Exact single insertions/deletions/substitutions use the same finite pronunciation lexicon and corrupted strings for both decoders. The edit-distance lexicon decoder implements approximate prefix-trie lookup; report operation distribution, uniform-tie policy and ambiguity ceiling. Symbolic performance is better. Population-code corruption is a separate experiment; no acoustic recognition claim. |

## Reviewer 4

| ID | What must be answered | Evidence and exact manuscript action |
|---|---|---|
| R4.1 | Define Hebbian/recurrent/competitive terms. | Hebbian: existing coactive pre/post weights multiplied by 1+beta. Recurrent: past State activity influences subsequent Transition/State updates. Competitive: choose the k greatest-drive neurons. Include incoming normalization separately; no new biological mechanism is established. |
| R4.2 | Duplicate acronyms. | Define AC, FSM and continual learning once; audit captions/equations for repeated definitions. Editorial work remains. |
| R4.3 | Why terminal supervision timing matters without output recurrence. | Clarify the distinction between recurrence inside State/Transition and feedback from Output, which is absent. Terminal timing selects the completed sequence for an output association; it does not enforce autonomous recurrent learning by itself. |
| R4.4 | Purpose/effect of connectivity sampling. | Bernoulli sampling gives sparse fixed graphs, with core p=.2 and readout p=.4; all existing weights start at one before incoming normalization. Exclude self-synapses. Report that changing N at fixed p changes expected degree, and that p values are experimental choices, not optimized or biologically fitted constants. |
| R4.5 | Exact phoneme prefix/transition count. | Original 28-word trie: 52 states including empty root, 51 edges; complete 36-word trie: 64 states, 63 edges. Exactly 12 extra states/edges. These are abstract trie counts, not a count of distinct learned caps. Give the eight additions explicitly. |
| R4.6 | Separation, Q=32 choice, optimal Q/alphabet tradeoff. | Show stability versus maximum-rival overlap and unique-correct readout. Explain Q=32 as a fixed intermediate stress condition, not best observed accuracy or an optimum. The sweep supplies finite operating points, not a universal optimal ratio. The gentle-rate control helps distinguish collision from lack of available neurons. |
| R4.7 | Complexity, new roots, nonzero unrelated overlap. | Give eight base labels, two additions/session, up to 48 labels after twenty sessions; show actual sequence lengths, growing prefix counts and root-branch schedule. Added root symbols use reserved predefined Input codes, not newly learned sensory codes. No claim of Split-CIFAR/TinyImageNet-scale validation. Independent uniform caps have expected normalized overlap k/N=.015 at N=2000; shared dynamics/top-k and selection of nearest rivals need not follow this null. |
| R4.8 | Specific subfigures. | Cite each exact panel where its conclusion is discussed, and make captions define conditions, reference times, n, SD and noise unit. This is an editorial task after selecting final manuscript figures. |
| R4.9 | Why random/competing corruption look similar. | Match removed intended neurons and compare added random versus competing neurons, with erasure-only diagnostic. At 40% the two replacement types differ and erasure is better. Intended-signal loss matters, but distractors also matter; modest similarity does not establish equivalent mechanisms. |
| R4.10 | Name additions, reuse/suffix length, repeated suffix chains. | Use [the paired Figure 5 audit](CAMPUS_AUDIT.md) for the eight-word batch and explicitly describe prefix gating. Keep the successive acquisition data separate. List cats, candy, campus, dollar, learner, learning, news, phoneme; give per-word prefix and suffix lengths and measured overlaps. All suffixes are only 1–2 phonemes; do not infer a suffix-length law. Eight additions are not a literal nested chain. Add camp→campus→campuses, retaining parent recognition and both State/Transition comparisons, as a separate small direct check. |
| R4.11 | What “not minimised” means. | No procedure explicitly tests future behavioral equivalence and merges states. Input-driven neuronal convergence is possible, but does not establish a learned minimal DFA; terminal targets cannot directly shape recurrent equivalence classes. |

## Methods and result-writing safeguards

- State the original model once. Core: Input→Transition, State→Transition,
  Transition→State and State→State. Readout: State→Output and Transition→Output.
- For each symbol, update Transition from clamped Input and previous State;
  clear Input activity, then update State from Transition and previous State.
  Existing coactive synapses are strengthened and incoming weights normalized on
  training updates. Reset all activity before each independent sequence.
- Do not use hidden ground-truth states to train the neuronal network. Centroid
  probes use true states offline, fit training histories only; held-out decoding
  is a diagnostic, not an extra supervision mechanism in AC.
- Different protocols have different base/extension rates, budgets and outcomes.
  Never combine a tuned clean-retention score with robustness from another regime
  to imply one setting achieved both. Base clean performance must be reported.
- Five network/stream pairs are the replicate unit. Average words, perturbations,
  and the two nested-chain sessions within network before reporting SD. Do not
  treat 480 test strings or thousands of history pairs as independent networks.
- Small paired t intervals are descriptive; discovery, fresh follow-up and locked
  confirmation are distinct. No significance fishing or declaration of universal
  optimal settings.
- Readability from repeated trained prefixes, clean recognition of a new output
  association, recruitment of new caps and unseen-history generalization are
  four different claims. Show the appropriate measurement for each.

## Reference audit of the 22 submitted entries

These are editorial recommendations based on each citation's role in the
submitted paper; no reference is removed from a manuscript in this audit.

| Submitted number | Recommendation for the rewrite |
|---|---|
| 1 Graves, sequence transduction | Remove unless a specific sequence-transduction contrast remains; broad RNN motivation needs little space. |
| 2 Giles et al., automata extraction | Retain if discussing learned dynamics versus extracting symbolic automata; one historical sentence. |
| 3 Wang et al., state-regularized RNNs | Retain for the concrete contrast with explicitly regularized/optimized state representations. |
| 4 Jacobsson, extraction review | Optional; omit if Giles and Weiss already support the short extraction paragraph. |
| 5 Parisi et al., continual-learning review | Retain one broad continual-learning framing reference. |
| 6 Kirkpatrick et al., EWC | Keep only for an explicit contrast with parameter-consolidation methods; no claim of comparison. |
| 7 Lopez-Paz/Ranzato, GEM | Retain for acquisition/retention evaluation and replay contrast. |
| 8 Rebuffi et al., iCaRL | Remove unless the final text makes a specific incremental-classification comparison; no image benchmark is run. |
| 9 Buzsaki, Neural Syntax | Optional single assembly-background reference; avoid broad biological claims. |
| 10 Papadimitriou et al., AC | Retain: model foundation. |
| 11 Assembly sequences, journal version | Retain: closest prior work. Correct author order to Max Dabagia, Christos H. Papadimitriou, Santosh S. Vempala; DOI 10.1162/neco_a_01720. Verify journal metadata in the final bibliography; do not duplicate proceedings and journal entries without reason. |
| 12 Hebb | Optional historical attribution if the rule is explicitly defined; avoid redundant background. |
| 13 Harris et al., hippocampal assemblies | Optional if supporting a precise assembly observation; otherwise remove. |
| 14 Papadimitriou/Friederici, assemblies/cognition | Remove unless the narrowed discussion needs its specific conceptual link. |
| 15 Language organ | Remove unless directly comparing its supplied representations/training protocol. |
| 16 Assembly statistical learning | Remove unless discussing a specific overlapping mechanism; it does not validate these sequence claims. |
| 17 Gold | Remove unless formal identification-in-the-limit guarantees are explicitly discussed; none are established here. |
| 18 Angluin | Retain only alongside a precise active-automata-learning distinction; otherwise Weiss is sufficient. |
| 19 de la Higuera | Optional definition/reference for grammatical inference; not needed for broad name-checking. |
| 20 Weiss et al. | Retain for the distinction between behavioral generalization and abstraction/extraction of recurrent states. |
| 21 Merrill | Optional if a precise expressivity claim remains; do not substitute theory for this model's evidence. |
| 22 Murveit et al., acoustic recognition | Remove from a discrete dictionary-phoneme case study unless supporting a specific historical comparison. |

Add the reviewer-suggested Cheng and Yang papers in a short, accurate paragraph.
Cheng uses supervised cross-entropy objectives at separate blocks, whereas the
present recurrent core has no label-dependent local objective. Yang analyses
multifractal interspike intervals in spiking networks; our population-membership
analysis addresses a different level of description. Neither requires importing
a new model into this revision.

Verified primary sources:
- https://arxiv.org/html/2312.13311v1
- https://www.nature.com/articles/s41467-025-62202-1
- https://proceedings.mlr.press/v237/dabagia24a.html
- https://pubmed.ncbi.nlm.nih.gov/39383019/

## What remains before a complete reviewer response can be claimed

The experimental evidence and limits are ready once the audit notebook is
executed and verified. The actual manuscript still needs a coordinated rewrite,
updated figures/equations/citations, numerical consistency check and a final
response letter with manuscript page/line locations. Do not label these editorial
requests “completed” merely because this map contains proposed wording.
