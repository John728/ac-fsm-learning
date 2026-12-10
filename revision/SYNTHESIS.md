# Synthesis for the rewritten paper

The later [learning-rate and size follow-up](TUNING_SYNTHESIS.md), presented in
[continual_tuning.ipynb](../continual_tuning.ipynb), establishes stronger clean
retention under reduced and decreasing core plasticity, with an explicit
retention–robustness trade-off. The results below describe the original reviewer
campaign at its declared settings.

Completed **175 simulations**: 120 capacity runs, 30 fixed-budget successive-learning runs, 10 exposure follow-ups, 10 lexical runs and five paired transfer studies. Every main condition uses five paired graph/network instances. Reported ± values are sample SD across instances; noise draws are averaged within instance.

## What the results establish

**State separation and State stability are distinct.** At Q=64 and N_S=2000, learned State readout is 63.2 ± 16.0% and unique-correct readout is 50.2 ± 17.2%, despite same-state overlap 0.936 ± 0.017. At Q=8, State readout is 100.0 ± 0.0%. This directly answers the concern that stable populations can still collide.

**State size alone is not a demonstrated capacity remedy.** At Q=64, State areas of 2000, 4000 and 8000 neurons give unique-correct readout of 50.2 ± 17.2%, 42.9 ± 19.4% and 38.1 ± 14.3%, respectively. Transition readout at the same endpoints is 57.8 ± 6.8% and 50.8 ± 11.3%. The untrained frozen core remains a necessary comparator; readability alone is not evidence of learning a representation. At Q=32/N_S=2000, changing the alphabet from 2 to 16 changes unique-correct readout from 9.0 ± 1.4% to 82.6 ± 11.1%. The paired 8000-minus-2000 unique-correct difference is -12.1pp, with a 95% t-interval halfwidth of 15.8pp across five pairs. These are finite-size results under fixed k and probabilities, not a universal optimal trade-off. Incoming graph statistics change with area size, and total symbol exposure is not equalized across Q. Do not attribute every readability failure to an insufficient number of State neurons.

**Sustained acquisition does not guarantee sustained retention.** After ten fully plastic learning sessions, final old-sequence recognition is 36.9 ± 4.4% for base length 6 and 37.7 ± 4.2% for base length 20. New-sequence acquisition is 100.0 ± 0.0% and 100.0 ± 0.0%, respectively. Old-trajectory overlap is 0.494 ± 0.022 and 0.397 ± 0.007. Original-base recognition falls from 97.5 ± 5.6% to 2.5 ± 5.6% for length 6, and from 87.5 ± 8.8% to 0.0 ± 0.0% for length 20. The pooled old set also contains recently introduced labels; it must not substitute for base-cohort retention. The model can acquire additions while changing representations used by earlier sequences.

**Controls distinguish core interference from output recognition.** In the length 6 condition, the literal random core retains 100.0 ± 0.0% old recognition; freezing the learned core after base training retains 80.8 ± 2.7%. The latter retains only 37.5 ± 8.8% of the original base labels, despite preserving core populations exactly. It can therefore lose output recognition without changing its State populations. Retention therefore cannot be diagnosed from State overlap alone.

**Acquisition-based stopping is a bounded exposure diagnostic.** Stopping on strict acquisition changes final old recognition to 37.7 ± 10.0% (length 6) and 38.5 ± 4.7% (length 20). Original-base recognition is 85.0 ± 10.5% and 40.0 ± 10.5%, while the mean exposure used is 2.08 ± 0.08 and 3.96 ± 0.65 epochs per session. The pooled old-label scores and base-cohort scores consequently support different conclusions: original-base preservation improves markedly, but full-stream retention remains limited. In the four confirmation streams excluding the motivating seed, paired base-recognition gains are 81.2 ± 12.5pp and 37.5 ± 10.2pp. The criterion never uses old-label retention. All outcomes are retained; this is an exposure result, not a new consolidation mechanism.

**The phoneme experiment now has successive sessions.** Initial base recognition is 98.6 ± 2.0%. After eight successive fully plastic word additions, base-word retention is 86.4 ± 3.0% and old-trajectory preservation is 0.910 ± 0.015. Recognition of all eight extension words after the complete stream is 97.5 ± 5.6%. The explicitly oracle-gated control retains 96.4 ± 4.4% base recognition. These protocols must be identified separately in the text and caption.

**New terminal associations are distinct from new State membership.** Across all 40 fully plastic word additions in the five phoneme networks, all 60 measured novel-suffix positions retained identical clean State membership before/after teaching. The new terminal labels were learned over already evocable trajectories. This does not mean that weights were unchanged, or that plasticity has no robustness effect; it means this experiment does not demonstrate recruitment of previously absent suffix populations.

**Core learning contributes to population-code robustness.** At 20% random-neuron replacement, learned recognition is 91.7 ± 1.2% versus 34.3 ± 3.2% for the frozen random core. At 40% replacement, learned recognition is 78.1 ± 1.8%. This is the strongest direct control for a benefit of recurrent plasticity in this study.

**Random and competing corruption are compared with paired intended-input loss.** At 40% corruption the paired random-minus-competing recognition difference is 3.64 percentage points; the 95% t-interval halfwidth across five networks is 2.29pp. At the same removal fraction, erasure-only recognition is 89.8 ± 1.6%. Intended-input loss matters, but replacement also introduces distractor activity; the erasure result prevents attributing all degradation to removal alone. Similar random/competing recognition at modest corruption does not imply equivalence at every level or identify a unique attractor mechanism.

## Whole-phoneme errors

| Edit | Learned neuronal (%) | Edit-distance lexicon (%) | Channel ambiguity ceiling (%) |
|---|---:|---:|---:|
| Deletion | 23.2 ± 4.3 | 69.0 | 83.9 |
| Substitution | 54.2 ± 1.6 | 77.5 | 81.6 |
| Insertion | 39.4 ± 0.7 | 95.6 | 98.5 |

These are exact single-edit enumerations under a declared operation distribution, macro-averaged over words. Both decoders use expected correctness under uniform tie breaking. A symbolic advantage should be reported as such. Population-code robustness and recognition after symbol edits are different capabilities; dictionary-phoneme results do not establish acoustic speech recognition.

## Functional reuse

- Established prefix: first clean acquisition 1.6 ± 0.5 presentations; final 20%-corrupted recognition 100.0 ± 0.0%; final old recognition 60.0 ± 20.5%.
- Unfamiliar prefix: first clean acquisition 2.0 ± 0.7 presentations; final 20%-corrupted recognition 100.0 ± 0.0%; final old recognition 67.5 ± 19.0%.

The paired final noisy-recognition advantage of an established prefix is 0.00pp, with both endpoints at ceiling. The zero sample variance does not provide an informative equivalence bound. The complete acquisition curves remain visible. A ceiling at the final endpoint or a small five-pair difference is insufficient evidence for a general transfer advantage. Structural reuse and demonstrably faster learning must be stated separately.

## Recorded population example

In the seed 41100 camp-to-campus illustration, campus recognition after 20 presentations is 100.0%. Old-word recognition remains 96.4% before and 96.4% afterwards. All four prefix populations and both suffix populations have identical clean membership before/after learning. Thus, this example demonstrates a new terminal association over an already evocable trajectory; it does not demonstrate creation of previously absent suffix populations. The heatmap shows the actual nonzero pre-learning responses. Unchanged membership does not imply unchanged weights.

## Does this make the paper stronger?

The evidence is stronger because it directly tests the reviewer-requested size intervention, successive learning, multiple phoneme additions, and a meaningful symbolic baseline with matched perturbations. The model remains the same. However, stronger evidence does not mean every original interpretation survives. The manuscript should claim readable and directly measurable prefix-history representations, a measured benefit under population-code corruption, an exposure-dependent preservation result, and the observed retention/reuse limits. A frozen deterministic recurrent graph can already provide readable clean histories; the plasticity benefit is established by robustness controls rather than clean readability alone. It should not promise indefinite replay-free retention, minimal automaton recovery, newly created suffix populations merely from previously unlabelled rows, or an advantage over symbolic edit-distance recognition without supporting results.

The most defensible scientific story is the measured relationship between stability, separation, robustness and interference in an inspectable neuronal representation. A result showing deterioration after repeated additions is essential to evaluating that story, not a reason to modify AC or omit the run.

## Recommended manuscript use

- Main capacity figure: 01_capacity; directly addresses R3.2/R4.6 and separates stability from uniqueness.
- Main continual evidence: 02_successive_learning together with 07_exposure_followup. Exposure materially changes base-cohort retention, so retain both protocols in the narrative. Report base and pooled-old results separately.
- Main phoneme/reuse figure: 03_phoneme_extensions; report all eight words and exact prefix counts.
- Robustness figure: 04_population_robustness, with 05_whole_phoneme_errors as a compact additional panel or separate short figure.
- Functional-reuse figure06 is supporting evidence unless the complete paired curves justify a clear acquisition claim.
- Tighten the title/abstract around learned prefix-history representations, observable structural reuse and bounded continual acquisition. Explain that equivalent states are not explicitly merged.
- Give Input/Output population construction, label decision and ties, update order, normalization, graph generation and train/reference/evaluation separation once in Methods. Output has no feedback; terminal supervision does not specify the intermediate trajectory.
- Use one continual-learning metric reference (GEM/RWalk), the closest assembly sequence work, and narrowly relevant population-separation context. Discuss Cheng/Yang proportionately rather than adding unrelated algorithms or analyses.

## Manuscript-ready numerical results paragraphs

Across five paired graph/network instances, direct State readout at Q=64 was 63.2 ± 16.0% for a 2000-neuron State area. Consecutive-epoch same-state overlap remained 0.936 ± 0.017, demonstrating that temporal stability did not ensure distinct state identities. Increasing only the State area to 8000 neurons changed unique-correct readout from 50.2 ± 17.2% to 38.1 ± 14.3% under the tested configuration.

In a ten-session continual sequence-learning experiment without replay, the fully plastic model acquired the final additions with 100.0 ± 0.0% recognition for base length 6, while recognition of earlier sequences was 36.9 ± 4.4%. The corresponding overlap with the old-sequence trajectories at introduction was 0.494 ± 0.022. Stopping each new session on strict acquisition instead of providing 12 epochs raised final original-base recognition from 2.5 ± 5.6% to 85.0 ± 10.5%, while pooled old-label recognition remained 37.7 ± 10.0%. These results distinguish successful acquisition from behavioural and structural preservation during successive learning.

Under 20% input-neuron replacement, recognition was 91.7 ± 1.2% for the learned core and 34.3 ± 3.2% for its frozen random control. The separate whole-phoneme edit evaluation compared the same observed strings with an edit-distance lexicon decoder, distinguishing resilience of a distributed symbol code from tolerance of sequence-level symbol errors.

All numeric prose is generated from revision/results. Interpret the tables jointly; no accuracy guarantee, statistical independence of words/noise trials, biological validation or novel AC mechanism is asserted.
