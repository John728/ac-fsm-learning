# Scope of the manuscript revision

Retain this paper's Assembly Calculus model. The revision addresses the reviewers
through stronger measurements, matched controls and clearer claims. It does not
add AC mechanisms, general automaton-learning tasks or an acoustic pipeline.

The research is implemented in **reviewer_studies.ipynb**. Its protocol is
`revision/PROTOCOL.md`; the measured conclusions are in `revision/SYNTHESIS.md`.
`revision/MANUSCRIPT_NOTES.md` supplies Methods text and the reviewer coverage map.

## Experimental evidence

- State/readability sweeps, the requested State-size intervention, and matched
  frozen random cores; stability, separation and terminal recognition measured
  independently.
- Ten successive no-replay learning sessions, including shared histories and new
  root branches; full per-label accuracy matrices and trajectory preservation.
- A separately declared acquisition-based exposure diagnostic. Original-base
  retention and pooled retention remain distinct metrics.
- Eight successive phoneme-word extensions, with ordinary plasticity, oracle
  prefix gating and matched-exposure batch controls.
- Paired neuron-code perturbations, including removal-only activity, and every
  possible single phoneme edit against edit-distance lexicon decoding.
- A paired prefix-transfer check and an actual, unmasked population recording
  separating new terminal associations from pre-existing suffix responses.

## Rewrite priorities

1. Lead with observable neuronal history representations and the measured
   relationship among separation, stability, robustness and interference.
2. Report the frozen-core and symbolic controls, including unfavorable outcomes.
   Clean readability alone does not establish a learning advantage.
3. State the limits of sustained retention, and show how the training exposure
   protocol changes original-base preservation without solving full-stream
   retention. Keep exploratory and confirmation instances identifiable.
4. Use Output O; define q, S and A separately. Specify encoders, initialization,
   update order, competition, Hebbian updates, normalization, terminal teaching,
   candidate sets and ties. State the reference/evaluation split honestly.
5. Replace neural-creation interpretations unsupported by measured pre-learning
   responses. Distinguish structural reuse from demonstrated transfer benefits.
6. Focus Related Work on the nearest assembly-sequence constructions and relevant
   evaluation principles. Assess reviewer-suggested papers proportionately.
7. Remove repeated motivation, duplicate acronym definitions and vague figure
   citations; spend that space on the controls and bounded conclusions.

Keep all detailed figures and raw measurements with the notebook. Select the
main-paper panels according to the claims retained, with the remaining evidence
available as supporting material. No additional model-development programme is
required to complete this paper.
