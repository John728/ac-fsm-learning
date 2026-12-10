# Paper revision plan

Working plan, 10 December 2026. The consolidated feedback gives a deadline of
1 January 2027; co-authors should confirm the submission date and experimental
scope. This plan does not authorize a public release or claim new results.

Sources: the first-submission manuscript, Reviewer Comments and Responses.pdf,
and Consolidated Reviewer Feedback.md supplied in the Notes paper directory.
Their SHA-256 fingerprints are recorded in artifacts/provenance.json.

## 1. Establish an auditable baseline first

The simulator is committed separately in pyac (`2ac1e3b`). `paper.ipynb` now
redraws the submitted figures from retained summaries and provides an explicitly
reconstructed implementation. The original ignored experiment sources/caches
were not recovered. A complete raw-run reproduction remains unverified.

Resolve these before adding reviewer experiments:

- **Figure 3:** the manuscript describes unfrozen extension, but its reported
  numbers match the prefix-gated notes. The separately saved unfrozen results
  differ. Run both protocols with identical new initial networks and datasets;
  save gates, checkpoints and per-seed results. Correct the protocol and replace
  the figure/text together if necessary. Never relabel a gated result unfrozen.
- **Figures 4/phonemes:** explain or replace the 95.0% versus 99.3% clean-accuracy
  discrepancy using a single frozen evaluation path. Explicitly record candidate
  sets, tie counts, trial counts, ordering, normalization and corruption draws.
- **Figure 5:** measure raw pre-extension responses against post-extension suffix
  reference populations. Separate "newly assigned word/readout" from "newly
  created State population". Zeroed/unassigned plot rows cannot establish neural
  absence. Report all three: prefix preservation, suffix pre/post membership,
  and new terminal-label learning.
- Freeze a new baseline only after full configurations, seed lists, graph and
  corpus instances, library/source hashes and per-run metrics are saved. Keep
  published summaries immutable. State clearly which revision results are new.

Acceptance: fresh full runs execute from a clean checkout; the notebook renders
every claimed result from those saved raw measurements; all discrepancies with
the first submission are either resolved or explicitly reported. A smoke run
is a functional check, not this acceptance criterion.

## 2. Priority experiments

### A. State capacity with matched frozen cores

Addresses R3.2, R4.6, AE.1 and AE.4.

- Retain the original Q sweep (8,16,32,48,64; alphabet 8) and alphabet sweep
  (2,4,8,16; Q=32) as the reference protocol.
- Vary **State-area size only**, proposed N_S = 2000,4000,8000, at fixed k=30.
  Hold Input, Transition and Output sizes and all other parameters fixed. This
  requires extending the current shared-size constructor. Distinguish this from
  scaling all areas; add the latter only if the State-only intervention fails
  and budget permits.
- Use five matched tree topologies and three network initializations. Save the
  actual graph once per topology, relabel it consistently for alphabet sweeps,
  and use identical sampled weights for learned/frozen members of each pair.
  Do not call independently sampled networks matched.
- Frozen control: beta_core=0 with the same trained readout protocol and
  normalization schedule; verify core weights are unchanged.
- Record epoch-24 references and epoch-25 queries. Report own overlap, nearest
  rival, margin, distinct-pattern fraction, state accuracy, terminal accuracy,
  tie counts and strict accuracy excluding ties. Exclude the empty root and
  state the denominator Q−1. Separate variability between topologies from that
  between initializations rather than treating all runs as independent graphs.
- Report whether larger State areas help, fail to help, or shift failure to
  Transition. Do not infer a universal optimal Q/alphabet trade-off from a small
  grid. Explain Q=32 as an intermediate condition selected to expose variation.

Acceptance: paired controls and all metrics from the same runs, uncertainty
reported, no selection of only successful seeds. One figure should show capacity
and separation, with full tables as supplementary artifacts if space permits.

### B. Successive continual learning without replay

Addresses AE.2, R3.3, R4.7 and part of R4.10.

- Replace independent resets with one evolving network per seed: a base session
  followed by a proposed 10 additions. Save a checkpoint after each session.
- Include both shared-prefix extensions and new branches from the root; ensure
  their first novel symbol actually differs. Include a chain of extensions and
  several sequence lengths/branching depths. Save all generated instances and
  justify complexity by counts of learned prefixes and transitions per session.
- Use fully active core plasticity as the primary no-gating protocol. Include
  prefix-gated learning as a named control if retained; never supply an oracle
  novelty boundary while claiming autonomous detection.
- No replay of historical sequences during training. Frozen evaluation of old
  sequences is allowed; verify it changes neither weights nor learning state.
- At every session record acquisition, accuracy on every earlier session, and
  forgetting relative to each session's best earlier accuracy. Save the full
  session-by-session accuracy matrix, not only an overall mean.
- Measure separately: (i) old-trajectory preservation against the immediately
  preceding and initial learned checkpoints; (ii) shared-prefix reuse against
  its old reference; (iii) novel-suffix overlap; (iv) exact state collisions.
  Do not let prefix length mechanically dominate a single full-path metric.
- Compare unrelated overlap with k/N_S (0.015 at the baseline) as a reference
  expectation, not evidence that learned populations are independent or random.
- Keep training budgets fixed or use a predeclared acquisition criterion with
  a maximum budget and report failures, exposure counts and stopping rules.

Acceptance: at least five complete seeded session histories; retention and
structural measurements at every session; all failures visible. If interference
appears, report it and narrow claims rather than tuning on the final test runs.

### C. Lexicon audit and successive phoneme extensions

Addresses R4.5, R4.10 and AE.3.

- Exact corpus already recovered: 28 base words, 51 nonempty prefixes, 52 states
  including root, 51 transitions; extended corpus has 63 nonempty prefixes,
  64 states including root, 63 transitions. Exactly 12 states/transitions added.
- List the eight words: cats, candy, campus, dollar, learner, learning, news,
  phoneme. Use the notebook's exact pronunciations, longest known-prefix lengths
  and suffix lengths. Report reuse per word and seed; do not infer a suffix-
  length effect from one illustrated camp/campus pair.
- If scope permits, introduce the existing eight extensions successively in
  seeded, recorded orders, applying the measurements from B. Any new chain
  such as interest/interesting/interestingly requires explicit new corpus data,
  counts and a fresh protocol; do not imply it was already tested.

Acceptance: corpus/count table and per-word reuse always included; a full
multi-session phoneme experiment is conditional on time after A and B.

## 3. Robustness and additional baselines

### Population-corruption mechanism

Addresses R4.9 and AE.4. Pair intended-neuron removals across random and competing
replacement conditions. Keep the same k, integer corruption counts, sequence
instances, trained weights, evaluation candidates and trial counts. Record State
and Output changes, competing population overlap, ties, and per-seed accuracy
differences. Include removal-only activity as a diagnostic if compatible with
the intended activation model. Treat "lost intended input dominates" as a
hypothesis until this intervention supports it.

### Whole-phoneme errors and trie decoder

Addresses R3.5 and AE.4; agree scope with co-authors after A/B. Use the exact
lexicon and identical perturbed strings for the neuronal model and a nearest
edit-distance lexicon/prefix-trie decoder. Predeclare insertion, deletion and
substitution rates and their denominator; exclude identity substitutions,
record ambiguous/homophonic targets and declare tie handling. Evaluate clean
accuracy and each error type separately, then combined corruption. Both models
receive the same label vocabulary and test instances. Prefix lookup alone is
not an error-tolerant baseline: specify the edit-distance decoding procedure.
Do not describe dictionary-phoneme classification as acoustic speech recognition.

Cheng et al. is initially a related-work comparison, not an experimental baseline
unless a meaningful common task/supervision budget can be specified. The frozen
core already provides a direct control for the effect of Hebbian core learning.

## 4. Manuscript and response letter

| Comments | Required change | Evidence / acceptance |
|---|---|---|
| AE.1, R2.7, R3.1, R4.11 | Narrow contribution to readable prefix-history states; define absence of minimization | Abstract, Introduction and Conclusion agree; explain no explicit merging of functionally equivalent histories |
| R2.1 | Distinguish abstract q, State S and Transition A | One explicit update/representation definition with no assumed one-to-one mapping under collisions |
| R2.2 | Specify predefined Input/Output construction | N, k, disjointness, seeds and reset state match executable code |
| R2.3 | Define terminal identity, decoder and ties | Candidate sets, maximum-overlap rule and tie policy stated for each evaluation |
| R2.4 | Rename manuscript Output W to O | Check equations, labels, captions and text; explain historical Python name if needed |
| R2.5, AE.3 | Document train/reference/evaluation and code provenance | Figure 2 uses epoch 24/25 trained histories, not an unseen test set; exact seeds and artifacts accompany revision |
| R2.6, R4.3 | Explain partial supervision correctly | Absence of Output feedback protects autonomous intermediate dynamics; terminal timing associates labels |
| R4.1 | Define Hebbian plasticity, recurrence and competitive inhibition | Concise definitions tied to actual update equations |
| R4.4 | Explain sparse directed connectivity and probabilities | Sampling, initial weights, no self-synapses, normalization and parameter selection match code |
| R4.2, R4.8 | Remove duplicate acronyms and cite panels specifically | One copy edit pass over definitions and every figure reference |
| AE.5, R3.2, R3.4 | Review reference relevance and suggested papers | Read primary Cheng/Yang papers before adding; justify relevance without implying methods were compared experimentally |
| R1 | Address available general concerns | Note no specific written comments were supplied; do not invent responses to unseen attachments |

Reduce repeated material across Introduction/Background/Related Work/Discussion/
Conclusion to make space for A/B. A converging-history/cycle experiment is lower
priority: implement only with a clear equivalence/readout criterion; otherwise
narrow claims. Do not promise general automaton inference as an untested result.

Response letter: one entry per AE/R comment with the action, manuscript section,
figure/table, exact artifact and limitation. Distinguish completed experiments,
clarifications and declined/out-of-scope additions. Public repository publication
and a software license need co-author/maintainer decisions; local commits do not
constitute publication.

## 5. Proposed schedule and stop rules

- **10–13 December:** resolve provenance/protocol discrepancies, fix the new
  baseline, agree scope and page allocation with co-authors.
- **14–19 December:** capacity and successive synthetic experiments; pilot first,
  then freeze configurations and run all paired seeds. Inspect failures early.
- **20–23 December:** exact phoneme/reuse reporting and corruption mechanism;
  successive phoneme and edit-distance experiments only within the agreed budget.
- **24–28 December:** update manuscript figures/text and response letter together;
  reduce repetition and audit references. Report negative results candidly.
- **29–31 December:** co-author review; clean-checkout artifact/notebook run,
  numerical cross-check, response coverage and final submission buffer.

If the full reproduction baseline cannot be established, explicitly replace the
affected submission experiments with newly documented results rather than claim
exact recovery. If optional experiments threaten A/B or the deadline, narrow
claims and explain the omitted scope. No indefinite parameter search, and no
new experiments are marked completed by this plan.
