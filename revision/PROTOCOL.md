# Reviewer-focused experiment protocol

Fixed before reading the completed campaign. No changes to AC learning rules,
feedback paths, inhibition, supervision or input encoders. All standard areas
have 2000 neurons, k=30, p_core=.2, p_output=.4, beta_core=.003 and beta_output=.4.
Only State size changes in the requested capacity intervention. Frozen controls use the same normalized initial graph and disable both core
plasticity and subsequent core normalization. This prevents numerical tie drift
from repeated normalization; Output teaching remains active.

## Capacity: 120 runs

Five paired topology/network instances (11/41101,22/41202,33/41303,44/41404,
55/41505). Random binary trees include their empty root in Q; root excluded from
decoding. Sibling edges have distinct labels, and topology is matched across
alphabet sizes. Conditions: Q=8,16,32,48,64 with alphabet 8; Q=32 with alphabets
2,4,16; Q=32,64 with State sizes 4000 and 8000. Every condition has learned and
zero-core-plasticity members. 25 shuffled epochs; epoch-24 references and
25 queries. Report top-1, strict and tie-fractional decoding, terminal accuracy,
self/nearest overlap, margin, exact collisions, exposure and usage. Record
untrained geometry and a matched independent uniform-population reference.
Five instances support descriptive variability, not a universal capacity law.

## Successive synthetic learning: 30 runs

Five paired input-stream/network instances; nominal base lengths 6 and 20.
Eight base sequences trained six epochs. Ten successive sessions add two
sequences each, trained 12 epochs without replay. One sequence extends an
established prefix; the other introduces an internal branch or a new root
branch. Root symbols 12-15 are reserved for sessions 1,4,7,10. Selected continuation families grow by two symbols at selected sessions while
retaining an established four-symbol prefix. Exact instances and actual
prefix counts are retained. Compare learned, zero-plasticity random, and core
frozen after base training (Output remains plastic). Evaluate all seen labels,
with a growing candidate vocabulary. Retain full accuracy matrices, acquisition,
old/all recognition, original and consecutive trajectory preservation, prefix
reuse, novel-suffix overlap and exact distinct State populations.

## Phoneme learning and corruption: 10 runs

Five networks, learned and zero-core-plasticity controls. Existing 28+8 lexicon;
disjoint predefined Input/Output populations, terminal supervision only. Train
28 base words 25 epochs. At the base checkpoint measure:

- Seven neuron-corruption fractions 0,.1,...,.6; ten trials per word, with the
  same intended-neuron deletions paired across erasure, random substitution and
  competing-symbol mixture. Random streams shared across networks and controls.
  Erasure has fewer active inputs and is explicitly a diagnostic.
- Every single phoneme deletion, insertion and nonidentity substitution over
  the fixed alphabet. Macro-average over words and uniformly weight valid edit
  operations within each word. Repeated observed strings retain their probability
  mass. Compare overlap-decoded neuronal outputs with minimum unit-edit-distance
  lexicon decoding. Use expected accuracy under uniform tie breaking for both,
  with strict accuracy and tie rates alongside it. The channel ambiguity ceiling
  is computed exactly under this declared generative distribution.

Restore the same base checkpoint independently for successive unfrozen,
successive prefix-gated, and batch unfrozen vocabulary extension. Each new word
gets 20 presentations in successive protocols. Batch protocol gets 20 shuffled
epochs over all eight words. Prefix-gated boundaries come from the available
lexicon and are explicitly an oracle control. Record per-word shared-prefix
reuse and measured suffix responses before/after acquisition. Successive word
order is seeded independently for each network. Evaluation disables both
plasticity and normalization; hash weights to verify frozen evaluation.

## Functional reuse: five paired runs

Eight base strings, length20, alphabet12, six base epochs. Starting at the same
checkpoint, independently train a new length20 word with an established length10
prefix or an unfamiliar length10 prefix. Both have the identical length10 suffix
and same terminal target. Record all 16 acquisition epochs and accuracy under
20% input-neuron substitution (ten fixed test perturbations), plus final old
recognition. No stopping criterion or configuration is selected from this curve.
A five-pair result can support or fail to support a transfer benefit; it does not
isolate all possible curriculum and prefix-content effects.

## Analysis and scope

Mean and sample SD across paired graph/network instances; perturbation trials
are averaged within network before computing variability. Display individual
paired effects where useful. Prefix reuse is evaluated separately from old-path
preservation and novel-suffix overlap. Shared history is not treated as an
independent learned-reuse benefit without the transfer comparison. No loops,
new plasticity mechanisms, raw-speech pipeline or new AC model are introduced.

## Declared exposure follow-up

The first fixed-budget stream (seed41100) showed loss of old recognition despite
perfect new-label acquisition. To distinguish necessary acquisition from excess
exposure, a paired follow-up stops a session when both new labels are recognized
strictly (no output ties), with the same maximum12 epochs. It never consults
old-label retention to stop. The initial graph, streams, model and base budget
are identical. Seed41100 is exploratory; seeds41200-41500 are separate
confirmation streams. Both lengths6 and20 are run and all outcomes retained.
The fixed-budget campaign is retained in full; the follow-up does not replace it.

## Exact positive-weight normalization optimization

Later workers avoid allocating `abs(W)` when all weights and Hebbian updates are
positive: summation reads W directly. An optional C loop also evaluates
`data[i] /= denominator[index[i]]` without allocating the gathered denominator
array, and accumulates each CSR column sum in the same order as SciPy. It uses
ordinary float64 addition/division, with compiler reassociation and fused
operations disabled. A NumPy/SciPy fallback is always available. The `pyac`
library itself is unchanged.

Original versus optimized executions gave exactly identical populations and
every sparse weight (maximum error 0) across 60 small sequences, 12 full-size
sequences, and three sequences at each of 4,000 and 8,000 State neurons,
including initialization, training and frozen evaluation. See
`normalization_validation.json`. No model equation, operation order or tie rule
changes. Earlier native executions remain valid. Result source fingerprints
capture file contents at completion; runtime variants and validation are retained
in the artifact provenance rather than inferred from a changing file's hash.
