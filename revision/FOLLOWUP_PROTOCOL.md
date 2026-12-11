# Joint retention tuning and R3.1 structural diagnostic

Declared 11 December 2026, after the completed 177-run tuning study and before
these runs. This is an adaptive follow-up, not part of its frozen selection.
The earlier results and source archives are unchanged. No AC equations, neural
areas, intermediate supervision, replay, or prefix gates are added.

## Joint lexical tuning

Use the original 28 base words plus eight additions, N=2000, k=30, original
probabilities and incoming-L1 normalization. Base core rate .003, output .4,
25 base epochs. All conditions for a seed restore the identical trained base.
The addition order is paired. Evaluate base and extension words separately,
including 20% replacement of each input symbol's active neurons. Evaluation is
frozen. No old words are presented for learning after base training.

Discovery: networks 57001..57002, orders 67001..67002; three noise trials/word.
Extension core rates .001, .0015, .002, .0025, .003 at 10 and 20 presentations;
add .0015/.002/.003 at 30 presentations and .001/.0015 at 40 presentations.
Also test inverse-square-root schedules starting at .003 and .006, 20
presentations. Keep output rate .4. This is 17 paired configurations per seed.
These include matched cumulative-rate exposures, although multiplicative
updates and changing populations make beta times exposure only an approximation.

Select at most two nonbaseline conditions by the minimum of final base clean
recall and final new-word noisy recall, subject to base clean >=.95 and extension
clean >=.95 when feasible. Report the Pareto frontier and every failure. Freeze
selection before five fresh network/order pairs 58001..58005 / 68001..68005.
Confirm alongside the original .003/20 and prior .001/20 conditions, with ten
noise trials/word. The practical joint target is >=.95 base clean recall,
>=.95 extension clean recall, and >=.75 new-word noisy recall. If no condition
meets it, say so. Do not select again using confirmation data.

## R3.1: generalization beyond prefixes

Use two symbols, a/b, and terminal binary acceptance labels only. No internal
state or transition is clamped, no label feeds back into the recurrent core.
Three known automata: last-symbol-is-a (two states; local positive control),
parity of a (two states; a toggles and b self-loops), and count-a modulo three
(three states; a cycles and b self-loops, accept residue zero). Terminal labels
specify acceptance, not hidden state IDs; true states are used only in analysis.

Train all 30 nonempty strings of lengths 1..4 for 50 shuffled epochs. Probe at
initialization, epoch 10, and epoch 50. Test every string of lengths 5..8 (480),
and 24 distinct strings per true state at each length 12, 20 and 40. Test sets
are disjoint from training. Report binary balanced accuracy (equal weight for accept and reject),
ordinary strict accuracy and the stored macro average over true states. These
are different for the mod-three task; a constant-reject classifier has binary
balanced accuracy .5 but true-state macro accuracy 2/3. Fit State population centroids only on training histories, then
test hidden-state decoding on unseen histories. Also compare State-cap overlap
for equivalent and inequivalent histories matched on length and final input
symbol, so trivial last-symbol similarity or general collapse cannot establish
state recovery. Plot a^1 through a^20 to inspect actual returns around cycles.

Compare original core .003, reduced core .0001, and literal frozen random core,
all with terminal readout learning .4. Five paired networks 59001..59005.
These are diagnostics, not an architecture search or a claim of explicit FSM
minimization. Training-prefix classification, unseen-history classification,
hidden-state decoding, and actual cap reuse are separate outcomes. A frozen
random control distinguishes learnt state reuse from random-feature fading.

Motivation: Weiss, Goldberg and Yahav (ICML 2018) distinguish an automaton's
behavior from the abstraction of recurrent states, and use distinguishing
continuations/counterexamples. Here we use known target automata to evaluate
both behavior and State populations, without adding an extraction algorithm:
https://proceedings.mlr.press/v80/weiss18a.html

## Adaptive discovery addition, before any confirmation

After 30/34 lexical screen runs had completed, lower extension rates/exposure
preserved clean base recognition but did not reach the joint clean/noisy target.
Several initially recognized base words were lost across rates .001–.0025. Add
four profiles on the SAME two discovery network/order pairs, three noise trials:

- Base 50 epochs, extension core .001, .002 or .003; 20 presentations/addition,
  readout .4. This tests stronger initial training before the no-replay stream.
- Base 25 epochs, extension core .001, 40 presentations/addition, readout .2.
  This pairs with the existing .001/40/.4 profile to test readout interference
  without doubling the readout's approximate cumulative plasticity budget.

These eight runs are a declared adaptive addition, not independent confirmation.
The original 34-run plan remains unchanged. All profiles are considered by the
same stated selection rule, before fresh confirmation. If a selected profile
uses 50 base epochs, also confirm the matched 50-base/.003/20 control, so an
improvement cannot silently be attributed only to its changed extension rate.
Report the initial base score and training budget for every condition.

## Proportional-size check on the actual phoneme vocabulary

Separate from the rate/exposure selection, test N=4000 and k=60 in all four
areas (same k/N=.015; approximately four times as many potential synapses).
Earlier proportional-size checks used synthetic streams, not this lexical task.
Compare extension core .001 and .003 with 20 presentations, base 25 epochs at
.003, readout .4. Use the same two discovery network/order seeds and three noise
trials/word. Graphs and encoders across sizes are not nested; report both N and k.
These four runs are a size screen, not part of the frozen 42-run rate selection.
If either meets all three joint mean targets, freeze the best joint score before
five paired fresh networks/orders 58001..58005 / 68001..68005, ten noise trials.
Its 2,000/30 comparator is already included in rate confirmation. If neither
meets the targets, retain and report the size check as exploratory evidence and
do not spend further confirmation runs on an unsuccessful enlargement.
