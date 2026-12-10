# Minimal-parameter continual-learning follow-up

Declared 11 December 2026 before running this follow-up. The earlier reviewer
study and its negative results remain intact. Change learning rates, their
session schedules, area sizes and declared training exposure only. Keep the
four-area graph, k=30, probabilities, multiplicative Hebbian updates, incoming
L1 normalization, terminal supervision and no-replay setting unchanged.

## Discovery

Two new paired stream/network instances: 61001/51001 and 61002/51002. Base length
6, eight base labels, ten sessions with two additions each. Use the same stream
generator as the reviewer study. Six base epochs and twelve epochs per addition
session. Base readout rate stays 0.40; reducing its extension rate therefore does
not handicap initial base acquisition. Test:

- baseline core 0.003/readout 0.40, and a literal frozen-random-core control;
- constant core rates 0.001, 0.0003 and 0.0001;
- extension-only core reduction to 0.0003 after base training at 0.003;
- extension readout rates 0.10 and 0.03, with original core rate;
- constant core 0.0003 combined with extension readout 0.10 or 0.03;
- inverse core schedule 0.001/session after base training at 0.003;
- inverse joint schedule: core 0.001/session, readout 0.10/sqrt(session);
- geometric joint schedule: core 0.001*0.8^(session-1), readout 0.10*0.9^(session-1);
- enlarge State+Transition to 4000, Output alone to 4000, or all three dynamic
  areas to 4000, retaining Input at 2000 and all active populations at 30;
- enlarged State+Transition with core 0.0003/readout 0.10.

Increasing size changes neural graph statistics and parameter count; sampled
graphs across sizes are not nested. Input codes are identical across sizes.
Within a size/rate comparison the graph and input stream are paired.

Measure clean top-1, strict and tie-fractional recognition for each label/cohort,
base recognition, new acquisition, original trajectory preservation and actual
learning rates/exposure. Record when each new batch first reaches strict
acquisition, even when fixed-budget training continues afterwards. Evaluate 20%
input-neuron replacement at base and end, averaging three noise trials per word
for discovery. No noisy or old-label evaluation updates the model.

Select rate candidates by mean final strict recognition, requiring initial base
strict accuracy and mean session acquisition both >=0.90 when feasible. Frozen
core is a diagnostic and cannot be selected as the proposed fix. Preserve every
screened result. Compare the best constant and scheduled candidates, and any
competitive size intervention, on the two discovery length-20 streams; compare
fixed exposure with stopping on strict acquisition (maximum 48 epochs). This
allows slower rates enough opportunities to learn, with exposure recorded.

## Confirmation

Freeze selected configurations in selection.json before running five fresh
stream/network pairs: 62001..62005 / 52001..52005, at base lengths 6 and 20. Compare
with baseline using identical streams. Use ten paired noise trials per word.
Selection is based only on discovery data; do not replace a selected candidate
using confirmation scores. Report all confirmation outcomes, not only original
base retention or the latest pair of labels.

A practical target is >=90% final strict recognition across all seen labels and
>=95% mean current-batch acquisition. Report noise tolerance and graph/population
changes alongside retention: nearly disabling learning is not evidence of a
successful stability/robustness balance. Finite success is not indefinite memory.
If a selected setting succeeds over ten sessions, test twenty-session continuation
on separate stress streams, retaining all failures. New root symbols extend the
alphabet as necessary; no neural area or learning rule is added.

Literature context: the original AC definition remains the model; RWalk's
separation of forgetting from inability to acquire motivates the joint metrics.
No EWC, replay, gating rule, new inhibition or other retention mechanism is added.

## Additional discovery declared after the first 12 completed screen runs

The core-only screen shows increasing clean retention with smaller core rates but
reduced final noisy recognition. The previous frozen-learned-core control also
showed readout interference. Before any independent confirmation, add four
profiles on the same two discovery pairs, fixed twelve epochs/session:

- base core 0.003, extension core 0.00001/readout 0.03;
- base core 0.003, extension core 0.0001/readout 0.03;
- base core 0.003, extension core 0.0001/session and readout 0.1/sqrt(session);
- core 0.0001 from the start, extension readout 0.03.

These fill the joint low-rate and strong post-base-reduction combinations rather
than introducing a different learning mechanism. All eight added runs are
reported alongside the original screen. No confirmation stream has been run.

## Exposure follow-up selection (after 34 completed discovery runs)

The strongest acquired constant-rate setting is core 0.0001/readout 0.40. The
inverse-core schedule has the best all-label retention among completed schedules
with >=90% mean session acquisition. The additional small inverse joint schedule
has higher retention (85.7%) but only 82.5% session acquisition, so it is tested
with adequate exposure rather than accepted as a successful setting. Compare
these three and baseline on both length-20 discovery streams, fixed 12 epochs
versus acquisition stopping at maximum 48. Also test the best constant, small
inverse joint schedule and baseline with stopping on the length-6 discovery
streams. Remaining larger-area results will be retained; promote a size setting
only if its fixed-exposure retention is competitive with the best rate setting.

## Further low-rate discovery (before confirmation)

The length-20 core-0.0001 acquisition-stopped result retains 58.9% despite 100%
current acquisition; length-6 retention was 94.6%. Test core 0.00003 and 0.00001,
from base training onwards, with original readout 0.40 and acquisition stopping
(maximum 48), on both lengths and the same two discovery pairs. These eight runs
measure whether the longer stream requires still smaller updates. Interpret any
success alongside the literal frozen-random control and input-corruption scores;
clean success near zero plasticity is not sufficient evidence for learned robust
representations. No confirmation results have been observed.

## Proportional-size discovery declared before confirmation

The fixed-k enlargement screen is complete: enlarging recurrent areas or all
three dynamic areas gives 37.5% final clean recognition; enlarging Output gives
44.6%, versus baseline 41.1%. Larger State+Transition with core 0.0003/readout
0.10 gives 50.0%, below the better small-network rate settings. No such fixed-k
size profile is promoted to length-20 testing.

To distinguish extra neurons from larger population codes, also test all four
areas at 4000 neurons with k=60 (same k/N as the 2000/30 baseline). Keep the same
p, equations and no-replay protocol. Compare original core 0.003 and reduced core
0.0001, both with readout 0.40 and acquisition stopping at maximum 48, at lengths
6 and 20 on both discovery pairs (eight runs). Graphs/input codes across sizes
are not identical or nested; this is a paired stream/seed comparison. This costs
approximately four times the possible synapses, and is reported as a resource
change rather than an algorithmic improvement. Add these runs to the exploratory
follow-up before freezing selection. The original fixed-k results remain intact.

## Separating core exposure from readout exposure (before confirmation)

Acquisition stopping reduces both recurrent updates and readout teaching. To test
whether its weak noisy recognition partly reflects insufficient readout exposure,
add an exposure-only diagnostic: at the first strict clean acquisition of the
current new pair, set its core rate to zero for the remainder of that session,
while continuing terminal Output teaching to twelve epochs. Reset the declared
core rate at the next session. No old sequence is trained; no intermediate cap is
supervised; the equations are unchanged. Compare original rates and core 0.00001
on both lengths and discovery pairs (eight runs). Save both core and total epochs.
This is an explicitly different training schedule, not the same as stopping all
teaching. It is selected only if it improves the joint measured trade-off.

## Reduced-start inverse schedule (before confirmation)

All original inverse profiles began base learning at 0.003. To avoid interpreting
failure after a strongly plastic base as evidence against every annealing choice,
add core 0.0001 during base learning followed by core 0.0001/session, readout
0.40 throughout. Use acquisition stopping (maximum 48), both lengths, both
discovery pairs (four runs). This directly compares annealing from a reduced
initial rate with the constant reduced rate. Keep all previously failed schedules.

## Locked confirmation and twenty-session stress test

Selection was frozen in `selection.json` after all 92 discovery simulations and
before any confirmation was launched. The primary setting is the reduced-start
inverse core schedule with acquisition stopping. Confirm five conditions on five
fresh pairs per length: original fixed exposure, original acquisition stopping,
constant core 0.0001 with stopping, inverse core 0.0001/session with stopping,
and a literal frozen-random core with stopping. Output rate remains 0.40.

Independently of the confirmation outcome, continue the primary selected setting
for twenty sessions on five additional network/stream pairs 54001..54005 /
64001..64005, both lengths. This gives 48 final labels. Average three noise draws
per word within each stress network. The stress condition is not used to replace
the locked selection. Continue genuinely new root branches every third session:
`revision/tuning_stream.py` matches the original first ten sessions exactly and
adds new root symbols 16, 17 and 18 in later sessions. The original generator
contains only four explicitly listed new-root sessions, so it is unchanged for
all prior ten-session runs. Tests verify identical first-ten data and all seven
new roots in the twenty-session continuation. No model equation is changed.

## Direct phoneme-vocabulary transfer check

After completing the synthetic grid, declare one further comparison on the exact
28 base words and eight additions already stored in `artifacts/lexicon.json`.
Use five new paired network/word-order instances 55001..55005 / 65001..65005.
Compare original core 0.003 throughout, core 0.003 during base training followed
by 0.0001/session during additions, and a literal frozen-random core. Keep Output
rate 0.40, 25 base epochs and 20 presentations per added word in every condition.
No early stopping, replay, prefix gating or architecture change. The two learned
conditions have bit-identical base weights; only the extension learning rate
changes. Average ten paired 20%-replacement noise draws per word before and after
all eight additions. Report original-base recognition, all eight added words,
current acquisition, population preservation, and final noisy recognition over
all 36 words and both cohorts. This is a separate prospectively fixed comparison,
not a replacement for the locked synthetic confirmation. Retain all fifteen runs
in `lexical_runs.json.gz`, regardless of outcome. No further lexical parameter
search is planned.

## One moderate-rate phoneme follow-up, declared before its fresh runs

The first fixed comparison preserved initial base recognition with the aggressive
inverse schedule (97.1% final base versus 83.6% original), while all eight additions
were recognized cleanly. However, noisy recognition of the added words fell from
84.3% to 58.5%. This material cohort-specific trade-off motivates one additional
prospective comparison, amending the earlier intention to stop lexical testing.
Test a single modest reduction: keep core 0.003 during base training, then use
constant core 0.001 during all additions, versus original core 0.003 throughout.
Use five new paired network/order seeds 56001..56005 / 66001..66005; retain the
same 25/20-epoch exposure, Output rate 0.40 and ten paired noise trials. No rate
is selected from these fresh results. A useful practical outcome would retain
>=95% base recognition and >=75% noisy extension recognition; report the actual
trade-off even if those targets are missed. Save both complete conditions in
lexical_moderate_plan.json and lexical_runs.json.gz. No architecture or plasticity
rule is changed, and no further parameter variants are part of this follow-up.
