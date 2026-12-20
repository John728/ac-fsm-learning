# What changes when the circuit learns campus?

[Figure 5](../figures/phoneme_example.pdf) separates preservation of a history's State membership from the strength of a fixed terminal Output association. It uses five matched reruns of the eight-word lexical block. The historical image, earlier single-word illustration and current batch comparison answer different questions.

## Why the submitted zeros cannot be interpreted as absent activity

The [transcribed original matrix](../artifacts/published_summary.json) has two zero suffix rows before training. Yet column 5 has 0.10 overlap with the K AE reference, and column 6 has 0.07 overlap with K. Both columns already record State activity.

Suppose the same six reference sets were used at both checkpoints. At column 2 the K AE row is 1.00 both times. With 30 winners, even one changed member would reduce this to 0.97 or less. The two column-2 populations must therefore be identical. Their overlap with any fixed camp AH reference must also be identical. The submitted values are 0.00 and 0.10. Thus those cells cannot both be ordinary overlaps against fixed references. In fact, setting the last two State rows of the post-training matrix to zero reproduces the entire pre-training State block. This is consistent with unassigned or hidden references. The precise original operation is unknown. The old notebook displayed an existing image.

The September [recorded paths](https://github.com/John728/ac-fsm-learning/blob/6e97f94/results/archive/2026-09-22-first-figures/2026-09-22-structure-figures.md) independently document that seed 41100 retained its suffix membership. The [archived recording code](https://github.com/John728/ac-fsm-learning/blob/6e97f94/population_robustness_figures.py) disabled learning on known prefixes during extension. The [matched readout study](https://github.com/John728/ac-fsm-learning/blob/6e97f94/context_diagnostics.py) used that same boundary. The archived 0.003 State-plus-Transition readout condition gives the reported 99.3%, 97.9% and 100% recognition figures. The original heatmap's precise generator and run identity remain unverified.

## Measurements

The [lexicon](../artifacts/lexicon.json) includes AH in *done* and S in *first*. Neither K AE M P AH nor K AE M P AH S is among the 51 trained nonempty histories. A probe drives the circuit through each phoneme from reset. A 30-neuron State population is selected at every step, including a continuation that has never been trained. The history label identifies the input to the probe. Its existence in a plot says nothing by itself about prior learning.

[Simulation](campus_audit.py) and [analysis](campus_report.py) use seeds 41100, 41200, 41300, 41400 and 41500. Each network learns the 28 base words for 25 epochs. Each condition starts from the same restored base weights, verified by fingerprint. Each extension is presented 20 times. Batch order is shuffled each epoch. No old words are replayed in training. Testing disables both learning and normalisation. Weight fingerprints are checked before and after probing, and each prefix probe is checked against the corresponding step of a single full trajectory. The per-seed files store the actual winning neuron IDs.

| Condition | Mean State overlap on first four steps | On final two steps | Noisy campus recognition |
|---|---:|---:|---:|
| Campus alone, whole path plastic | 100% | 100% | 88.0% |
| Campus alone, train Output only | 100% | 100% | 40.8% |
| Eight words, whole paths plastic | 97.2% | 70.7% | 79.2% |
| Eight words, plasticity after the known prefix (Fig. 5) | 90.0% | 35.0% | 70.4% |

The readout-only control freezes the learned core after base training. The prefix-gated condition disables recurrent updates during the longest known prefix of each extension and enables them on its suffix. It leaves the shared weights available for changes elsewhere. The original eight-word schedule is distinct from the fully plastic synthetic experiment in Fig. 3. A supplied prefix length is extra information and needs explicit disclosure.

Before extension, the two clean suffix responses shared at most 3 and 4 neurons respectively with any known history. Holding the history fixed and replacing the last symbol with each of the other 24 gave maxima of 13 and 10. Holding the suffix fixed and replacing camp by each of the other 27 base words gave maxima of 5 and 4. None reproduced the exact population. These tests show dependence on both history and current symbol for these probes. They do not prove a different State set for every possible string.

The isolated fully plastic addition retained all six clean State sets in all five runs. For each suffix step, we fixed the original presynaptic and postsynaptic winners and measured the sum of connecting weights per target neuron in each of the four input/core fibres. Mean weight ratios were 1.0599–1.0604. With only the readout trained these ratios were 1.0. Both acquired the exact clean campus Output code. With six of 30 Input neurons replaced at every step, full plasticity performed better in every network (50 paired draws per seed, mean ± sample SD 88.0 ± 8.7% versus 40.8 ± 9.4%). This diagnostic scores unique wins among all 36 reserved codes. It measures one word and does not isolate a causal effect of one particular fibre.

## Reading the new figure

Both panels show mean normalised overlap across five networks. Each column represents the entire phoneme history ending at that step. Each State row uses the corresponding post-extension population as its reference in both panels. The last two rows use fixed Output target codes. We divide each intersection by 30 within a network before averaging across networks.

Panel (a)'s State diagonal measures preservation. Its mean is 0.90 for the four shared steps and 0.35 for the two suffix steps. Panel (b)'s State diagonal is 1 by construction. Terminal campus Output overlap rises from 0 to 0.91, with correct recognition in all five networks.

Only the /P/ endpoint for camp and final /S/ endpoint for campus are the intended word decisions. At /P/ the camp score stayed at 1 in all networks. At final /S/ the campus score rose from 0 to 30, 29, 27, 22 and 29 matching neurons out of 30, respectively. The mean overlap of 0.913 is distinct from classification accuracy. All five are unique wins because the disjoint target sets leave at most eight winners for any rival.

The new gated batch preserves all 30 final State neurons for 41100 and 3, 1, 5 and 5 for the other seeds. The [earlier captures](../artifacts/populations/) give 30, 3, 1, 5 and 3. The first four networks match across all six steps at both checkpoints. Seed 41500 differs even before training, with 0 of 51 untrained base histories identical versus 51 of 51 for each other seed. The precise initialisation discrepancy is unresolved. No seed has been dropped or replaced, and the new graph uses only the paired reruns.

## Reproduction

With the simulator environment from the repository README, run from the repository root. The first command repeats the simulations and is optional for rendering.

```bash
python -m revision.campus_audit
python -m revision.campus_report
python -m pytest -q checks/test_campus_audit.py
python -m revision.manuscript
```

The [stored measurements and summary](results/campus_audit/) suffice for the notebook. To rerun a single seed, append its number to the first command.
