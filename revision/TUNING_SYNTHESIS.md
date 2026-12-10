# What the learning-rate and size follow-up establishes

Completed **177 new simulations**: 92 synthetic discovery runs, 50 locked independent confirmations, ten twenty-session stress runs, fifteen original-vocabulary comparisons and ten further prospectively specified moderate-rate comparisons. Every reported confirmation/vocabulary/stress condition has five paired instances. ± denotes sample SD across instances; noise draws are averaged within network. All experiments retain the original AC equations and no-replay setting.

## Clean continual retention can be much better

The strongest confirmed simple synthetic regime uses **core beta 0.0001 during the six base epochs, then 0.0001/t in addition session t**, while keeping **Output beta 0.40**. End a session when both new labels are uniquely correct, with a maximum of 48 epochs. The stopping decision never uses old-label recognition. Neuron counts stay 2000 and k stays 30.

| Setting | All seen, L=6 (%) | All seen, L=20 (%) | Noisy all, L=6 (%) | Noisy all, L=20 (%) |
|---|---:|---:|---:|---:|
| Original, 12 epochs | 36.4 ± 5.9 | 36.4 ± 5.3 | 34.6 ± 4.9 | 38.4 ± 5.5 |
| Original, acquisition stopping | 50.0 ± 5.6 | 39.3 ± 2.5 | 21.7 ± 1.6 | 35.2 ± 4.0 |
| Constant core 0.0001 + stopping | 92.1 ± 6.9 | 62.9 ± 7.8 | 17.1 ± 2.0 | 16.9 ± 3.9 |
| Inverse core 0.0001/session + stopping | 100.0 ± 0.0 | 90.7 ± 4.1 | 17.1 ± 1.8 | 18.4 ± 3.0 |
| Frozen random core + stopping | 100.0 ± 0.0 | 100.0 ± 0.0 | 16.3 ± 2.0 | 18.4 ± 4.6 |


The selected schedule acquires every current pair in every confirmation session. Initial long-sequence base recognition is 97.5% with the reduced initial core rate versus 82.5% at the original rate; the lower-rate benefit therefore includes initial representation quality as well as retention. Constant core 0.0001 and its inverse schedule start from identical base weights, isolating the effect of the subsequent schedule. For L=20, the inverse schedule improves final all-label recognition by **27.9 percentage points** over the constant reduced rate (paired 95% t interval: **19.9 to 35.8 pp**, five pairs). Relative to the original rate with the same stopping rule, the gain is **51.4 pp** (44.7 to 58.2 pp). This does not establish a universal optimal rate or a retention scaling law.

On five further fresh instances per length, the same locked schedule recalls **98.3 ± 0.9%** of all 48 labels after twenty sessions at L=6 and **88.3 ± 5.8%** at L=20. Current additions remain 100% acquired. Genuinely new root branches continue throughout. The longer-stream decline is retained in the report; success over ten or twenty sessions is finite evidence.

## Bigger networks were not the useful intervention here

At fixed k=30 and original rates, discovery all-label recognition is 41.1% for the original network, 37.5% with doubled State+Transition, 44.6% with doubled Output, and 37.5% with all dynamic areas doubled. Doubling all four areas and k together (4000/60) also fails to improve the stopped low-rate L=20 result: 57.1% versus 58.9% at 2000/30. These are two-instance discovery comparisons, with changed graph statistics and parameter count; they do not prove that size can never help. They provide no reason to spend extra neurons on the present configuration.

## The paper's phoneme example supplies a direct matched-exposure test

Both learned conditions in each comparison start from **bit-identical weights** after 25 epochs on the original 28 words. Eight words are then introduced successively, twenty presentations each. Output beta remains 0.40. Only the extension core rate changes; there is no early stopping, replay or prefix gating. The first comparison uses fresh 55001–55005 networks; the moderate comparison uses a further independent 56001–56005 set. Compare conditions within their respective pairs rather than pooling the two baseline samples.

| Comparison / condition | Initial base (%) | Final base (%) | All eight additions (%) | Noisy base (%) | Noisy additions (%) | Noisy all 36 (%) |
|---|---:|---:|---:|---:|---:|---:|
| First comparison: original | 97.1 ± 3.0 | 83.6 ± 6.5 | 100.0 ± 0.0 | 89.1 ± 3.4 | 84.2 ± 5.5 | 88.0 ± 1.5 |
| First comparison: inverse after base | 97.1 ± 3.0 | 97.1 ± 3.0 | 100.0 ± 0.0 | 90.6 ± 1.7 | 58.5 ± 2.4 | 83.4 ± 1.7 |
| First comparison: frozen random core | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 30.9 ± 2.3 | 43.8 ± 4.1 | 33.7 ± 2.0 |
| Fresh moderate comparison: original | 98.6 ± 2.0 | 88.6 ± 3.9 | 97.5 ± 5.6 | 90.7 ± 3.0 | 79.0 ± 3.9 | 88.1 ± 3.1 |
| Fresh moderate comparison: core 0.001 after base | 98.6 ± 2.0 | 96.4 ± 2.5 | 100.0 ± 0.0 | 90.5 ± 1.1 | 60.7 ± 5.5 | 83.9 ± 1.5 |


The aggressive post-base inverse rate preserves **every initially recognized base label in all five instances**, while learning and retaining all eight additions. A milder threefold reduction to constant core 0.001 also raises base recognition, from 88.6% to 96.4%, with all eight additions recognized at the end. These are direct improvements of continual recall within the submitted model.

## The remaining trade-off must stay visible

Lower core plasticity preserves clean trajectories but weakens noise robustness of newly acquired words. With the aggressive inverse schedule, noisy extension recognition falls from 84.3% to 58.5%, while noisy base recognition remains 90.6%. The modest threefold reduction still lowers noisy extension recognition from 79.0% to 60.7%. Its prospectively stated joint target (at least 95% base recognition and 75% noisy extension recognition) is **not met**. Reporting only the 83–84% overall noisy recognition would hide this because 28 of the 36 words belong to the robust base cohort.

The synthetic selected regime has only 17.1%/18.4% recognition under 20% neuron replacement at L=6/L=20, similar to its matched frozen-random-core diagnostic. The frozen random core also recalls every clean label in that confirmation. Clean retention alone therefore does not demonstrate an advantage of learned core representations. In the vocabulary comparison, the learned base remains much more noise tolerant than the separate frozen-random control (90.6% versus 30.9% on original words after the full stream), demonstrating the value of base-phase core learning under this protocol. The baseline graph instances in that comparison are paired.

Noise replaces 20% of the neurons in **every** input-symbol population. This is population-code corruption, not a 20% rate of whole-phoneme edits or an acoustic speech test. No claim of noise-equivalence follows from the small samples or saturated clean endpoints.

## Consequences for the rewrite

The earlier broad negative conclusion should be narrowed: **strong ongoing plasticity disrupts sustained retention; smaller, decreasing core updates support high clean retention in a finite no-replay stream.** The experiments strengthen the paper by establishing an operating regime, isolating annealing from a constant reduced rate, demonstrating twenty successive sessions, and showing the same rate-dependent retention effect on the original phoneme vocabulary.

They do not establish robust continual learning of arbitrary sequences, indefinite memory, recruitment of new State membership, or a new retention mechanism. The original reviewer study's finding that clean suffix populations already exist before teaching remains intact. Output association learning, weight changes, population membership and robustness are distinct claims.

For a concise manuscript, use the synthetic confirmation curves and one phoneme retention/noise-by-cohort figure. Keep the complete search, size controls, cohort matrices, twenty-session continuation and alternative lexical comparison in the notebook/supplement. State each study's rates and training budgets explicitly: the synthetic and phoneme schedules have different base-phase settings. Keep the original robustness study at its original settings rather than attribute its scores to the tuned continual regime.

## Manuscript-ready result text

“In five independent stream/network instances, reducing the initial core Hebbian rate to 0.0001 and subsequently using 0.0001/t in addition session t, with training stopped on unique acquisition of the current labels, yielded 100.0 ± 0.0% and 90.7 ± 4.1% recognition of all 28 seen labels at base lengths 6 and 20. Current-label acquisition remained 100% in every session. Holding the reduced rate constant yielded 92.1 ± 6.9% and 62.9 ± 7.8%, respectively. A separate twenty-session continuation retained 98.3 ± 0.9% and 88.3 ± 5.8% of 48 labels. These results demonstrate rate- and exposure-dependent finite retention without replay or changes to the AC dynamics.”

“On the phoneme vocabulary, matched networks shared identical weights after base learning and received identical extension exposure. Reducing only the extension core rate from 0.003 to 0.001 increased base-word recognition from 88.6 ± 3.9% to 96.4 ± 2.5%, with all eight additions recognized after the complete stream. Recognition of corrupted added words decreased from 79.0 ± 3.9% to 60.7 ± 5.5%, while corrupted base-word recognition remained 90.7 ± 3.0% and 90.5 ± 1.1%. Controlling plasticity therefore improves retention while revealing a trade-off with robustness of newly acquired sequences.”

The metrics follow the acquisition/forgetting distinction emphasized by [Riemannian Walk](https://arxiv.org/abs/1801.10112); the model remains the original [Assembly Calculus](https://doi.org/10.1073/pnas.2001893117). These sources motivate the measurement and model specification, not a guarantee about the observed operating regime.
