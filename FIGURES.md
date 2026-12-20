# Manuscript figures

[Run this notebook](manuscript_figures.ipynb) from the repository root. Its five previews are rasterisations of the five vector files in [figures/](figures/). Use those PDFs directly with the existing TeX paths. Keep the spelling of `state_emergance.pdf` unless you also change the TeX. The older `paper.ipynb` is a historical reconstruction.

With NumPy and Matplotlib installed, the following exports the corrected vector artwork for Fig. 1 and redraws Figs. 2–5 from tracked data. Figures 2 and 3 use identical page dimensions, panel spacing, label sizes and unboxed legends below each panel. At a fixed column width, Figure 3 is now about 57% taller than its original two-panel layout. For the original footprint, use `extension(compact=True)` inside `plt.rc_context(STYLE)` from `revision.manuscript`.

```bash
python -m revision.manuscript
```

The notebook additionally uses Jupyter and Poppler’s `pdftoppm` and `pdftocairo`. The inline previews are PNGs. For vector zoom, open the PDFs or the matching SVG exports in `output/svg/`. The original per-run files for the sweeps in Figs. 2 and 4 are unavailable. Their archived summaries suffice for redraws. The newer five-pair controls are independent measurements. Keep their sample sizes and results separate.

## 1 · Circuit

[Core_Model.pdf](figures/Core_Model.pdf) uses [the supplied vector artwork](artifacts/reference/core_model_O.pdf) with the State-to-Output subscript corrected to O. It shows all six fibres in [the model](revision/core.py). The State self-loop and delayed State input to Transition are distinct. Output receives the terminal Transition and State populations. No Output fibre returns to the core.

## 2 · State readability

[state_emergance.pdf](figures/state_emergance.pdf) uses the [archived aggregates](artifacts/published_summary.json) and [protocol](artifacts/reference/2026-09-22-prefix-state-emergence.md). The root is excluded from chance. Keep the three panels and the 15-run result at 64 states (0.964 same-state overlap, 57.5% direct readout).

In a separate [five-pair check](revision/results/summary.json) at 64 states, eight symbols and k = 30, top-1 readout was 63.2%, 57.5% and 53.0% for State sizes 2,000, 4,000 and 8,000. The frozen random core scored 100% at each size. Clean decoding of previously encountered histories can therefore arise in a fixed circuit. These are top-1 results. The stricter unique-winner scores in the audit count ties as errors.

## 3 · Single and successive additions

[Continual_Extension.pdf](figures/Continual_Extension.pdf) replaces the former full-trajectory curve. The [prefix-gated record](artifacts/reference/2026-09-22-continual-extension-acquisition.md) contains the earlier 0.912 at r = 0.9. The [fully plastic record](artifacts/reference/2026-09-23-continual-extension-unfrozen.md) instead reports 0.619 for the full trajectory. Neither value estimates overlap restricted to the prefix.

**Panels (a) and (b).** Run `python -m revision.branch_probe` with the simulator installed to rebuild [the per-position data](revision/branch_probe.json). Five network seeds (101 to 505 in increments of 101) each use eight 20-symbol sequences, alphabet size 12, six shuffled base epochs and ten independent additions from the same restored checkpoint. We train the entire extension until the first correct readout or 12 presentations. The matched random core keeps readout learning active. Candidates are the eight base labels initially and all nine after extension. Ties use the first maximum.

For each position compare the parent before training with the new sequence after training. Average positions 1 through m for the prefix and m+1 through 20 for the suffix. Omit the prefix at m = 0. The full mean equals the two means weighted by segment length. Separately compare each of the eight old paths to itself before and after training. Average within each seed first. Shading denotes one sample SD across seeds.

The plastic circuit acquired all 50 additions. Mean base accuracy was 80% before and 81% after, averaged over ratios and seeds. This measures aggregate accuracy and does not establish that the same items remained correct. At r = 0.9, prefix, suffix and old-path overlap were 0.622 ± 0.254, 0.040 ± 0.056 and 0.331 ± 0.104. The frozen comparison gave 1.000, 0.137 and 1.000, with perfect clean recognition. Exact shared-prefix recurrence with fixed weights follows from deterministic inference.

**Panel (c).** The [independent schedule confirmation](revision/TUNING_SYNTHESIS.md) uses [five paired length-20 streams](revision/tuning_results/runs.json.gz). Session zero follows six epochs on eight labels. Each session adds two labels without replay, with new root branches at sessions 1, 4, 7 and 10. Stop once both current labels are uniquely correct or after 48 epochs. The readout rate remains 0.4. At each session measure unique-correct accuracy across all seen labels (28 at the end). A tie counts as an error here. Panels (a) and (b) use independent additions and first-maximum decoding.

The original 0.003 rate, constant 0.0001 rate, decreasing 0.0001/session rate and frozen random core end at 39.3%, 62.9%, 90.7% and 100% clean recognition. The two low-rate conditions share their initial weights after training at 0.0001. Their paired difference is 27.9 percentage points (95% t interval 19.9–35.8). Under the decreasing schedule, final old-label recognition is 90.0%, current acquisition 100% and old-path overlap 94.2%. At 20% neuron replacement, that schedule and the frozen control both give 18.4% recognition. Figure 4 uses a different task and rate.

**Separate fixed-exposure diagnostic, outside panel (c).** A separate [stream study](revision/studies.py) from [the stored runs](revision/results/runs.json.gz) starts with eight length-20 sequences. Each session introduces two labels for 12 shuffled epochs without replay, including new root branches in sessions 1, 4, 7 and 10. The input codes are reserved in advance. The old cohort grows from 8 to 26 sequences. Accuracy weights labels equally. Overlap weights aligned positions equally, comparing each old trajectory with its first post-training record. Later cohorts can raise that average even if the original eight are forgotten.

At session ten, both models recognized the two new labels perfectly. Old-label accuracy was 37.7 ± 4.2% with plasticity and 97.7 ± 2.1% with a frozen random core. Original-eight accuracy was 0% and 92.5%, respectively. Old-path overlap was 39.7 ± 0.7% and 100%. The schedules differ between (a) and this diagnostic, so their difference cannot be attributed solely to the number of sessions.

## 4 · Corrupted input populations

[robustness.pdf](figures/robustness.pdf) includes the [archived frozen control](artifacts/reference/2026-09-21-four-area-results.md). Shading denotes one reported SD. Three curves measure recognition. The fourth measures State overlap. With 20% random replacement, trained and frozen recognition were 88.3% and 32.9%. The separate whole-phoneme edit study favours edit-distance decoding. See [the study results](revision/SYNTHESIS.md) for those distinct perturbations.

## 5 · History-dependent State populations and Output associations

[phoneme_example.pdf](figures/phoneme_example.pdf) compares the same six histories within each of five networks before and after the eight-word extension block. Both panels show mean normalised overlap across five networks. Each column represents the entire phoneme history ending at that step. Each State row uses the corresponding post-extension population as its reference in both panels. The last two rows use fixed Output target codes. We divide each intersection by 30 within a network before averaging across networks.

Panel (a)'s State diagonal measures preservation. Its mean is 0.90 for the four shared steps and 0.35 for the two suffix steps. Panel (b)'s State diagonal is 1 by construction. Terminal campus Output overlap rises from 0 to 0.91, with correct recognition in all five networks.

See the [audit](revision/CAMPUS_AUDIT.md) for controls, the training boundary and the [stored memberships](revision/results/campus_audit/).

The earlier single-word example is preserved in [the original capture](revision/results/campus_populations.npz). It tested only seed 41100 and added campus alone. The new figure uses a separate five-network rerun. Keep the original batch recognition percentages and new probe measurements explicitly distinguished.
