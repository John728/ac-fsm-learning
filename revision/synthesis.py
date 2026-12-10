"""Generate numerical results prose and reviewer implications from measured runs."""

import json
from pathlib import Path

from revision.report import load, stats, summarize

ROOT = Path(__file__).resolve().parents[1]


def pm(s, scale=100, digits=None):
    digits = (3 if scale == 1 else 1) if digits is None else digits
    return f"{s['mean'] * scale:.{digits}f} ± {s['sd'] * scale:.{digits}f}"


def single(rows, **keys):
    return next(r for r in rows if all(r[k] == v for k, v in keys.items()))


def make():
    data = load()
    s = summarize(data)
    counts = s["completed_runs"]
    expected = {"capacity": 120, "continual": 40, "lexical": 10, "reuse": 5}
    if counts != expected:
        raise RuntimeError(f"Campaign incomplete: {counts}, expected {expected}")
    cap = single(s["capacity"], q=64, alphabet=8, ns=2000, beta=0.003)
    big = single(s["capacity"], q=64, alphabet=8, ns=8000, beta=0.003)
    medium = single(s["capacity"], q=64, alphabet=8, ns=4000, beta=0.003)
    small = single(s["capacity"], q=8, alphabet=8, ns=2000, beta=0.003)
    binary = single(s["capacity"], q=32, alphabet=2, ns=2000, beta=0.003)
    diverse = single(s["capacity"], q=32, alphabet=16, ns=2000, beta=0.003)
    noise = single(s["noise"], beta=0.003, rho=0.2, mode="random")
    frozen = single(s["noise"], beta=0.0, rho=0.2, mode="random")
    noise40 = single(s["noise"], beta=0.003, rho=0.4, mode="random")
    erased40 = single(s["noise"], beta=0.003, rho=0.4, mode="erasure")
    exposure6 = single(s["exposure"], length=6)
    exposure20 = single(s["exposure"], length=20)
    cl6 = single(s["continual"], length=6, control="learned")
    cl20 = single(s["continual"], length=20, control="learned")
    stop6 = single(s["continual"], length=6, control="acquisition_stopped")
    stop20 = single(s["continual"], length=20, control="acquisition_stopped")
    random6 = single(s["continual"], length=6, control="random")
    freeze6 = single(s["continual"], length=6, control="consolidated")
    lex = single(s["lexical"], beta=0.003, protocol="successive_unfrozen")
    gate = single(s["lexical"], beta=0.003, protocol="successive_gated")
    size_pair = single(s["capacity_size_pairs"], state_neurons=8000)[
        "unique_correct_change"
    ]
    # Paired corruption difference: same removed intended neurons and paired network instances.
    paired = []
    for r in data["lexical"]:
        if r["configuration"]["beta"] == 0.003:
            a = next(
                x for x in r["noise"] if x["rho"] == 0.4 and x["mode"] == "random"
            )["correct"]
            b = next(
                x for x in r["noise"] if x["rho"] == 0.4 and x["mode"] == "mixture"
            )["correct"]
            paired.append(a - b)
    difference = stats(paired)
    example = json.loads((ROOT / "revision/results/campus_example.json").read_text())
    suffix_records = [
        word
        for run in data["lexical"]
        if run["configuration"]["beta"] == 0.003
        for session in run["extensions"]["successive_unfrozen"]["sessions"]
        for word in session["words"]
    ]
    assert all(word["suffix_prepost"] == 1 for word in suffix_records)
    suffix_positions = sum(word["suffix_length"] for word in suffix_records)
    lines = [
        "# Synthesis for the rewritten paper",
        "",
        f"Completed **{sum(counts.values())} simulations**: 120 capacity runs, 30 fixed-budget successive-learning runs, 10 exposure follow-ups, 10 lexical runs and five paired transfer studies. Every main condition uses five paired graph/network instances. Reported ± values are sample SD across instances; noise draws are averaged within instance.",
        "",
        "## What the results establish",
        "",
        f"**State separation and State stability are distinct.** At Q=64 and N_S=2000, learned State readout is {pm(cap['accuracy'])}% and unique-correct readout is {pm(cap['strict'])}%, despite same-state overlap {pm(cap['same'], 1)}. At Q=8, State readout is {pm(small['accuracy'])}%. This directly answers the concern that stable populations can still collide.",
        "",
        f"**State size alone is not a demonstrated capacity remedy.** At Q=64, State areas of 2000, 4000 and 8000 neurons give unique-correct readout of {pm(cap['strict'])}%, {pm(medium['strict'])}% and {pm(big['strict'])}%, respectively. Transition readout at the same endpoints is {pm(cap['transition_strict'])}% and {pm(big['transition_strict'])}%. The untrained frozen core remains a necessary comparator; readability alone is not evidence of learning a representation. At Q=32/N_S=2000, changing the alphabet from 2 to16 changes unique-correct readout from {pm(binary['strict'])}% to {pm(diverse['strict'])}%. The paired 8000-minus-2000 unique-correct difference is {size_pair['mean'] * 100:.1f}pp, with a 95% t-interval halfwidth of {size_pair['ci95_halfwidth'] * 100:.1f}pp across five pairs. These are finite-size results under fixed k and probabilities, not a universal optimal trade-off. Incoming graph statistics change with area size, and total symbol exposure is not equalized across Q. Do not attribute every readability failure to an insufficient number of State neurons.",
        "",
        f"**Sustained acquisition does not guarantee sustained retention.** After ten fully plastic learning sessions, final old-sequence recognition is {pm(cl6['final_old'])}% for base length6 and {pm(cl20['final_old'])}% for base length20. New-sequence acquisition is {pm(cl6['final_new'])}% and {pm(cl20['final_new'])}%, respectively. Old-trajectory overlap is {pm(cl6['original_preservation'], 1)} and {pm(cl20['original_preservation'], 1)}. Original-base recognition falls from {pm(cl6['base'])}% to {pm(cl6['final_base'])}% for length6, and from {pm(cl20['base'])}% to {pm(cl20['final_base'])}% for length20. The pooled old set also contains recently introduced labels; it must not substitute for base-cohort retention. The model can acquire additions while changing representations used by earlier sequences.",
        "",
        f"**Controls distinguish core interference from output recognition.** In the length6 condition, the literal random core retains {pm(random6['final_old'])}% old recognition; freezing the learned core after base training retains {pm(freeze6['final_old'])}%. The latter retains only {pm(freeze6['final_base'])}% of the original base labels, despite preserving core populations exactly. It can therefore lose output recognition without changing its State populations. Retention therefore cannot be diagnosed from State overlap alone.",
        "",
        f"**Acquisition-based stopping is a bounded exposure diagnostic.** Stopping on strict acquisition changes final old recognition to {pm(stop6['final_old'])}% (length6) and {pm(stop20['final_old'])}% (length20). Original-base recognition is {pm(stop6['final_base'])}% and {pm(stop20['final_base'])}%, while the mean exposure used is {pm(exposure6['mean_epochs'], 1, 2)} and {pm(exposure20['mean_epochs'], 1, 2)} epochs per session. The pooled old-label scores and base-cohort scores consequently support different conclusions: original-base preservation improves markedly, but full-stream retention remains limited. In the four confirmation streams excluding the motivating seed, paired base-recognition gains are {pm(exposure6['confirmation_base_gain'])}pp and {pm(exposure20['confirmation_base_gain'])}pp. The criterion never uses old-label retention. All outcomes are retained; this is an exposure result, not a new consolidation mechanism.",
        "",
        f"**The phoneme experiment now has successive sessions.** Initial base recognition is {pm(lex['base'])}%. After eight successive fully plastic word additions, base-word retention is {pm(lex['retention'])}% and old-trajectory preservation is {pm(lex['preservation'], 1)}. Recognition of all eight extension words after the complete stream is {pm(lex['all_extension_recognition'])}%. The explicitly oracle-gated control retains {pm(gate['retention'])}% base recognition. These protocols must be identified separately in the text and caption.",
        "",
        f"**New terminal associations are distinct from new State membership.** Across all {len(suffix_records)} fully plastic word additions in the five phoneme networks, all {suffix_positions} measured novel-suffix positions retained identical clean State membership before/after teaching. The new terminal labels were learned over already evocable trajectories. This does not mean that weights were unchanged, or that plasticity has no robustness effect; it means this experiment does not demonstrate recruitment of previously absent suffix populations.",
        "",
        f"**Core learning contributes to population-code robustness.** At20% random-neuron replacement, learned recognition is {pm(noise['accuracy'])}% versus {pm(frozen['accuracy'])}% for the frozen random core. At40% replacement, learned recognition is {pm(noise40['accuracy'])}%. This is the strongest direct control for a benefit of recurrent plasticity in this study.",
        "",
        f"**Random and competing corruption are compared with paired intended-input loss.** At40% corruption the paired random-minus-competing recognition difference is {difference['mean'] * 100:.2f} percentage points; the95% t-interval halfwidth across five networks is {difference['ci95_halfwidth'] * 100:.2f}pp. At the same removal fraction, erasure-only recognition is {pm(erased40['accuracy'])}%. Intended-input loss matters, but replacement also introduces distractor activity; the erasure result prevents attributing all degradation to removal alone. Similar random/competing recognition at modest corruption does not imply equivalence at every level or identify a unique attractor mechanism.",
        "",
        "## Whole-phoneme errors",
        "",
        "| Edit | Learned neuronal (%) | Edit-distance lexicon (%) | Channel ambiguity ceiling (%) |",
        "|---|---:|---:|---:|",
    ]
    for kind in ("deletion", "substitution", "insertion"):
        r = single(s["edits"], beta=0.003, kind=kind)
        lines.append(
            f"| {kind.capitalize()} | {pm(r['neural'])} | {100 * r['trie']['mean']:.1f} | {100 * r['ceiling']['mean']:.1f} |"
        )
    lines += [
        "",
        "These are exact single-edit enumerations under a declared operation distribution, macro-averaged over words. Both decoders use expected correctness under uniform tie breaking. A symbolic advantage should be reported as such. Population-code robustness and recognition after symbol edits are different capabilities; dictionary-phoneme results do not establish acoustic speech recognition.",
        "",
        "## Functional reuse",
        "",
    ]
    for name in ("established", "unfamiliar"):
        r = s["reuse"][name]
        lines.append(
            f"- {name.capitalize()} prefix: first clean acquisition {pm(r['first_clean_acquisition_censored17'], 1, 1)} presentations; final20%-corrupted recognition {pm(r['noisy_epoch16'])}%; final old recognition {pm(r['old_retention'])}%."
        )
    d = s["reuse"]["paired_final_noisy_advantage"]
    lines += [
        "",
        f"The paired final noisy-recognition advantage of an established prefix is {d['mean'] * 100:.2f}pp, with both endpoints at ceiling. The zero sample variance does not provide an informative equivalence bound. The complete acquisition curves remain visible. A ceiling at the final endpoint or a small five-pair difference is insufficient evidence for a general transfer advantage. Structural reuse and demonstrably faster learning must be stated separately.",
        "",
        "## Recorded population example",
        "",
        f"In the seed41100 camp-to-campus illustration, campus recognition after20 presentations is {100 * example['campus']['accuracy']:.1f}%. Old-word recognition remains {100 * example['old_before']['accuracy']:.1f}% before and {100 * example['old_after']['accuracy']:.1f}% afterwards. All four prefix populations and both suffix populations have identical clean membership before/after learning. Thus, this example demonstrates a new terminal association over an already evocable trajectory; it does not demonstrate creation of previously absent suffix populations. The heatmap shows the actual nonzero pre-learning responses. Unchanged membership does not imply unchanged weights.",
        "",
        "## Does this make the paper stronger?",
        "",
        "The evidence is stronger because it directly tests the reviewer-requested size intervention, successive learning, multiple phoneme additions, and a meaningful symbolic baseline with matched perturbations. The model remains the same. However, stronger evidence does not mean every original interpretation survives. The manuscript should claim readable and directly measurable prefix-history representations, a measured benefit under population-code corruption, an exposure-dependent preservation result, and the observed retention/reuse limits. A frozen deterministic recurrent graph can already provide readable clean histories; the plasticity benefit is established by robustness controls rather than clean readability alone. It should not promise indefinite replay-free retention, minimal automaton recovery, newly created suffix populations merely from previously unlabelled rows, or an advantage over symbolic edit-distance recognition without supporting results.",
        "",
        "The most defensible scientific story is the measured relationship between stability, separation, robustness and interference in an inspectable neuronal representation. A result showing deterioration after repeated additions is essential to evaluating that story, not a reason to modify AC or omit the run.",
        "",
        "## Recommended manuscript use",
        "",
        "- Main capacity figure: 01_capacity; directly addresses R3.2/R4.6 and separates stability from uniqueness.",
        "- Main continual evidence: 02_successive_learning together with 07_exposure_followup. Exposure materially changes base-cohort retention, so retain both protocols in the narrative. Report base and pooled-old results separately.",
        "- Main phoneme/reuse figure: 03_phoneme_extensions; report all eight words and exact prefix counts.",
        "- Robustness figure: 04_population_robustness, with 05_whole_phoneme_errors as a compact additional panel or separate short figure.",
        "- Functional-reuse figure06 is supporting evidence unless the complete paired curves justify a clear acquisition claim.",
        "- Tighten the title/abstract around learned prefix-history representations, observable structural reuse and bounded continual acquisition. Explain that equivalent states are not explicitly merged.",
        "- Give Input/Output population construction, label decision and ties, update order, normalization, graph generation and train/reference/evaluation separation once in Methods. Output has no feedback; terminal supervision does not specify the intermediate trajectory.",
        "- Use one continual-learning metric reference (GEM/RWalk), the closest assembly sequence work, and narrowly relevant population-separation context. Discuss Cheng/Yang proportionately rather than adding unrelated algorithms or analyses.",
        "",
        "## Manuscript-ready numerical results paragraphs",
        "",
        f"Across five paired graph/network instances, direct State readout at Q=64 was {pm(cap['accuracy'])}% for a2000-neuron State area. Consecutive-epoch same-state overlap remained {pm(cap['same'], 1)}, demonstrating that temporal stability did not ensure distinct state identities. Increasing only the State area to8000 neurons changed unique-correct readout from {pm(cap['strict'])}% to {pm(big['strict'])}% under the tested configuration.",
        "",
        f"In a ten-session continual sequence-learning experiment without replay, the fully plastic model acquired the final additions with {pm(cl6['final_new'])}% recognition for base length6, while recognition of earlier sequences was {pm(cl6['final_old'])}%. The corresponding overlap with the old-sequence trajectories at introduction was {pm(cl6['original_preservation'], 1)}. Stopping each new session on strict acquisition instead of providing12 epochs raised final original-base recognition from {pm(cl6['final_base'])}% to {pm(stop6['final_base'])}%, while pooled old-label recognition remained {pm(stop6['final_old'])}%. These results distinguish successful acquisition from behavioural and structural preservation during successive learning.",
        "",
        f"Under20% input-neuron replacement, recognition was {pm(noise['accuracy'])}% for the learned core and {pm(frozen['accuracy'])}% for its frozen random control. The separate whole-phoneme edit evaluation compared the same observed strings with an edit-distance lexicon decoder, distinguishing resilience of a distributed symbol code from tolerance of sequence-level symbol errors.",
        "",
        "All numeric prose is generated from revision/results. Interpret the tables jointly; no accuracy guarantee, statistical independence of words/noise trials, biological validation or novel AC mechanism is asserted.",
    ]
    text = (
        "\n".join(lines)
        .replace("At20%", "At 20%")
        .replace("At40%", "At 40%")
        .replace("the95%", "the 95%")
        .replace("to16", "to 16")
        .replace("length6", "length 6")
        .replace("length20", "length 20")
        .replace("final20%", "final 20%")
        .replace("a2000", "a 2000")
        .replace("to8000", "to 8000")
        .replace("Under20%", "Under 20%")
        .replace("providing12", "providing 12")
        .replace("after20", "after 20")
        .replace("seed41100", "seed 41100")
    )
    (ROOT / "revision/SYNTHESIS.md").write_text(text + "\n")
    print("Wrote measured synthesis")


if __name__ == "__main__":
    make()
