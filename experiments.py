"""Executable reconstructions of the submission protocols.

Graph generation, seed schedules and some evaluation details were not retained.
Fresh runs are therefore new measurements; they must not overwrite published
summaries or be described as exact recovery of the original experiments.
"""

from dataclasses import replace

import numpy as np

from model import (
    DEFAULT_PARAMETERS,
    build_network,
    evaluate,
    prefixes,
    present,
    shared_prefix_length,
    state_readability,
    train_epochs,
    weight_hash,
)


def capacity_run(
    q, alphabet, topology_seed, network_seed, parameters=DEFAULT_PARAMETERS, epochs=25
):
    # Random binary tree: topology is invariant to alphabet, including Sigma=2.
    # q includes the empty root, which is excluded from population decoding.
    rng = np.random.default_rng(topology_seed)
    paths = [()]
    children = [[] for _ in range(q)]
    for i in range(1, q):
        available = [j for j in range(i) if len(children[j]) < 2]
        parent = int(rng.choice(available))
        children[parent].append(i)
        paths.append(paths[parent] + (len(children[parent]) - 1,))
    label_rng = np.random.default_rng(topology_seed + 10000)
    labelled = [()]
    edge_symbols = {
        i: label_rng.choice(alphabet, len(c), replace=False)
        for i, c in enumerate(children)
    }
    for i in range(1, q):
        parent = next(j for j in range(i) if i in children[j])
        labelled.append(
            labelled[parent] + (int(edge_symbols[parent][children[parent].index(i)]),)
        )
    seqs = {i: labelled[i] for i in range(1, q) if not children[i]}
    net, symbols, outputs = build_network(
        network_seed, list(range(alphabet)), list(seqs), parameters
    )
    train_epochs(net, symbols, outputs, seqs, epochs - 1, network_seed + 1000)

    def probe():
        return np.asarray(
            [present(net, symbols, outputs, s)[1][-1] for s in labelled[1:]]
        )

    before = weight_hash(net)
    references = probe()
    assert before == weight_hash(net)
    train_epochs(net, symbols, outputs, seqs, 1, network_seed + 2000)
    queries = probe()
    result = state_readability(queries, references, parameters.n, parameters.k)
    result.update(
        terminal=evaluate(net, symbols, outputs, seqs)["accuracy"],
        q=q,
        alphabet=alphabet,
        topology_seed=topology_seed,
        network_seed=network_seed,
    )
    return result


def capacity_sweep(
    parameters, q_values, alphabets, topology_seeds, network_seeds, epochs=25
):
    rows = []
    for q, a in dict.fromkeys(
        [(q, 8) for q in q_values] + [(32, a) for a in alphabets]
    ):
        for ts in topology_seeds:
            for ns in network_seeds:
                print(
                    f"capacity Q={q} alphabet={a} topology={ts} network={ns}",
                    flush=True,
                )
                rows.append(capacity_run(q, a, ts, ns, parameters, epochs))
    return rows


def continual_run(
    seed,
    ratios,
    parameters=DEFAULT_PARAMETERS,
    length=20,
    base_count=8,
    alphabet=12,
    base_epochs=6,
    max_extension_epochs=12,
    gated=False,
):
    rng = np.random.default_rng(seed + 3000)
    base = {
        i: tuple(rng.integers(alphabet, size=length).tolist())
        for i in range(base_count)
    }
    if len(set(base.values())) != base_count:
        raise ValueError("Generated duplicate base sequences")
    extension = base_count
    net, symbols, outputs = build_network(
        seed, list(range(alphabet)), list(range(base_count + 1)), parameters
    )
    train_epochs(net, symbols, outputs, base, base_epochs, seed + 1000)
    checkpoint = net.snapshot()
    old = evaluate(net, symbols, outputs, base)["trajectories"][0]
    rows = []
    for ratio in ratios:
        net.restore(checkpoint)
        m = round(ratio * length)
        suffix = rng.integers(alphabet, size=length - m).tolist()
        # Enforce exactly m shared symbols with the selected base trajectory.
        suffix[0] = (base[0][m] + int(rng.integers(1, alphabet))) % alphabet
        sequence = base[0][:m] + tuple(suffix)
        for epoch in range(1, max_extension_epochs + 1):
            present(net, symbols, outputs, sequence, extension, True, m if gated else 0)
            if present(net, symbols, outputs, sequence)[0] == extension:
                break
        pred, new, _ = present(net, symbols, outputs, sequence)
        overlap = np.asarray(
            [len(np.intersect1d(a, b)) / parameters.k for a, b in zip(old, new)]
        )
        rows.append(
            {
                "seed": seed,
                "ratio": ratio,
                "gated": gated,
                "epochs": epoch,
                "retention": evaluate(net, symbols, outputs, base)["accuracy"],
                "acquisition": float(pred == extension),
                "reuse": float(overlap.mean()),
                "prefix_reuse": float(overlap[:m].mean()) if m else None,
            }
        )
    return rows


def phoneme_run(
    lexicon,
    seed,
    parameters=DEFAULT_PARAMETERS,
    base_epochs=25,
    extension_epochs=20,
    rho_levels=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
    noise_trials=5,
    gated=True,
):
    base = {w: tuple(lexicon["pronunciations"][w]) for w in lexicon["base_words"]}
    ext = {w: tuple(lexicon["pronunciations"][w]) for w in lexicon["extension_words"]}
    all_sequences = base | ext
    alphabet = sorted({s for seq in all_sequences.values() for s in seq})
    net, symbols, outputs = build_network(
        seed, alphabet, list(all_sequences), parameters
    )
    train_epochs(net, symbols, outputs, base, base_epochs, seed + 1000)
    base_outputs = {w: outputs[w] for w in base}
    pre = evaluate(net, symbols, base_outputs, base)
    campus_pre = present(net, symbols, outputs, all_sequences["campus"])[1]
    clean = pre["trajectories"]
    noise = []
    before = weight_hash(net)
    for mode in ("random", "mixture"):
        for rho in rho_levels:
            rng = np.random.default_rng(seed + 9000 + round(rho * 100))
            accuracies = []
            overlaps = []
            ties = 0
            for _ in range(noise_trials):
                result = evaluate(
                    net,
                    symbols,
                    base_outputs,
                    base,
                    rho=rho,
                    rng=rng,
                    mixture=mode == "mixture",
                )
                accuracies.append(result["accuracy"])
                ties += result["ties"]
                for w, trajectory in result["trajectories"].items():
                    overlaps.extend(
                        len(np.intersect1d(a, b)) / parameters.k
                        for a, b in zip(trajectory, clean[w])
                    )
            noise.append(
                {
                    "mode": mode,
                    "rho": rho,
                    "accuracy": float(np.mean(accuracies)),
                    "state_overlap": float(np.mean(overlaps)),
                    "ties": ties,
                }
            )
    assert before == weight_hash(net), "Frozen probes changed weights"
    known = set(prefixes(base))
    gates = (
        {w: shared_prefix_length(s, known) for w, s in ext.items()} if gated else None
    )
    train_epochs(net, symbols, outputs, ext, extension_epochs, seed + 2000, gates)
    post = evaluate(net, symbols, outputs, base)
    acquired = evaluate(net, symbols, outputs, ext)
    campus_post = present(net, symbols, outputs, all_sequences["campus"])[1]
    # Membership is measured directly, rather than inferred from readout.
    preservation = {
        w: float(
            np.mean(
                [
                    len(np.intersect1d(a, b)) / parameters.k
                    for a, b in zip(clean[w], post["trajectories"][w])
                ]
            )
        )
        for w in base
    }
    return {
        "seed": seed,
        "beta": parameters.beta,
        "gated": gated,
        "base": pre["accuracy"],
        "retention": post["accuracy"],
        "acquisition": acquired["accuracy"],
        "preservation": preservation,
        "noise": noise,
        "frozen_probes_preserved_weights": True,
        "campus_pre": campus_pre.tolist(),
        "campus_post": campus_post.tolist(),
    }


def phoneme_with_control(lexicon, seed, parameters=DEFAULT_PARAMETERS, **options):
    return {
        "learned": phoneme_run(lexicon, seed, parameters, **options),
        "frozen": phoneme_run(lexicon, seed, replace(parameters, beta=0), **options),
    }
