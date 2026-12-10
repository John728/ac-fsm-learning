# Scalable Emergence and Readability of Finite-State Representations

**Document Date:** 2026-09-22  
**Subject:** Empirical evaluation of Experiment 1: Scalable emergence, stability, and direct readability of internal State populations across random prefix-tree automata without intermediate supervision.  
**Network Configuration:** Physically 4-area assembly network ($I, A, S, W$, $N = 2,000, k = 30$, core $\beta_{\mathrm{state}} = 0.003$, readout $\beta_W = 0.40$).  
**Evaluation Protocol:** Clean inputs only (no input perturbation, symbol mixtures, or acoustic noise). Non-tautological consecutive-epoch readout (evaluating epoch 25 queries against epoch 24 reference assemblies).

---

## 1. Experimental Objective & Scientific Hypothesis

> **Central Question:** As the number of states and input symbols increases, does the un-supervised four-area Assembly Calculus network continue to form stable, separable State assemblies that correspond to the latent states of the generating finite-state structure, while maintaining correct terminal behaviour?

### Key Architectural Premise
The recurrent core ($A, S$) receives **zero external clamping** at intermediate sequence positions and receives **no error signal from the terminal Output label** ($W$ does not project back into $A$ or $S$). Intermediate ground-truth state identities are retained solely by the test harness for evaluation and are never supplied to the network.

To eliminate circularity or tautological classification, we evaluate **consecutive late-training checkpoints**:
* At the end of **epoch 24**, reference neuronal assemblies $P_q = S_q^{(24)}$ are recorded for all non-root states.
* An additional full epoch of learning (epoch 25) is performed, during which synaptic weights continue to update normally under shuffled sequence presentation.
* At the end of **epoch 25**, queries $S_q^{(25)}$ are recorded and decoded strictly via maximal neuronal overlap against the epoch-24 reference assemblies $\{P_{q'}\}$.

This tests **state emergence, temporal stability, and direct readability** without introducing artificial corruption.

---

## 2. Experimental Construction & Sweeps

### 2.1 Topology: Strict Rooted Prefix Trees
Finite-state structures are generated as strict rooted prefix trees:
* One initial state $q_0$;
* Every non-root state has exactly one parent (no convergent transitions);
* Branching and shared prefixes are permitted;
* Each state corresponds to one unique sequence history.

### 2.2 Complexity Sweeps
1. **Sweep A (State-Count Scaling):** Fixed alphabet size $|\Sigma| = 8$; state count varied across $|Q| \in \{8, 16, 32, 48, 64\}$.
2. **Sweep B (Alphabet-Size Scaling):** Fixed state count $|Q| = 32$; alphabet size varied across $|\Sigma| \in \{2, 4, 8, 16\}$. Topologies are matched across alphabet conditions and edges relabeled using distinct symbol sets, isolating alphabet diversity from graph structure.

### 2.3 Replication Scale
* **5 independent FSM topologies** per condition.
* **3 independent AC network initialisation seeds** per topology.
* **15 runs per condition** across 8 unique parameter settings (**120 total runs**, completed in 44.2 minutes across 14 parallel workers).

---

## 3. Publication Figures

![Scalable Emergence and Readability of Finite-State Representations](assets/clean_prefix_fsm_scaling.png)
*Figure 1: Scalable emergence and readability of internal State populations across 120 independent runs. (a) State readout accuracy $A_{\mathrm{state}}$ (blue solid) and terminal output accuracy $A_W$ (green dashed) as finite-state complexity scales from $|Q|=8$ to $|Q|=64$ ($|\Sigma|=8$), plotted against the uniform chance baseline (black dashed). (b) Pure accuracy scaling across sensory alphabet diversity $|\Sigma| \in \{2, 4, 8, 16\}$ on matched $|Q|=32$ topologies, showing direct state readout $A_{\mathrm{state}}$ (blue) and terminal output $A_W$ (green). (c) Underlying attractor geometry and separation margin $M_{\mathrm{state}} = O_{\mathrm{same}} - O_{\mathrm{near}}$ (orange), within-state self-stability $O_{\mathrm{same}}$ (cyan), and nearest-competitor cross-talk $O_{\mathrm{near}}$ (red dotted) vs. $|Q|$ ($|\Sigma|=8$). Error bars denote $\pm 1$ standard deviation across 15 independent runs per condition.*

[Vector PDF](assets/clean_prefix_fsm_scaling.pdf)

---

## 4. Quantitative Results

### 4.1 Sweep A: Scaling with Number of States ($|\Sigma| = 8$)

| Metric | $|Q| = 8$ | $|Q| = 16$ | $|Q| = 32$ | $|Q| = 48$ | $|Q| = 64$ |
|---|:---:|:---:|:---:|:---:|:---:|
| **Random Chance Baseline** | $14.3\%$ | $6.7\%$ | $3.2\%$ | $2.1\%$ | $1.6\%$ |
| **State Readout Accuracy ($A_{\mathrm{state}}$)** | **$100.0\% \pm 0.0\%$** | **$98.7\% \pm 3.7\%$** | **$77.0\% \pm 10.4\%$** | **$72.3\% \pm 11.2\%$** | **$57.5\% \pm 11.2\%$** |
| *Ratio over Chance Baseline* | *$7.0\times$* | *$14.8\times$* | *$23.9\times$* | *$34.0\times$* | **$36.2\times$** |
| Between-FSM Std ($\sigma_{\mathrm{FSM}}$) | $\pm 0.0\%$ | $\pm 3.0\%$ | $\pm 9.4\%$ | $\pm 11.6\%$ | $\pm 11.2\%$ |
| **Self-Stability ($O_{\mathrm{same}}$)** | **$1.000 \pm 0.000$** | **$0.966 \pm 0.038$** | **$0.932 \pm 0.045$** | **$0.908 \pm 0.044$** | **$0.964 \pm 0.019$** |
| **Nearest Competitor ($O_{\mathrm{near}}$)** | $0.131 \pm 0.045$ | $0.225 \pm 0.046$ | $0.680 \pm 0.040$ | $0.719 \pm 0.097$ | $0.873 \pm 0.068$ |
| **Separation Margin ($M_{\mathrm{state}}$)** | **$+0.869 \pm 0.045$** | **$+0.741 \pm 0.072$** | **$+0.251 \pm 0.057$** | **$+0.189 \pm 0.077$** | **$+0.091 \pm 0.053$** |
| **Unique Assemblies ($R_{\mathrm{unique}}$)** | **$100.0\% \pm 0.0\%$** | **$100.0\% \pm 0.0\%$** | $81.7\% \pm 9.3\%$ | $78.4\% \pm 9.0\%$ | $63.1\% \pm 11.5\%$ |
| **Terminal Output Accuracy ($A_W$)** | **$100.0\% \pm 0.0\%$** | **$100.0\% \pm 0.0\%$** | **$88.4\% \pm 10.5\%$** | **$74.3\% \pm 9.0\%$** | **$66.7\% \pm 9.7\%$** |

*All statistics report sample mean $\pm$ standard deviation across 15 independent runs (5 FSM topologies $\times$ 3 network seeds) per state count.*

---

### 4.2 Sweep B: Scaling with Alphabet Size ($|Q| = 32$, Matched Topologies)

| Metric | $|\Sigma| = 2$ | $|\Sigma| = 4$ | $|\Sigma| = 8$ | $|\Sigma| = 16$ |
|---|:---:|:---:|:---:|:---:|
| **Random Chance Baseline** | $3.2\%$ | $3.2\%$ | $3.2\%$ | $3.2\%$ |
| **State Readout Accuracy ($A_{\mathrm{state}}$)** | $28.4\% \pm 5.9\%$ | $68.0\% \pm 14.5\%$ | $77.0\% \pm 10.4\%$ | **$91.0\% \pm 7.0\%$** |
| *Ratio over Chance Baseline* | *$8.8\times$* | *$21.1\times$* | *$23.9\times$* | **$28.2\times$** |
| Between-FSM Std ($\sigma_{\mathrm{FSM}}$) | $\pm 4.5\%$ | $\pm 14.9\%$ | $\pm 9.4\%$ | $\pm 2.7\%$ |
| **Self-Stability ($O_{\mathrm{same}}$)** | **$0.995 \pm 0.005$** | **$0.954 \pm 0.025$** | **$0.932 \pm 0.045$** | **$0.929 \pm 0.060$** |
| **Nearest Competitor ($O_{\mathrm{near}}$)** | $0.990 \pm 0.005$ | $0.832 \pm 0.047$ | $0.680 \pm 0.040$ | $0.463 \pm 0.050$ |
| **Separation Margin ($M_{\mathrm{state}}$)** | $+0.005 \pm 0.003$ | $+0.122 \pm 0.054$ | $+0.251 \pm 0.057$ | **$+0.466 \pm 0.089$** |
| **Unique Assemblies ($R_{\mathrm{unique}}$)** | $30.8\% \pm 6.7\%$ | $76.6\% \pm 17.0\%$ | $81.7\% \pm 9.3\%$ | **$95.5\% \pm 3.8\%$** |
| **Terminal Output Accuracy ($A_W$)** | $31.1\% \pm 7.7\%$ | $66.9\% \pm 15.0\%$ | $88.4\% \pm 10.5\%$ | **$98.2\% \pm 4.7\%$** |

*All statistics report sample mean $\pm$ standard deviation across 15 independent runs (5 matched FSM topologies $\times$ 3 network seeds) per alphabet size.*

---

## 5. Key Empirical Findings

### 5.1 High Self-Stability Across Continuing Plasticity
Across all conditions, the learned state representations exhibit remarkable temporal stability across consecutive training epochs:
* $O_{\mathrm{same}}$ exceeds **$0.90$** in every single condition (and is $>0.96$ at $|Q|=64$).
* Between epoch 24 and epoch 25, despite the presentation of 15–30 sequences in independently shuffled order with active Hebbian plasticity and homeostatic normalization, **27 to 30 of the 30 active neurons** in each state assembly are preserved.
* This proves that the assemblies do not drift or turn over chaotically; they form locked, self-stabilizing attractor basins.

### 5.2 Direct State Readout Scales Over $36\times$ Chance
* For $|Q|=8$ and $|Q|=16$, direct overlap readout is essentially perfect: **$100.0\%$** and **$98.7\%$**, with massive positive margins ($+0.869$ and $+0.741$).
* As the tree scales up to $|Q|=64$ non-root states, the chance baseline falls to $1.6\%$. Direct neuronal readout remains at **$57.5\% \pm 11.2\%$**—over **$36$ times chance**.
* Even when state assemblies crowd the 2,000-neuron area and nearest-competitor overlap rises ($O_{\mathrm{near}} = 0.873$), the matching state still retains a positive margin ($M_{\mathrm{state}} = +0.091$), preserving correct maximum-overlap identification in the majority of states.

### 5.3 Alphabet Diversity Drastically Expands Readability
Sweep B reveals the primary driver of assembly separation in recurrent networks:
* When $|\Sigma| = 2$, each step presents only one of two input assemblies. Sequences with identical suffixes (e.g., branches terminating with the same symbol) experience representational collisions ($O_{\mathrm{near}} \approx 0.990$), limiting $A_{\mathrm{state}}$ to $28.4\%$ and $R_{\mathrm{unique}}$ to $30.8\%$.
* As alphabet diversity expands from $|\Sigma|=2 \to 4 \to 8 \to 16$ across **identical graph topologies**, competitor overlap plunges from **$0.990 \to 0.463$**.
* Consequently, separation margin surges by two orders of magnitude from **$+0.005$ to $+0.466$**, driving direct state readout to **$91.0\% \pm 7.0\%$** and terminal output accuracy to **$98.2\% \pm 4.7\%$**.
* Diverse sensory tokens provide the orthogonal driving force required to project branching sequence histories into distinct subspaces of the recurrent state area.

---

## 6. Scientific Interpretation & Scope

These findings confirm the core theoretical claim of the Assembly Calculus state-machine model:

1. **Autonomous Prefix-State Formation:** Without intermediate supervisory feedback, forward-only Hebbian plasticity between $I$, $A$, and $S$ binds input tokens to recurrent state context, carving distinct, readable assemblies for unique sequence histories.
2. **Direct Population Readability:** State identity does not require training auxiliary linear classifiers, clustering algorithms, or multi-layer perceptrons. The active neuronal population itself directly identifies the machine state via native intersection overlap.
3. **Boundary Condition (Tree vs. General DFA):** This experiment establishes that forward Hebbian plasticity is ideally matched to **branching, shared-prefix structures**. Because distinct histories produce distinct initial activations, the forward update naturally keeps them separated. Merging distinct histories into an identical state (as required for minimal DFAs with convergent transitions) remains outside the capability of purely forward unsupervised Hebbian learning, requiring retroactive credit assignment or common continuation probes.
