# Literature used to design the paper revision

The experiments retain the paper's four-area AC architecture, fixed-k competition,
multiplicative Hebbian plasticity and incoming L1 normalization. The following
papers inform measurements and interpretation; they do not introduce new AC rules.

| Source | Advice used here | Limit on the comparison |
|---|---|---|
| Papadimitriou et al. (2020), [Brain computation by assemblies of neurons](https://doi.org/10.1073/pnas.2001893117) | Keep graph construction, competitive activation, plasticity and assembly readout explicit. | Computational expressiveness under specified operations is not evidence of automatic task-dependent state minimization. |
| Dabagia et al. (2024), [Computation with Sequences of Assemblies in a Model of the Brain](https://proceedings.mlr.press/v237/dabagia24a.html) | Position the contribution relative to assembly sequence memory and trained FSM constructions; assess sequence exposure and reuse. | Its FSM training protocol supplies state structure; the present paper does not clamp intermediate states. |
| Lopez-Paz and Ranzato (2017), [Gradient Episodic Memory](https://arxiv.org/abs/1706.08840) | Preserve the full learning-session accuracy matrix; distinguish acquisition, retention and backward transfer. | We use the evaluation principle, not GEM or its replay mechanism. The present task has a growing shared label vocabulary. |
| Chaudhry et al. (2018), [Riemannian Walk](https://arxiv.org/abs/1801.10112) | Report forgetting separately from inability to acquire new tasks. | Poor final accuracy alone does not isolate forgetting; we measure earlier performance and new acquisition. |
| Madar et al. (2019), [Temporal pattern separation through multiplexed neural codes](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006932) | Separate representational similarity, stability and separation; state the neural code being measured. | Biological spike-train coding results do not validate fixed-k AC or establish a biological mechanism for the present simulations. |
| Fusi and Abbott (2007), [Limits on the memory storage capacity of bounded synapses](https://doi.org/10.1038/nn1859) | Interpret retention as an exposure/load-dependent property and test sustained learning rather than infer indefinite memory from one extension. | Their synapse model and capacity theory differ; no quantitative scaling prediction is transferred to AC. |
| Cheng et al. (2024), [Unlocking Deep Learning: A BP-Free Approach for Parallel Block-Wise Training of Neural Networks](https://arxiv.org/abs/2312.13311) | Discuss local learning objectives as a different approach to avoiding end-to-end backpropagation. | The image-classification method is not a directly matched baseline for the present assembly/state experiment. |
| Yang et al. (2025), [Spiking dynamics of individual neurons reflect changes in the structure and function of neuronal networks](https://www.nature.com/articles/s41467-025-62202-1) | Briefly acknowledge complementary analyses connecting neuronal dynamics and network computation. | Multifractal interspike-interval analysis is a different level of description, not a required additional experiment here. |

Primary publication pages, author manuscripts and proceedings were checked on
10 December 2026. These connections motivate the study design; experimental
conclusions below must come from the retained run results.
