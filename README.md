[![Paper](https://img.shields.io/badge/paper-arXiv%3AXXXX.YYYYY-B31B1B.svg)](https://arxiv.org/abs/XXXX.YYYYY)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19003761.svg)](https://zenodo.org/badge/latestdoi/XXXXYYYYY)

# Topological Fingerprints of Commensurate Order in Twisted Moiré Lattices

Collin J. Kovacs, Jiangxu Li, Yang Zhang, Konstantinos D. Vogiatzis, Adrian Del Maestro, Vasileios Maroulas

[arXiv:XXXX.YYYYY](https://arxiv.org/abs/XXXX.YYYYY)

### Abstract
Moiré patterns in twisted bilayer materials generate long-range periodic order that is highly sensitive to twist angle. Identifying commensurate angles from real-space atomic structures remains challenging, as spectral and geometric methods emphasize global periodicity and are sensitive to disorder and finite-size effects. Here, we introduce a topological framework that quantifies moiré periodicity by treating atomic configurations as point-cloud data and extracting multiscale signatures using persistent homology. Central to our approach is a small-neighborhood separation filter that removes redundant local motifs in persistence diagrams while preserving commensurate structural features. This separation collapses redundant topological motifs in persistence diagrams, producing sharp minima in Wasserstein distances between twisted configurations and an untwisted reference that recovers known commensurate angles. We benchmark this framework against geometric and spectral similarity measures and show that the resulting topological descriptors remain stable under positional disorder ranging from weak perturbations to displacements on the order of the lattice spacing. We further transfer these descriptors using a constrained Gaussian-process surrogate to sparsely sampled configurations of twisted $\text{MoTe}_2$ dichalcogenide. These results establish topological descriptors with neighborhood separation as a robust framework for identifying commensurate order in moiré systems, even under disorder, sparsity, and finite-size effects.

### Description
This repository includes links, code, scripts, and data to generate the figures in a paper.

### Requirements
The data in this project was generated via code in [src](https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/src). Processed data is included in the [data](https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/data) directory and the full raw simulation data set is available online at [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19003761.svg)](https://doi.org/10.5281/zenodo.19003761). Instructions to downloading the data Python-ically from Zenodo is found [here](https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/data/README.md)

A minimal environment to execute these notebooks can be installed via `pip install -e .`

1. [ase>=3.27.0](https://pypi.org/project/ase/)
2. ["giotto-ph>=0.2.4"](https://pypi.org/project/giotto-ph/)
3. ["gudhi>=3.11.0"](https://pypi.org/project/gudhi/)
4. ["ipykernel>=7.1.0"](https://pypi.org/project/ipykernel/)
5. ["ipython>=9.7.0"](https://pypi.org/project/ipython/)
6. ["jupyter>=1.1.1"](https://pypi.org/project/jupyter/)
7. ["matplotlib>=3.10.7"](https://pypi.org/project/matplotlib/)
8. ["numpy>=2.3.4"](https://pypi.org/project/numpy/)
9. ["pot>=0.9.6.post1"](https://pypi.org/project/POT/),
10. ["pymatgen>=2025.10.7"](https://pypi.org/project/pymatgen/),
11. ["rdkit>=2025.9.6"](https://pypi.org/project/rdkit/),
12. ["ruff>=0.14.11"](https://pypi.org/project/ruff/),
13. ["scienceplots>=2.2.0"](https://pypi.org/project/scienceplots/)
14. ["scipy>=1.16.3"](https://pypi.org/project/scipy/)
15. ["seaborn>=0.13.2"](https://pypi.org/project/seaborn/)
16. ["shapely>=2.1.2"](https://pypi.org/project/shapely/)
17. ["torchmetrics>=1.8.2"](https://pypi.org/project/torchmetrics/)
18. ["tqdm>=4.67.1"](https://pypi.org/project/tqdm/)

### Support
This research was primarily supported by the National Science Foundation Materials Research Science and Engineering Center program through the UT Knoxville Center for Advanced Materials and Manufacturing (DMR-2309083).

<img width="400px" src="https://camm.utk.edu/wp-content/uploads/2025/05/MRSEC-logo_clear-background.png">

<img width="400px" src="https://camm.utk.edu/wp-content/uploads/2025/05/camm_logo_centered-768x287.png">

### Figures

#### [Figure 1.a](./figures/adjusted_superfigure/A.pdf)

<img src="./figures_for_repo/adjusted_superfigure/A.png" alt="Figure 1.a">

#### [Figure 1.b](./figures/adjusted_superfigure/U1.pdf)

<img src="./figures_for_repo/adjusted_superfigure/U1.png" alt="Figure 1.b">

#### [Figure 1.c](./figures/adjusted_superfigure/T1.pdf)

<img src="./figures_for_repo/adjusted_superfigure/T1.png" alt="Figure 1.c">

#### [Figure 1.d](./figures/adjusted_superfigure/U2.pdf)

<img src="./figures_for_repo/adjusted_superfigure/U2.png" alt="Figure 1.d">

#### [Figure 1.e](./figures/adjusted_superfigure/T2.pdf)

<img src="./figures_for_repo/adjusted_superfigure/T2.png" alt="Figure 1.e">

#### [Figure 1.f](./figures/adjusted_superfigure/U3.pdf)

<img src="./figures_for_repo/adjusted_superfigure/U3.png" alt="Figure 1.f">

#### [Figure 1.g](./figures/adjusted_superfigure/T3.pdf)

<img src="./figures_for_repo/adjusted_superfigure/T3.png" alt="Figure 1.g">

#### [Figure 1.h](./figures/adjusted_superfigure/U4.pdf)

<img src="./figures_for_repo/adjusted_superfigure/U4.png" alt="Figure 1.h">

#### [Figure 1.i](./figures/adjusted_superfigure/T4.pdf)

<img src="./figures_for_repo/adjusted_superfigure/T4.png" alt="Figure 1.i">

#### [Figure 1.j](./figures/adjusted_superfigure/C1_nolines.pdf)

<img src="./figures_for_repo/adjusted_superfigure/C1_nolines.png" alt="Figure 1.j">

#### [Figure 1.k](./figures/adjusted_superfigure/C2_nolines.pdf)

<img src="./figures_for_repo/adjusted_superfigure/C2_nolines.png" alt="Figure 1.k">

#### [Figure 1.l](./figures/adjusted_superfigure/C3_nolines.pdf)

<img src="./figures_for_repo/adjusted_superfigure/C3_nolines.png" alt="Figure 1.l">

#### [Figure 1.m](./figures/adjusted_superfigure/C4_nolines.pdf)

<img src="./figures_for_repo/adjusted_superfigure/C4_nolines.png" alt="Figure 1.m">

#### [Figure 2.a](./figures/permutation_distances_subfigure/fixed_boxsize.pdf)

<img src="./figures_for_repo/permutation_distances_subfigure/fixed_boxsize.png" alt="Figure 2.a">

#### [Figure 2.b](./figures/permutation_distances_subfigure/fixed_boxsize_deltas.pdf)

<img src="./figures_for_repo/permutation_distances_subfigure/fixed_boxsize_deltas.png" alt="Figure 2.b">

#### [Figure 2.c](./figures/permutation_distances_subfigure/variable_boxsize.pdf)

<img src="./figures_for_repo/permutation_distances_subfigure/variable_boxsize.png" alt="Figure 2.c">

#### [Figure 2.d](./figures/permutation_distances_subfigure/variable_boxsize_deltas.pdf)

<img src="./figures_for_repo/permutation_distances_subfigure/variable_boxsize_deltas.png" alt="Figure 2.d">

#### [Figure 2.e](./figures/delta_separated_diagrams_subfigures/first.pdf)

<img src="./figures_for_repo/delta_separated_diagrams_subfigures/first.png" alt="Figure 2.e">

#### [Figure 2.f](./figures/delta_separated_diagrams_subfigures/middle.pdf)

<img src="./figures_for_repo/delta_separated_diagrams_subfigures/middle.png" alt="Figure 2.f">

#### [Figure 2.g](./figures/delta_separated_diagrams_subfigures/last.pdf)

<img src="./figures_for_repo/delta_separated_diagrams_subfigures/last.png" alt="Figure 2.g">

#### [Figure 3.a](./figures/peak_classification/peak_classification_graph_subset=(0,1e-05).pdf)

<img src="./figures_for_repo/peak_classification/peak_classification_graph_subset=(0,1e-05).png" alt="Figure 3.a">

#### [Figure 3.b](./figures/heatmaps_at_k/heatmaps-at-k_graph_subset=(0,1e-05).pdf)

<img src="./figures_for_repo/heatmaps_at_k/heatmaps-at-k_graph_subset=(0,1e-05).png" alt="Figure 3.b">

#### [Figure 4.a](./figures/classification-counts/classification-counts_delta=1e-05.pdf)

<img src="./figures_for_repo/classification-counts/classification-counts_delta=1e-05.png" alt="Figure 4.a">

#### [Figure 4.b](./figures/scores.pdf)

<img src="./figures_for_repo/scores.png" alt="Figure 4.b">

#### [Figure 5.a](./figures/GP_figs_with_ticks/experimental_lattice.pdf)

<img src="./figures_for_repo/GP_figs_with_ticks/experimental_lattice.png" alt="Figure 5.a">

#### [Figure 5.b](./figures/GP_figs_with_ticks/theory_delta5.pdf)

<img src="./figures_for_repo/GP_figs_with_ticks/theory_delta5.png" alt="Figure 5.b">

#### [Figure 5.c](./figures/GP_figs_with_ticks/gp_fit_delta5.pdf)

<img src="./figures_for_repo/GP_figs_with_ticks/gp_fit_delta5.png" alt="Figure 5.c">

#### [Figure 5.d](./figures/GP_figs_with_ticks/transfer-gp-delta5.pdf)

<img src="./figures_for_repo/GP_figs_with_ticks/transfer-gp-delta5.png" alt="Figure 5.d">

#### [Figure S1.1](./figures/delta_separation_comparisons/delta-separation-process_graph.pdf)

<img src="./figures_for_repo/delta_separation_comparisons/delta-separation-process_graph.png" alt="Figure S1.1">

#### [Figure S2.2](./figures/delta_separation_comparisons/delta-separation-process_graph_noise=1.0e-01_applyto=0.10.pdf)

<img src="./figures_for_repo/delta_separation_comparisons/delta-separation-process_graph_noise=1.0e-01_applyto=0.10.png" alt="Figure S2.2">

#### [Figure S3.3](./figures/delta_separation_comparisons/delta-separation-process_graph_noise=1.0e-01_applyto=1.00.pdf)

<img src="./figures_for_repo/delta_separation_comparisons/delta-separation-process_graph_noise=1.0e-01_applyto=1.00.png" alt="Figure S3.3">

#### [Figure S4.4](./figures/permutation_distances/permutation_distances_graph_full.pdf)

<img src="./figures_for_repo/permutation_distances/permutation_distances_graph_full.png" alt="Figure S4.4">

#### [Figure S5.5](./figures/permutation_distances/permutation_distances_graph_noise=5.0e-02_applyto=0.10_trial=9_full.pdf)

<img src="./figures_for_repo/permutation_distances/permutation_distances_graph_noise=5.0e-02_applyto=0.10_trial=9_full.png" alt="Figure S5.5">

#### [Figure S6.6](./figures/peak_classification/peak_classification_graph_full.pdf)

<img src="./figures_for_repo/peak_classification/peak_classification_graph_full.png" alt="Figure S6.6">

#### [Figure S7.7](./figures/heatmaps_at_k/heatmaps-at-k_graph_full.pdf)

<img src="./figures_for_repo/heatmaps_at_k/heatmaps-at-k_graph_full.png" alt="Figure S7.7">

#### [Figure S8.8](./figures/all_scores.pdf)

<img src="./figures_for_repo/all_scores.png" alt="Figure S8.8">

#### [Figure S9.Theory1](./figures/GP_figs/theory_delta1.pdf)

<img src="./figures_for_repo/GP_figs/theory_delta1.png" alt="Figure S9.Theory1">

#### [Figure S9.Theory2](./figures/GP_figs/theory_delta2.pdf)

<img src="./figures_for_repo/GP_figs/theory_delta2.png" alt="Figure S9.Theory2">

#### [Figure S9.Theory3](./figures/GP_figs/theory_delta3.pdf)

<img src="./figures_for_repo/GP_figs/theory_delta3.png" alt="Figure S9.Theory3">

#### [Figure S9.Theory4](./figures/GP_figs/theory_delta4.pdf)

<img src="./figures_for_repo/GP_figs/theory_delta4.png" alt="Figure S9.Theory4">

#### [Figure S9.Theory5](./figures/GP_figs/theory_delta5.pdf)

<img src="./figures_for_repo/GP_figs/theory_delta5.png" alt="Figure S9.Theory5">

#### [Figure S9.Fit1](./figures/GP_figs/gp_fit_delta1.pdf)

<img src="./figures_for_repo/GP_figs/gp_fit_delta1.png" alt="Figure S9.Fit1">

#### [Figure S9.Fit2](./figures/GP_figs/gp_fit_delta2.pdf)

<img src="./figures_for_repo/GP_figs/gp_fit_delta2.png" alt="Figure S9.Fit2">

#### [Figure S9.Fit3](./figures/GP_figs/gp_fit_delta3.pdf)

<img src="./figures_for_repo/GP_figs/gp_fit_delta3.png" alt="Figure S9.Fit3">

#### [Figure S9.Fit4](./figures/GP_figs/gp_fit_delta4.pdf)

<img src="./figures_for_repo/GP_figs/gp_fit_delta4.png" alt="Figure S9.Fit4">

#### [Figure S9.Fit5](./figures/GP_figs/gp_fit_delta5.pdf)

<img src="./figures_for_repo/GP_figs/gp_fit_delta5.png" alt="Figure S9.Fit5">

#### [Figure S9.Transfer1](./figures/GP_figs/transfer-gp-delta1.pdf)

<img src="./figures_for_repo/GP_figs/transfer-gp-delta1.png" alt="Figure S9.Transfer1">

#### [Figure S9.Transfer2](./figures/GP_figs/transfer-gp-delta2.pdf)

<img src="./figures_for_repo/GP_figs/transfer-gp-delta2.png" alt="Figure S9.Transfer2">

#### [Figure S9.Transfer3](./figures/GP_figs/transfer-gp-delta3.pdf)

<img src="./figures_for_repo/GP_figs/transfer-gp-delta3.png" alt="Figure S9.Transfer3">

#### [Figure S9.Transfer4](./figures/GP_figs/transfer-gp-delta4.pdf)

<img src="./figures_for_repo/GP_figs/transfer-gp-delta4.png" alt="Figure S9.Transfer4">

#### [Figure S9.Transfer5](./figures/GP_figs/transfer-gp-delta5.pdf)

<img src="./figures_for_repo/GP_figs/transfer-gp-delta5.png" alt="Figure S9.Transfer5">


These figures are released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and can be freely copied, redistributed and remixed.
