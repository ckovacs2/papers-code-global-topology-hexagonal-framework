[![Paper](https://img.shields.io/badge/paper-arXiv%3AXXXX.YYYYY-B31B1B.svg)](https://arxiv.org/abs/XXXX.YYYYY)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19003761.svg)](https://zenodo.org/badge/latestdoi/XXXXYYYYY)

# Topological Fingerprints of Commensurate Order in Twisted moiré Lattices

Collin J. Kovacs, Jiangxu Li, Yang Zhang, Konstantinos D. Vogiatzis, Adrian Del Maestro, Vasileios Maroulas

[arXiv:XXXX.YYYYY](https://arxiv.org/abs/XXXX.YYYYY)

### Abstract
Moiré patterns in twisted bilayer materials generate long-range periodic order that is highly sensitive to twist angle. Identifying commensurate angles from real-space atomic structures remains challenging, as spectral and geometric methods emphasize global periodicity and are sensitive to disorder and finite-size effects. Here, we introduce a topological framework that quantifies moiré periodicity by treating atomic configurations as point-cloud data and extracting multiscale signatures using persistent homology. Central to our approach is a small-neighborhood separation filter that removes redundant local motifs in persistence diagrams while preserving commensurate structural features. This separation collapses redundant topological motifs in persistence diagrams, producing sharp minima in Wasserstein distances between twisted configurations and an untwisted reference that recovers known commensurate angles. We benchmark this framework against geometric and spectral similarity measures and show that the resulting topological descriptors remain stable under positional disorder ranging from weak perturbations to displacements on the order of the lattice spacing. We further transfer these descriptors using a constrained Gaussian-process surrogate to sparsely sampled configurations of twisted $\text{MoTe}_2$ dichalcogenide. These results establish topological descriptors with neighborhood separation as a robust framework for identifying commensurate order in moiré systems, even under disorder, sparsity, and finite-size effects.

### Description
This repository includes links, code, scripts, and data to generate the figures in a paper.

### Requirements
The data in this project was generated via code in [src](https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/src). Processed data is included in the [data](https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/data) directory and the full raw simulation data set is available online at [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19003761.svg)](https://doi.org/10.5281/zenodo.19003761)

A minimal environment to execute these notebooks can be installed via `pip install -e .`

1. ["ase>=3.27.0"](https://pypi.org/project/ase/)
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

#### Figure 1a
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/figures/superfigure/A.pdf" width="400px">

#### Figure 1b
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/figures/superfigure/B1.pdf" width="400px">

#### Figure 1c
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/figures/superfigure/B2.pdf" width="400px">

#### Figure 1d
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/figures/superfigure/B3.pdf" width="400px">

#### Figure 1e
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/figures/superfigure/B4.pdf" width="400px">

#### Figure 1f
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/figures/superfigure/C1_nolines.pdf" width="400px">

#### Figure 1g
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/figures/superfigure/C2_nolines.pdf" width="400px">

#### Figure 1h
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/figures/superfigure/C3_nolines.pdf" width="400px">

#### Figure 1i
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/figures/superfigure/C4_nolines.pdf" width="400px">

#### Figure 1j
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/figures/superfigure/M1.pdf" width="400px">

#### Figure 1k
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/figures/superfigure/M2.pdf" width="400px">

#### Figure 1l
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/tree/main/figures/superfigure/M3.pdf" width="400px">

#### Figure 2a
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/figures/permutation_distances_graph_subset=(0,1e-05).pdf" width="400px">

#### Figure 2b
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/figures/delta-separated-diagrams.pdf" width="400px">

#### Figure 3a
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/figures/peak_classification_graph_subset=(0,1e-05).pdf" width="400px">

#### Figure 3b
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/figures/heatmaps-at-k_graph_subset=(0,1e-05).pdf" width="400px">

#### Figure 4a
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/figures/classifcation-counts_graph_subset=(0,1e-05).pdf" width="400px">

#### Figure 4b
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/figures/scores.pdf" width="400px">

#### Figure 5a
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/figures/GP_figs_with_ticks/experimental_lattice.pdf" width="400px">

#### Figure 5b
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/figures/GP_figs_with_ticks/theory_delta5.pdf" width="400px">

#### Figure 5c
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/figures/GP_figs_with_ticks/gp_fit_delta5.pdf" width="400px">

#### Figure 5d
<img src="https://github.com/ckovacs2/papers-code-global-topology-framework/figures/GP_figs_with_ticks/transfer-gp-delta5.pdf" width="400px">

This figure is released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and can be freely copied, redistributed and remixed.

