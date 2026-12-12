# AI-GPCRmd

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![MDAnalysis](https://img.shields.io/badge/powered%20by-MDAnalysis-orange.svg)](https://www.mdanalysis.org/)
[![Jupyter](https://img.shields.io/badge/notebooks-Jupyter-F37626.svg?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Data: GPCRmd](https://img.shields.io/badge/data-GPCRmd-6f42c1.svg)](https://www.gpcrmd.org/)
[![Pocket atlas](https://img.shields.io/badge/web%20tool-GPCR%20pocket%20atlas-2ea44f.svg)](https://www.gpcrmd.org/ai-pocketspace/)

Code to reproduce the analyses of the paper on the conformational landscape of the GPCRome sampled with molecular dynamics simulations seeded with multistate AlphaFold (mAF) models. It measures the activation state, the intracellular opening, the microswitches, the loops, the RMSF and the orthosteric pocket of every receptor, and compares them with experimentally resolved structures.

> **Paper:** *AI-seeded exascale computing maps the dark conformational landscape of the druggable GPCRome.* Alejandro Peralta-García, Iris del Val-García, Anna Korda, Brian Medel-Lacruz, María Jose Varela, Natalia Acitores-Rich, Adrián García-Recio, Camilla Caprai, Miguel Dieguez-Eceolaza, David Aranda-García, Carmine Talarico, Andrea R. Beccari, Ferran Sanz, Antonella Di Pizio, Daniel Hilger, Matthias Elgeti, Jose Brea, María Isabel Loza, Javier García-Nafría, Toni Giorgino and Jana Selent.
>
> **Simulation data:** all simulations are available in [GPCRmd](https://www.gpcrmd.org). The clustered pocket conformations can be explored in the [GPCR pocket atlas](https://www.gpcrmd.org/ai-pocketspace/).

## Repository structure

Each folder has its own `README.md` with a description and the figures it produces.

| Folder | Description | Figures |
|--------|-------------|---------|
| [`alphagpcr/coverage`](alphagpcr/coverage) | Receptors with an experimentally resolved structure | Fig. 1f–g, Supp. Fig. 1 |
| [`alphagpcr/opening`](alphagpcr/opening) | Intracellular opening landscape | Fig. 1i–j, Fig. 2i, Supp. Figs. 9a, 11, 12 |
| [`alphagpcr/activation`](alphagpcr/activation) | Activation state and state transitions | Supp. Figs. 16, 17a–f |
| [`alphagpcr/loops`](alphagpcr/loops) | Loop coverage of the models | Supp. Fig. 4 |
| [`alphagpcr/microswitches`](alphagpcr/microswitches) | Ionic lock, toggle switch, NPxxY and PIF motif | Supp. Figs. 6, 8 |
| [`alphagpcr/models_vs_pdb`](alphagpcr/models_vs_pdb) | Models and simulations vs experimental structures | Supp. Figs. 5, 7, 10 |
| [`alphagpcr/gpr32`](alphagpcr/gpr32) | Simulation frames closest to the GPR32 structure | Fig. 2d–h, Supp. Table 6 |
| [`alphagpcr/adrb2_binding_site_similarity`](alphagpcr/adrb2_binding_site_similarity) | β2AR pocket in simulations vs structures | Fig. 3a |
| [`alphagpcr/clustering`](alphagpcr/clustering) | Orthosteric pocket clustering and its analysis | Fig. 3f–k, Fig. 4a–b, Supp. Figs. 24, 25, 29 |
| [`alphagpcr/common`](alphagpcr/common) | Shared classes and utilities | |

## Installation

```bash
git clone https://github.com/alexpergar/ai-gpcrmd.git AI-GPCRmd
cd AI-GPCRmd
pip install -e .            # add ".[notebooks]" to also install Jupyter
```

Python ≥ 3.10 is required. Some analyses also need external software: [UCSF Chimera](https://www.cgl.ucsf.edu/chimera/) (alignments), [VMD](https://www.ks.uiuc.edu/Research/vmd/) (RMSF) and [MDpocket](https://github.com/Discngine/fpocket) (pocket descriptors).

## Configuration

Paths, software and parameters are defined in YAML files, and no path is hardcoded in the scripts:

- `config.yaml` (root): paths to the data and results folders (relative to the repository), the simulations folder, the external software, and the location of the `config.yaml` of every analysis.
- `alphagpcr/<analysis>/config.yaml`: thresholds, stride, replicates and output paths of each analysis.

Paths starting with `/path/to/` are placeholders for folders outside the repository (e.g. the simulations); edit them before running. The `data/` folder (GPCRdb annotations, GPCR list, PDB structures) and the `results/` folder are not included in the repository.

## Usage

Every analysis is run from the repository root as a module, for example:

```bash
python -m alphagpcr.opening.opening
python -m alphagpcr.microswitches.ionic_lock.ionic_lock
```

and the plots are generated in the Jupyter notebooks (`plot_*.ipynb`) with the results of the scripts. The saved outputs of the notebooks are kept, so the plots can be seen without recomputing them.

## License

Released under the [MIT License](LICENSE).
