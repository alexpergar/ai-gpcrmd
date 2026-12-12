# Pocket clustering: generation

Pipeline that defines the orthosteric pocket of every receptor, clusters the pocket conformations sampled in the simulations, and describes the representative of each cluster. Paths, software and parameters are read from `config.yaml` (key `clustering_generation` in the root `config.yaml`).

**Figures:** Figure 3f–g (number of clusters per receptor, intra- and inter-cluster RMSD), Figure 3i–k (pocket volume and apolar/polar ASA ratio of the clusters) and Figure 4a–b (β2AR cluster timeline and cluster network), plotted in `plot_clustering.ipynb`.

Run every step from the project root, e.g.:

```bash
python -m alphagpcr.clustering.generation.01_get_universal_ligand
```

| Step | Script | What it does |
|------|--------|--------------|
| 01 | `01_get_universal_ligand.py` | For every simulated class A receptor, downloads its PDBs with an orthosteric ligand and aligns them to the reference receptor (A2A, 6GDG) with Chimera. Only the ligands are saved. |
| 02 | `02_clean_universal_ligand.py` | Cleans the ligands fused into a single PDB (`merged_ligands` in the config, fused with Chimera): removes redundant points and shrinks the cloud. The result is the universal ligand (printed to the standard output). |
| 03 | `03_get_rmsd_pocket.py <start> <end>` | Pocket residues are the ones around the universal ligand. Computes the RMSD of those residues between all pairs of frames of the active and inactive simulations. `<start>` and `<end>` split the receptors in jobs. |
| 04 | `04_cluster.py` | DBSCAN clustering of the RMSD matrix of every receptor. |
| 05 | `05_extract_cluster_frames.py` | Finds the frame closest to the average of every cluster and saves it as a PDB. |
| 06 | `06_descriptors/` | Pocket descriptors of every cluster representative (see below). |

## 06_descriptors

- `single.sh <closest_pdb>`: runs the descriptors pipeline for one cluster representative (Chimera alignment to the universal ligand, `process_PDB.py`, MDpocket, `extractISOPdb.py`, `extract_pocket.py`, MDpocket on the selected pocket). Values are read from the config through `get_config_value.py`.
- `extract_descriptors.py`: collects the MDpocket descriptors of all clusters (usage in its docstring).
- `extract_descriptors_pocket.py`: extracts descriptors of the pocket closest to the centroid of the pocket residues.
- `pocket_funs.py`, `get_tm_resids.py`: helper functions.

## Analysis

`plot_clustering.ipynb` has the plots of the clustering results, the B2AR case study and the pocket descriptors.

## Inputs

Static inputs (`data/clustering/` in the config): the reference receptor (A2A 6GDG), the ligands fused into a single PDB, and the universal ligand with the reference receptor. External software: Chimera, MDpocket.
