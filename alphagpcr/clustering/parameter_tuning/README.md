# DBSCAN parameter tuning

Runs the pocket clustering over a grid of DBSCAN parameters (EPS and MIN_SAMPLES), with the RMSD⁴ and the raw RMSD distance matrices, and records the number of clusters and the percentage of noise frames (`compute_cluster_grids.py`). `plot_parameter_tuning.ipynb` plots them as heatmaps averaged over all receptors. **Figures:** Supplementary Figure 29a (RMSD⁴) and 29b (raw RMSD).
