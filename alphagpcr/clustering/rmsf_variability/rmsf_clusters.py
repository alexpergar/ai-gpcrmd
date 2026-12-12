"""
Per-residue sidechain RMSF analysis across binding pocket cluster structures.

For each GPCR receptor with >= 2 binding pocket clusters, this module computes:
- Per-cluster RMSD of each pocket residue's sidechain heavy atoms from the
  mean position across all clusters (rmsf_clusters.csv).
- Per-residue RMSF aggregated across clusters as sqrt(mean squared deviation)
  (rmsf_residues.csv).

Glycine residues are silently skipped (no sidechain heavy atoms). Residues
with inconsistent atom counts across cluster PDBs are logged and skipped.
"""


import logging
import os
from os.path import join as pjoin
from typing import Optional

import numpy as np
import pandas as pd
import MDAnalysis as mda

from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config


def load_pocket_data(csv_path: str) -> pd.DataFrame:
    """
    Load clustering data and return receptors with >= 2 distinct clusters.

    Args:
        csv_path (str): Path to the clustering CSV (semicolon-separated).

    Returns:
        pd.DataFrame: Rows with uniprotid, n_diff_clusters, and pocket_resids,
            filtered to receptors with n_diff_clusters >= 2.
    """
    df = pd.read_csv(csv_path, sep=';')
    return df[df['n_diff_clusters'] >= 2].reset_index(drop=True)


def get_cluster_pdbs(pdbs_dir: str, uniprotid: str) -> list[str]:
    """
    Return a sorted list of cluster PDB file paths for a receptor.

    Args:
        pdbs_dir (str): Root directory containing per-receptor cluster PDBs.
        uniprotid (str): UniProt ID of the receptor.

    Returns:
        list[str]: Sorted PDB file paths. Empty list if directory not found.
    """
    receptor_dir = pjoin(pdbs_dir, uniprotid)
    if not os.path.isdir(receptor_dir):
        return []
    return sorted(
        pjoin(receptor_dir, f)
        for f in os.listdir(receptor_dir)
        if f.endswith('.pdb')
    )


def parse_cluster_id(pdb_path: str) -> str:
    """
    Extract the cluster ID from a cluster PDB filename.

    Expected filename format:
        closest_{uniprotid}_{cluster_id}_{state}_x{replicate}_{frame}.pdb

    Args:
        pdb_path (str): Full path or filename of the cluster PDB.

    Returns:
        str: Cluster ID string (e.g., 'c0', 'c1').
    """
    filename = os.path.basename(pdb_path)
    return filename.replace('.pdb', '').split('_')[2]


def get_sidechain_heavy_positions(
    u: mda.Universe,
    resid: int,
) -> Optional[np.ndarray]:
    """
    Return heavy sidechain atom positions for a residue.

    Returns None if no such atoms exist (e.g., glycine).

    Args:
        u (mda.Universe): MDAnalysis Universe.
        resid (int): Residue ID.

    Returns:
        Optional[np.ndarray]: Positions array of shape (n_atoms, 3), or None.
    """
    sel = u.select_atoms(f'resid {resid} and not backbone and not name H*')
    if len(sel) == 0:
        return None
    return sel.positions.copy()


def compute_rmsf_data(
    pdb_paths: list[str],
    resids: list[int],
    logger: logging.Logger,
    uniprotid: str,
) -> tuple[list[dict], list[dict]]:
    """
    Compute per-cluster and per-residue sidechain RMSF across cluster PDBs.

    For each pocket residue the mean sidechain heavy-atom position is computed
    across all cluster PDBs. Two record sets are returned:

    - Cluster-level: for each (cluster, residue), the RMSD of that cluster's
      sidechain atoms from the mean position across all clusters.
    - Residue-level: for each residue, RMSF = sqrt(mean of per-cluster
      squared deviations), i.e. the classic RMSF with clusters as frames.

    Glycine residues (no sidechain heavy atoms) are skipped silently.
    Residues absent in any cluster or with differing atom counts are logged
    at WARNING level and skipped.

    Args:
        pdb_paths (list[str]): Cluster PDB file paths (one per cluster),
            already sorted.
        resids (list[int]): Pocket residue IDs to analyse.
        logger (logging.Logger): Logger instance.
        uniprotid (str): Receptor UniProt ID (used in log messages).

    Returns:
        tuple[list[dict], list[dict]]: Cluster-level records (keys: uniprotid,
            cluster_id, resid, rmsf) and residue-level records (keys:
            uniprotid, resid, rmsf).
    """
    universes = [(parse_cluster_id(p), mda.Universe(p)) for p in pdb_paths]
    n_clusters = len(universes)

    cluster_records: list[dict] = []
    residue_records: list[dict] = []

    for resid in resids:
        positions_per_cluster: dict[str, np.ndarray] = {}

        for cluster_id, u in universes:
            pos = get_sidechain_heavy_positions(u, resid)
            if pos is None:
                break
            positions_per_cluster[cluster_id] = pos

        n_found = len(positions_per_cluster)

        if n_found == 0:
            # GLY or genuinely absent sidechain — skip silently
            continue

        if n_found < n_clusters:
            logger.warning(
                f'{uniprotid} resid {resid}: sidechain absent in some '
                f'clusters ({n_found}/{n_clusters}), skipping.'
            )
            continue

        atom_counts = [p.shape[0] for p in positions_per_cluster.values()]
        if len(set(atom_counts)) > 1:
            logger.warning(
                f'{uniprotid} resid {resid}: inconsistent sidechain atom '
                f'count across clusters {atom_counts}, skipping.'
            )
            continue

        cluster_ids = list(positions_per_cluster.keys())
        # Shape: (n_clusters, n_atoms, 3)
        pos_array = np.stack(
            [positions_per_cluster[cid] for cid in cluster_ids]
        )
        mean_pos = pos_array.mean(axis=0)  # (n_atoms, 3)

        sq_devs: list[float] = []
        for i, cluster_id in enumerate(cluster_ids):
            diff = pos_array[i] - mean_pos                    # (n_atoms, 3)
            msd = float(np.mean(np.sum(diff ** 2, axis=1)))   # mean over atoms
            sq_devs.append(msd)
            cluster_records.append({
                'uniprotid': uniprotid,
                'cluster_id': cluster_id,
                'resid': resid,
                'rmsf': round(float(np.sqrt(msd)), 4),
            })

        residue_records.append({
            'uniprotid': uniprotid,
            'resid': resid,
            'rmsf': round(float(np.sqrt(np.mean(sq_devs))), 4),
        })

    return cluster_records, residue_records


def process_receptor(
    cfg: dict,
    logger: logging.Logger,
    uniprotid: str,
    resids: list[int],
) -> tuple[list[dict], list[dict]]:
    """
    Process all cluster PDBs for a single receptor.

    Args:
        cfg (dict): Configuration dictionary.
        logger (logging.Logger): Logger instance.
        uniprotid (str): UniProt ID.
        resids (list[int]): Pocket residue IDs from the clustering CSV.

    Returns:
        tuple[list[dict], list[dict]]: Cluster-level and residue-level records.
            Both lists are empty when fewer than 2 cluster PDBs are found on
            disk, regardless of the clustering CSV value.
    """
    logger.info(f'Processing {uniprotid}.')

    pdbs_dir = cfg['analysis']['paths']['pdbs_dir']
    pdb_paths = get_cluster_pdbs(pdbs_dir, uniprotid)

    if len(pdb_paths) < 2:
        logger.info(
            f'{uniprotid}: fewer than 2 cluster PDBs found on disk, skipping.'
        )
        return [], []

    logger.info(f'{uniprotid}: {len(pdb_paths)} cluster PDBs found.')
    return compute_rmsf_data(pdb_paths, resids, logger, uniprotid)


def main() -> None:
    """
    Main entry point for binding pocket RMSF analysis across cluster structures.

    Reads pocket residue assignments from the clustering CSV, processes each
    receptor, and writes two output CSVs:

    - rmsf_clusters.csv: per-cluster RMSD from the mean position per residue
      (columns: uniprotid, cluster_id, resid, rmsf).
    - rmsf_residues.csv: per-residue RMSF aggregated across clusters
      (columns: uniprotid, resid, rmsf).
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg['configs']['rmsf_variability'])
    logger = setup_logger(cfg['analysis']['paths']['outdir'])
    logger.info('Starting rmsf_clusters analysis.')

    pocket_df = load_pocket_data(cfg['analysis']['paths']['clustering_csv'])
    logger.info(
        f'Loaded {len(pocket_df)} receptors with n_diff_clusters >= 2.'
    )

    all_cluster_records: list[dict] = []
    all_residue_records: list[dict] = []

    for _, row in pocket_df.iterrows():
        uniprotid = row['uniprotid']
        resids = [int(r) for r in str(row['pocket_resids']).split()]

        cluster_records, residue_records = process_receptor(
            cfg, logger, uniprotid, resids
        )
        all_cluster_records.extend(cluster_records)
        all_residue_records.extend(residue_records)

    outfile_clusters = pjoin(
        cfg['analysis']['paths']['outdir'], 'rmsf_clusters.csv'
    )
    write_results(outfile_clusters, all_cluster_records)
    logger.info(f'Cluster-level results written to {outfile_clusters}.')

    outfile_residues = pjoin(
        cfg['analysis']['paths']['outdir'], 'rmsf_residues.csv'
    )
    write_results(outfile_residues, all_residue_records)
    logger.info(f'Residue-level results written to {outfile_residues}.')


if __name__ == '__main__':
    main()