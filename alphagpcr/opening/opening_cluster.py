"""
Intracellular opening analysis for clustering representative PDBs.

This module measures the intracellular opening of the representative PDB of each
binding-site cluster (one PDB per cluster, produced by the clustering pipeline).
It reuses the same pairwise opening metric as ``alphagpcr.opening.opening`` (all
pairwise CA-CA distances between the class-specific Ballesteros-Weinstein
residues at the intracellular side) so the cluster openings can be compared
against the per-frame opening results. The results are saved to a CSV file.
"""


import logging
import os
from os.path import join as pjoin

import MDAnalysis as mda

from alphagpcr.activation.activation_clusters import parse_cluster_filename
from alphagpcr.opening.opening import (
    get_opening_bw_for_class,
    map_bw_to_atoms,
    compute_pairwise_distances,
)
from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.model import Model


def process_pdb(
    pdb_path: str,
    model: Model,
    opening_bw: list[str],
    ) -> dict:
    """
    Measure the pairwise opening distances for a single cluster PDB.

    Args:
        pdb_path (str): Path to the cluster PDB file.
        model (Model): The GPCR model for the receptor of this cluster PDB.
        opening_bw (list[str]): List of BW residue numbers for opening analysis.

    Returns:
        dict: Record with the parsed filename fields and one
          ``distance_tm<a>_to_tm<b>`` entry per BW pair (None when a residue is
          absent).
    """
    record = parse_cluster_filename(pdb_path)

    u = mda.Universe(pdb_path)
    bw2atom = map_bw_to_atoms(model, u, opening_bw)
    record.update(compute_pairwise_distances(bw2atom, opening_bw))
    return record


def process_receptor_dir(
    cfg: dict,
    logger: logging.Logger,
    dir_path: str,
    ) -> list[dict]:
    """
    Process all cluster PDBs for a single receptor directory.

    Args:
        cfg (dict): Configuration dictionary with analysis parameters.
        logger (logging.Logger): Logger for logging information.
        dir_path (str): Path to the receptor directory (named after the
          lowercase UniProt ID).

    Returns:
        list[dict]: List of records, one per cluster PDB.
    """
    uniprot_id = os.path.basename(os.path.normpath(dir_path))
    logger.info(f"Processing receptor directory {uniprot_id}.")

    model = Model(uniprot_id)
    opening_bw = get_opening_bw_for_class(cfg, model.get_class())
    if not opening_bw:
        logger.info(
            f"Model class {model.get_class()} is not A, B, C, F or T "
            f"(receptor {uniprot_id}). Skipping."
        )
        return []

    results = []
    for fname in sorted(os.listdir(dir_path)):
        if not fname.endswith(".pdb"):
            continue
        pdb_path = pjoin(dir_path, fname)
        results.append(process_pdb(pdb_path, model, opening_bw))

    return results


def main() -> None:
    """
    Main function to measure the intracellular opening of cluster PDBs.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["opening"])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting intracellular opening analysis for cluster PDBs.")

    clusters_dir = cfg["paths"]["clusters_pdbs"]

    results = []
    for entry in sorted(os.listdir(clusters_dir)):
        dir_path = pjoin(clusters_dir, entry)
        if not os.path.isdir(dir_path):
            continue
        results.extend(process_receptor_dir(cfg, logger, dir_path))

    outfile = pjoin(cfg["analysis"]["paths"]["outdir"], "opening_clusters.csv")
    write_results(outfile, results)
    logger.info(f"Cluster opening results written to {outfile}.")


if __name__ == "__main__":
    main()
