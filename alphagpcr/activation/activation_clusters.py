"""
Activation analysis for clustering representative PDBs.

This module measures the activation state of the representative PDB of each
binding-site cluster (one PDB per cluster, produced by the clustering pipeline).
It reuses the same activation distance metric as
``alphagpcr.activation.activation`` (CA-CA distance between two class-specific
Ballesteros-Weinstein residues) so the cluster states can be compared against
the per-frame activation results. The results are saved to a CSV file.
"""


import logging
import os
from os.path import join as pjoin

import MDAnalysis as mda

from alphagpcr.activation.activation import select_residues, measure_distance
from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.model import Model


def parse_cluster_filename(filename: str) -> dict:
    """
    Parse a cluster PDB filename into its components.

    The expected convention is:
        closest_<uniprotID>_<clusterID>_<state>_<replicate>_<frame>.pdb
    e.g. ``closest_p07550_c0_inactive_x2_45.pdb``.

    Args:
        filename (str): The PDB filename (with or without directory).

    Returns:
        dict: Parsed fields (uniprotid, clusterid, state, replicate,
          frame_stride25, frame_original).
    """
    name = os.path.basename(filename)
    stem = name[:-len(".pdb")] if name.endswith(".pdb") else name

    if not stem.startswith("closest_"):
        raise ValueError(f"Unexpected cluster filename: {name}")
    stem = stem[len("closest_"):]

    uniprotid, clusterid, state, replicate, frame_str = stem.split("_")
    frame_stride25 = int(frame_str)

    return {
        "uniprotid": uniprotid,
        "clusterid": clusterid,
        "state": state,
        "replicate": replicate,
        "frame_stride25": frame_stride25,
        "frame_original": frame_stride25 * 25,
    }


def assign_state(distance: float, thresholds: dict | None) -> str | None:
    """
    Assign a global state from the activation distance using class thresholds.

    Args:
        distance (float): The measured activation distance.
        thresholds (dict | None): Dict with 'act_inter' and 'inact_inter'
          thresholds, or None if no thresholds are defined for the class.

    Returns:
        str | None: 'active', 'intermediate' or 'inactive', or None if no
          thresholds are defined for the class.
    """
    if thresholds is None:
        return None
    if distance > thresholds["act_inter"]:
        return "active"
    if distance < thresholds["inact_inter"]:
        return "inactive"
    return "intermediate"


def process_pdb(
    logger: logging.Logger,
    pdb_path: str,
    resid1: str,
    resid2: str,
    thresholds: dict | None,
    ) -> dict | None:
    """
    Measure the activation distance for a single cluster PDB.

    Args:
        logger (logging.Logger): Logger for logging information.
        pdb_path (str): Path to the cluster PDB file.
        resid1 (str): Residue identifier for the first activation residue.
        resid2 (str): Residue identifier for the second activation residue.
        thresholds (dict | None): Distance thresholds for the receptor class,
          or None if not defined.

    Returns:
        dict | None: Record with parsed fields, the measured distance and the
          assigned state, or None if the residues could not be selected.
    """
    record = parse_cluster_filename(pdb_path)

    u = mda.Universe(pdb_path)
    try:
        sel1, sel2 = select_residues(u, resid1, resid2)
    except (mda.SelectionError, IndexError) as err:
        logger.warning(
            f"Could not select residues in {os.path.basename(pdb_path)}. "
            f"Skipping. Error: {err}"
        )
        return None

    distance = measure_distance(sel1, sel2)
    record["distance"] = distance
    record["assigned_state"] = assign_state(distance, thresholds)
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
    activation_residues = cfg["analysis"]["activation_residues"]
    gpcr_class = model.get_class()
    if gpcr_class not in activation_residues:
        logger.warning(
            f"No activation residues defined for class '{gpcr_class}' "
            f"(receptor {uniprot_id}). Skipping."
        )
        return []
    bw1, bw2 = activation_residues[gpcr_class]
    resid1 = model.bw2resid(bw1)
    resid2 = model.bw2resid(bw2)

    thresholds = cfg["analysis"].get("activation_thresholds", {}).get(gpcr_class)

    results = []
    for fname in sorted(os.listdir(dir_path)):
        if not fname.endswith(".pdb"):
            continue
        pdb_path = pjoin(dir_path, fname)
        record = process_pdb(logger, pdb_path, resid1, resid2, thresholds)
        if record is not None:
            results.append(record)

    return results


def main() -> None:
    """
    Main function to measure the activation distance of cluster PDBs.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["activation"])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting activation analysis for cluster PDBs.")

    clusters_dir = cfg["paths"]["clusters_pdbs"]

    results = []
    for entry in sorted(os.listdir(clusters_dir)):
        dir_path = pjoin(clusters_dir, entry)
        if not os.path.isdir(dir_path):
            continue
        results.extend(process_receptor_dir(cfg, logger, dir_path))

    outfile = pjoin(
        cfg["analysis"]["paths"]["outdir"], "activation_clusters.csv")
    write_results(outfile, results)
    logger.info(f"Cluster activation results written to {outfile}.")


if __name__ == "__main__":
    main()
