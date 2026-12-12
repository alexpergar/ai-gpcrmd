"""
Ionic lock microswitch analysis (Microswitch 1) — MD simulations.

Measures the R3.50 - E6.30 distance over MD trajectories for all class A GPCRs.
Two complementary metrics are reported per frame:

  min_NO_distance : minimum heavy-atom distance between the guanidinium N atoms
                    of R3.50 (NE, NH1, NH2) and the carboxylate O atoms of E/D 6.30
                    (OE1/OE2 for GLU, OD1/OD2 for ASP). Captures salt-bridge geometry.

  CbCb_distance   : Cβ-Cβ distance between R3.50 and E6.30. Rotation-insensitive
                    marker for TM3-TM6 separation (Dror et al. 2009, PNAS).

Receptors whose residue 6.30 is not ASP or GLU cannot form the canonical ionic lock.
For those, a single sentinel row per (uniprotid, state, replicate) is written with
has_ionic_lock=False and NaN distances so they remain visible in the output dataset.
"""

import logging
import os
from os.path import join as pjoin

import MDAnalysis as mda

from alphagpcr.common.model import Model, get_all_models
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.microswitches.ionic_lock.common import (
    get_o_atom_names,
    select_ionic_lock_atoms,
    compute_ionic_lock_distances,
)


def process_replicate(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
    state: str,
    replicate: int,
    resid_350: int,
    resid_630: int,
    o_atoms: str,
) -> list[dict]:
    """
    Process a single replicate: load trajectory, measure ionic lock distances per frame.

    Args:
        cfg: Configuration dictionary.
        logger: Logger instance.
        model: GPCR model being processed.
        state: Simulation state ('active' or 'inactive').
        replicate: Replicate number.
        resid_350: Sequence residue number for BW 3.50 (R3.50).
        resid_630: Sequence residue number for BW 6.30 (E/D 6.30).
        o_atoms: Space-separated carboxylate oxygen atom names for residue 6.30.

    Returns:
        List of per-frame records with min_NO_distance and CbCb_distance.
    """
    psf = model.get_psf_path(state)
    traj = model.get_traj_path(state, replicate)

    if not os.path.exists(psf) or not os.path.exists(traj):
        logger.warning(
            f"{model.get_uniprot_name()} {state} rep{replicate}: "
            f"simulation files not found, skipping."
        )
        return []

    logger.info(f"  {state} replicate {replicate}")
    stride = cfg["analysis"]["stride"]
    u = mda.Universe(psf, traj, in_memory=True, in_memory_step=stride)
    r350_N, e630_O, r350_CB, e630_CB = select_ionic_lock_atoms(
        u, resid_350, resid_630, o_atoms
    )

    if not all(len(g) > 0 for g in (r350_N, e630_O, r350_CB, e630_CB)):
        logger.warning(
            f"{model.get_uniprot_name()} {state} rep{replicate}: "
            f"atom selection returned empty group (resid 3.50={resid_350}, "
            f"6.30={resid_630}, o_atoms={o_atoms}) — skipping replicate."
        )
        return []

    results = []
    for ts in u.trajectory:
        min_no, cb_cb = compute_ionic_lock_distances(r350_N, e630_O, r350_CB, e630_CB)
        results.append({
            "uniprotid": model.get_uniprot_id(),
            "state": state,
            "replicate": replicate,
            "frame": ts.frame,
            "has_ionic_lock": True,
            "min_NO_distance": min_no,
            "CbCb_distance": cb_cb,
        })

    return results


def process_model(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
) -> list[dict]:
    """
    Process a single class A GPCR model.

    Checks whether residue 6.30 is ASP or GLU. If not, writes sentinel NaN rows
    for every (state, replicate) combination. Otherwise runs per-frame measurements.

    Args:
        cfg: Configuration dictionary.
        logger: Logger instance.
        model: GPCR model to process.

    Returns:
        List of result records to be appended to the global output.
    """
    resid_350 = model.bw2resid("3.50")
    resid_630 = model.bw2resid("6.30")

    if resid_350 is None or resid_630 is None:
        logger.warning(
            f"{model.get_uniprot_name()}: BW position 3.50 or 6.30 not found in "
            f"annotation, skipping entirely."
        )
        return []

    resname_630 = model.get_resname(str(resid_630))
    o_atoms = get_o_atom_names(resname_630)
    has_lock = o_atoms is not None

    states = cfg["analysis"]["states"]
    replicates = cfg["analysis"]["replicates"]

    if not has_lock:
        logger.warning(
            f"{model.get_uniprot_name()}: residue 6.30 is {resname_630} "
            f"(not ASP/GLU) — ionic lock absent, writing NaN sentinel rows."
        )
        return [
            {
                "uniprotid": model.get_uniprot_id(),
                "state": state,
                "replicate": replicate,
                "frame": None,
                "has_ionic_lock": False,
                "min_NO_distance": None,
                "CbCb_distance": None,
            }
            for state in states
            for replicate in replicates
        ]

    results = []
    for state in states:
        for replicate in replicates:
            results.extend(
                process_replicate(
                    cfg, logger, model, state, replicate,
                    resid_350, resid_630, o_atoms,
                )
            )

    return results


def main() -> None:
    """
    Main entry point: iterate over all class A GPCR models and measure the ionic lock.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["ionic_lock"])

    outdir = cfg["analysis"]["paths"]["outdir"]
    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("Starting ionic lock (simulations) analysis.")

    all_results = []
    for model in get_all_models():
        if model.get_class() != "A":
            continue
        logger.info(f"Processing {model.get_uniprot_name()}.")
        all_results.extend(process_model(cfg, logger, model))

    outfile = pjoin(outdir, "ionic_lock.csv")
    write_results(outfile, all_results)
    logger.info(f"Done — {len(all_results)} rows written to {outfile}.")


if __name__ == "__main__":
    main()
