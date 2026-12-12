"""
NPxxY microswitch (Microswitch 6) — initial model structures.

Measures the NPxxY metrics in the initial model structures only — the
``structure.pdb`` file that seeds each simulation, obtained per state via
``Model.get_pdb_path(state)``. This captures the starting-point geometry (a single
value per receptor per state) so it can be compared against the trajectory
distributions (npxxy.py) and the experimental references (npxxy_pdbs.py).

Metrics and residue conventions are identical to npxxy.py:
  chi1_753, chi2_753, Y753_D250_CA_dist, CzCz_distance.
BW 7.53 is required (receptor skipped entirely if absent); BW 2.50 and 5.58 are
optional — their metrics become NaN when absent. Residue identities at 7.53, 2.50
and 5.58 are stored so non-canonical residues can be filtered downstream.
"""

import logging
import os
from os.path import join as pjoin
from typing import Optional

import MDAnalysis as mda

from alphagpcr.common.model import Model, get_all_models
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.microswitches.npxxy.common import (
    calc_chi1,
    ca_ca_dist,
    select_npxxy_atoms,
)


# ── Core processing ───────────────────────────────────────────────────────────

def process_state(
    logger: logging.Logger,
    model: Model,
    state: str,
    resid_753: int,
    resname_753: str,
    resid_250: Optional[int],
    resname_250: Optional[str],
    resid_558: Optional[int],
    resname_558: Optional[str],
) -> Optional[dict]:
    """
    Measure NPxxY metrics in the initial model structure for one state.

    Returns a single record, or None if the structure is missing or the atom
    selection fails.
    """
    try:
        pdb_path = model.get_pdb_path(state)
    except FileNotFoundError as err:
        logger.warning(f"  {state}: {err} — skipping.")
        return None

    logger.info(f"  {state}")
    u = mda.Universe(pdb_path)
    try:
        chi1_N, chi1_CA, chi1_CB, chi1_CG, chi2_CD1, y753_CA, d250_CA, y753_CZ, y558_CZ = \
            select_npxxy_atoms(u, resid_753, resid_250, resid_558)
        record = {
            "uniprotid":         model.get_uniprot_id(),
            "state":             state,
            "resname_753":       resname_753,
            "resname_250":       resname_250,
            "resname_558":       resname_558,
            "chi1_753":          calc_chi1(chi1_N, chi1_CA, chi1_CB, chi1_CG),
            "chi2_753":          calc_chi1(chi1_CA, chi1_CB, chi1_CG, chi2_CD1),
            "Y753_D250_CA_dist": ca_ca_dist(y753_CA, d250_CA),
            "CzCz_distance":     ca_ca_dist(y753_CZ, y558_CZ),
        }
    except (mda.SelectionError, IndexError, ValueError) as err:
        logger.warning(f"  {state}: atom selection failed: {err} — skipping.")
        return None

    return record


def process_model(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
) -> list[dict]:
    """
    Process all states for a single class A GPCR model's initial structures.
    """
    resid_753 = model.bw2resid("7.53")

    if resid_753 is None:
        logger.warning(
            f"{model.get_uniprot_name()}: BW 7.53 not found in annotation, "
            f"skipping entirely."
        )
        return []

    resname_753 = model.get_resname(str(resid_753))
    resid_250   = model.bw2resid("2.50")
    resname_250 = model.get_resname(str(resid_250)) if resid_250 is not None else None
    resid_558   = model.bw2resid("5.58")
    resname_558 = model.get_resname(str(resid_558)) if resid_558 is not None else None

    logger.info(
        f"  7.53={resname_753}({resid_753})"
        + (f"  2.50={resname_250}({resid_250})" if resid_250 else "  2.50=absent")
        + (f"  5.58={resname_558}({resid_558})" if resid_558 else "  5.58=absent")
    )

    results = []
    for state in cfg["analysis"]["states"]:
        record = process_state(
            logger, model, state,
            resid_753, resname_753,
            resid_250, resname_250,
            resid_558, resname_558,
        )
        if record is not None:
            results.append(record)

    return results


def main() -> None:
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["npxxy"])

    outdir = cfg["analysis"]["paths"]["outdir"]
    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("Starting NPxxY (initial models) analysis.")

    all_results = []
    for model in get_all_models():
        if model.get_class() != "A":
            continue
        logger.info(f"Processing {model.get_uniprot_name()}.")
        all_results.extend(process_model(cfg, logger, model))

    outfile = pjoin(outdir, "npxxy_models.csv")
    write_results(outfile, all_results)
    logger.info(f"Done — {len(all_results)} rows written to {outfile}.")


if __name__ == "__main__":
    main()
