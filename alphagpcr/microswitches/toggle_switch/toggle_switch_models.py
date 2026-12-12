"""
Toggle Switch microswitch (Microswitch 3) — initial model structures.

Measures the W6.48 (CWxP motif) metrics in the initial model structures only —
the ``structure.pdb`` file that seeds each simulation, obtained per state via
``Model.get_pdb_path(state)``. This captures the starting-point geometry (a single
value per receptor per state) so it can be compared against the trajectory
distributions (toggle_switch.py) and the experimental references
(toggle_switch_pdbs.py).

Metrics and residue conventions are identical to toggle_switch.py:
  chi1_648, chi2_648, W648_I340_dist.
BW 6.48 is required (receptor skipped entirely if absent); BW 3.40 is optional —
W648_I340_dist becomes NaN if absent. Residue identities at 6.48 and 3.40 are
stored so non-canonical residues can be filtered downstream.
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
from alphagpcr.microswitches.toggle_switch.common import (
    calc_chi1,
    ring_centroid_to_cb,
    select_toggle_atoms,
)


# ── Core processing ───────────────────────────────────────────────────────────

def process_state(
    logger: logging.Logger,
    model: Model,
    state: str,
    resid_648: int,
    resname_648: str,
    resid_340: Optional[int],
    resname_340: Optional[str],
) -> Optional[dict]:
    """
    Measure toggle switch metrics in the initial model structure for one state.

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
        chi1_N, chi1_CA, chi1_CB, chi1_CG, chi2_CD1, ring_atoms, i340_CB = \
            select_toggle_atoms(u, resid_648, resname_648, resid_340)
        record = {
            "uniprotid":      model.get_uniprot_id(),
            "state":          state,
            "resname_648":    resname_648,
            "resname_340":    resname_340,
            "chi1_648":       calc_chi1(chi1_N, chi1_CA, chi1_CB, chi1_CG),
            "chi2_648":       calc_chi1(chi1_CA, chi1_CB, chi1_CG, chi2_CD1),
            "W648_I340_dist": ring_centroid_to_cb(ring_atoms, i340_CB),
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
    resid_648 = model.bw2resid("6.48")

    if resid_648 is None:
        logger.warning(
            f"{model.get_uniprot_name()}: BW 6.48 not found in annotation, "
            f"skipping entirely."
        )
        return []

    resname_648 = model.get_resname(str(resid_648))
    resid_340   = model.bw2resid("3.40")  # None is OK — distance becomes NaN
    resname_340 = model.get_resname(str(resid_340)) if resid_340 is not None else None

    logger.info(
        f"  6.48={resname_648}({resid_648})"
        + (f"  3.40={resname_340}({resid_340})" if resid_340 else "  3.40=absent")
    )

    results = []
    for state in cfg["analysis"]["states"]:
        record = process_state(
            logger, model, state,
            resid_648, resname_648, resid_340, resname_340,
        )
        if record is not None:
            results.append(record)

    return results


def main() -> None:
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["toggle_switch"])

    outdir = cfg["analysis"]["paths"]["outdir"]
    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("Starting Toggle Switch (initial models) analysis.")

    all_results = []
    for model in get_all_models():
        if model.get_class() != "A":
            continue
        logger.info(f"Processing {model.get_uniprot_name()}.")
        all_results.extend(process_model(cfg, logger, model))

    outfile = pjoin(outdir, "toggle_switch_models.csv")
    write_results(outfile, all_results)
    logger.info(f"Done — {len(all_results)} rows written to {outfile}.")


if __name__ == "__main__":
    main()
