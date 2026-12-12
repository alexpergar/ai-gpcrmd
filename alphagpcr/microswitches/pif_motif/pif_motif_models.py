"""
PIF motif microswitch (Microswitch 4) — initial model structures.

Measures the PIF connector triad distances (P5.50 / I3.40 / F6.44) in the initial
model structures only — the ``structure.pdb`` file that seeds each simulation,
obtained per state via ``Model.get_pdb_path(state)``. This captures the
starting-point geometry (a single value per receptor per state) so it can be
compared against the trajectory distributions (pif_motif.py) and the experimental
references (pif_motif_pdbs.py).

Metrics and residue conventions are identical to pif_motif.py:
  I340_F644_CA/COM_dist, P550_I340_CA/COM_dist, P550_F644_CA/COM_dist.
BW 6.44 is required (receptor skipped entirely if absent); BW 3.40 and 5.50 are
optional — their metrics become NaN when absent. Residue identities at 3.40, 5.50
and 6.44 are stored so non-canonical residues can be filtered downstream.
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
from alphagpcr.microswitches.pif_motif.common import (
    ca_ca_dist,
    sc_com_dist,
    select_pif_atoms,
)


# ── Core processing ───────────────────────────────────────────────────────────

def process_state(
    logger: logging.Logger,
    model: Model,
    state: str,
    resid_340: Optional[int],
    resname_340: Optional[str],
    resid_550: Optional[int],
    resname_550: Optional[str],
    resid_644: int,
    resname_644: str,
) -> Optional[dict]:
    """
    Measure PIF motif metrics in the initial model structure for one state.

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
        i340_CA, i340_SC, p550_CA, p550_SC, f644_CA, f644_SC = select_pif_atoms(
            u, resid_340, resid_550, resid_644
        )
        record = {
            "uniprotid":          model.get_uniprot_id(),
            "state":              state,
            "resname_340":        resname_340,
            "resname_550":        resname_550,
            "resname_644":        resname_644,
            "I340_F644_CA_dist":  ca_ca_dist(i340_CA, f644_CA),
            "I340_F644_COM_dist": sc_com_dist(i340_SC, f644_SC),
            "P550_I340_CA_dist":  ca_ca_dist(p550_CA, i340_CA),
            "P550_I340_COM_dist": sc_com_dist(p550_SC, i340_SC),
            "P550_F644_CA_dist":  ca_ca_dist(p550_CA, f644_CA),
            "P550_F644_COM_dist": sc_com_dist(p550_SC, f644_SC),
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
    resid_644 = model.bw2resid("6.44")

    if resid_644 is None:
        logger.warning(
            f"{model.get_uniprot_name()}: BW 6.44 not found in annotation, "
            f"skipping entirely."
        )
        return []

    resname_644 = model.get_resname(str(resid_644))
    resid_340   = model.bw2resid("3.40")
    resname_340 = model.get_resname(str(resid_340)) if resid_340 is not None else None
    resid_550   = model.bw2resid("5.50")
    resname_550 = model.get_resname(str(resid_550)) if resid_550 is not None else None

    logger.info(
        f"  6.44={resname_644}({resid_644})"
        + (f"  3.40={resname_340}({resid_340})" if resid_340 else "  3.40=absent")
        + (f"  5.50={resname_550}({resid_550})" if resid_550 else "  5.50=absent")
    )

    results = []
    for state in cfg["analysis"]["states"]:
        record = process_state(
            logger, model, state,
            resid_340, resname_340,
            resid_550, resname_550,
            resid_644, resname_644,
        )
        if record is not None:
            results.append(record)

    return results


def main() -> None:
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["pif_motif"])

    outdir = cfg["analysis"]["paths"]["outdir"]
    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("Starting PIF motif (initial models) analysis.")

    all_results = []
    for model in get_all_models():
        if model.get_class() != "A":
            continue
        logger.info(f"Processing {model.get_uniprot_name()}.")
        all_results.extend(process_model(cfg, logger, model))

    outfile = pjoin(outdir, "pif_motif_models.csv")
    write_results(outfile, all_results)
    logger.info(f"Done — {len(all_results)} rows written to {outfile}.")


if __name__ == "__main__":
    main()
