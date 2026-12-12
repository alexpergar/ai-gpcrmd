"""
Toggle Switch microswitch (Microswitch 3) — PDB structures.

Measures the same two metrics as toggle_switch.py but in experimental PDB structures,
enabling direct comparison between simulation ensembles and crystal/cryo-EM snapshots
in a state-dependent manner.

PDB-specific BW-to-resid mapping is used so that author residue numbering in each PDB
is handled correctly.  Residue identity columns (resname_648, resname_340) are included
so structures with non-canonical residues (Phe, etc.) at those positions can be
filtered downstream.
"""

import logging
import os
from os.path import join as pjoin
from typing import Optional

import MDAnalysis as mda

from alphagpcr.common.model import Model, get_all_models
from alphagpcr.common.pdb import PDB
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.loops.loops_pdbs import get_gpcrdb_pdbs_json
from alphagpcr.microswitches.toggle_switch.common import (
    calc_chi1,
    ring_centroid_to_cb,
    select_toggle_atoms,
)


# ── Per-PDB measurement ───────────────────────────────────────────────────────

def process_pdb(
    logger: logging.Logger,
    uniprot_id: str,
    pdb_code: str,
    state: str,
    chain: str,
) -> Optional[dict]:
    """
    Measure toggle switch metrics in a single PDB structure.

    Uses PDB-specific BW-to-resid mapping to handle author residue numbering offsets.
    Returns a result dict, or None if the structure should be skipped.
    """
    try:
        pdb = PDB(uniprot_id, pdb_code)
        pdb_path = pdb.get_pdb_path()
    except FileNotFoundError as err:
        logger.warning(f"  [{pdb_code}] {err} — skipping.")
        return None

    resid_648 = pdb.bw2resid("6.48")

    if resid_648 is None:
        logger.warning(
            f"  [{pdb_code}] BW 6.48 not resolved in this structure — skipping."
        )
        return None

    resname_648 = pdb.get_resname(str(resid_648))
    resid_340   = pdb.bw2resid("3.40")  # None OK
    resname_340 = pdb.get_resname(str(resid_340)) if resid_340 is not None else None

    u = mda.Universe(pdb_path)
    try:
        chi1_N, chi1_CA, chi1_CB, chi1_CG, chi2_CD1, ring_atoms, i340_CB = select_toggle_atoms(
            u, resid_648, resname_648, resid_340, chain=chain
        )
        chi1   = calc_chi1(chi1_N, chi1_CA, chi1_CB, chi1_CG)
        chi2   = calc_chi1(chi1_CA, chi1_CB, chi1_CG, chi2_CD1)
        w_dist = ring_centroid_to_cb(ring_atoms, i340_CB)
    except (mda.SelectionError, IndexError, ValueError) as err:
        logger.warning(f"  [{pdb_code}] Atom selection failed: {err} — skipping.")
        return None

    return {
        "uniprotid":      uniprot_id,
        "pdb_code":       pdb_code,
        "state":          state,
        "resname_648":    resname_648,
        "resname_340":    resname_340,
        "chi1_648":       chi1,
        "chi2_648":       chi2,
        "W648_I340_dist": w_dist,
    }


# ── Per-receptor processing ───────────────────────────────────────────────────

def process_model(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
) -> list[dict]:
    """
    Process all PDB structures associated with a single class A GPCR model.
    """
    uniprot_id = model.get_uniprot_id()

    if model.bw2resid("6.48") is None:
        logger.warning(
            f"{model.get_uniprot_name()}: BW 6.48 not found in annotation, "
            f"skipping entirely."
        )
        return []

    try:
        pdb_entries = get_gpcrdb_pdbs_json(uniprot_id, cfg)
    except FileNotFoundError:
        logger.warning(f"{model.get_uniprot_name()}: GPCRdb structures JSON not found, skipping.")
        return []

    if not pdb_entries:
        logger.info(f"{model.get_uniprot_name()}: no PDB entries in GPCRdb JSON.")
        return []

    results = []
    for pdb_code, state, chain in pdb_entries:
        logger.info(f"  [{pdb_code}] state={state} chain={chain}")
        record = process_pdb(logger, uniprot_id, pdb_code, state, chain)
        if record is not None:
            results.append(record)

    return results


def main() -> None:
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["toggle_switch"])

    outdir = cfg["analysis"]["paths"]["outdir"]
    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("Starting Toggle Switch (PDBs) analysis.")

    all_results = []
    for model in get_all_models():
        if model.get_class() != "A":
            continue
        logger.info(f"Processing {model.get_uniprot_name()}.")
        all_results.extend(process_model(cfg, logger, model))

    outfile = pjoin(outdir, "toggle_switch_pdbs.csv")
    write_results(outfile, all_results)
    logger.info(f"Done — {len(all_results)} rows written to {outfile}.")


if __name__ == "__main__":
    main()
