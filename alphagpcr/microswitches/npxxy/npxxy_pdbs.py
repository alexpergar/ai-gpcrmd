"""
NPxxY microswitch (Microswitch 6) — PDB structures.

Measures the same two metrics as npxxy.py but in experimental PDB structures,
enabling direct comparison between simulation ensembles and crystal/cryo-EM
snapshots in a state-dependent manner.

PDB-specific BW-to-resid mapping is used so that author residue numbering in
each PDB is handled correctly.  Residue identity columns (resname_753, resname_250,
resname_558) are included so structures with non-canonical residues (F7.53, F5.58,
etc.) can be filtered downstream.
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
from alphagpcr.microswitches.npxxy.common import (
    calc_chi1,
    ca_ca_dist,
    select_npxxy_atoms,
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
    Measure NPxxY metrics in a single PDB structure.

    Uses PDB-specific BW-to-resid mapping to handle author residue numbering.
    Returns a result dict, or None if the structure should be skipped.
    """
    try:
        pdb = PDB(uniprot_id, pdb_code)
        pdb_path = pdb.get_pdb_path()
    except FileNotFoundError as err:
        logger.warning(f"  [{pdb_code}] {err} — skipping.")
        return None

    resid_753 = pdb.bw2resid("7.53")
    if resid_753 is None:
        logger.warning(
            f"  [{pdb_code}] BW 7.53 not resolved in this structure — skipping."
        )
        return None

    resname_753 = pdb.get_resname(str(resid_753))
    resid_250   = pdb.bw2resid("2.50")
    resname_250 = pdb.get_resname(str(resid_250)) if resid_250 is not None else None
    resid_558   = pdb.bw2resid("5.58")
    resname_558 = pdb.get_resname(str(resid_558)) if resid_558 is not None else None

    u = mda.Universe(pdb_path)
    try:
        chi1_N, chi1_CA, chi1_CB, chi1_CG, chi2_CD1, y753_CA, d250_CA, y753_CZ, y558_CZ = \
            select_npxxy_atoms(u, resid_753, resid_250, resid_558, chain=chain)
        chi1_val  = calc_chi1(chi1_N, chi1_CA, chi1_CB, chi1_CG)
        chi2_val  = calc_chi1(chi1_CA, chi1_CB, chi1_CG, chi2_CD1)
        dist_val  = ca_ca_dist(y753_CA, d250_CA)
        czcz_val  = ca_ca_dist(y753_CZ, y558_CZ)
    except (mda.SelectionError, IndexError, ValueError) as err:
        logger.warning(f"  [{pdb_code}] Atom selection failed: {err} — skipping.")
        return None

    return {
        "uniprotid":         uniprot_id,
        "pdb_code":          pdb_code,
        "state":             state,
        "resname_753":       resname_753,
        "resname_250":       resname_250,
        "resname_558":       resname_558,
        "chi1_753":          chi1_val,
        "chi2_753":          chi2_val,
        "Y753_D250_CA_dist": dist_val,
        "CzCz_distance":     czcz_val,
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

    if model.bw2resid("7.53") is None:
        logger.warning(
            f"{model.get_uniprot_name()}: BW 7.53 not found in annotation, "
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
    cfg = load_analysis_config(cfg, cfg["configs"]["npxxy"])

    outdir = cfg["analysis"]["paths"]["outdir"]
    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("Starting NPxxY (PDBs) analysis.")

    all_results = []
    for model in get_all_models():
        if model.get_class() != "A":
            continue
        logger.info(f"Processing {model.get_uniprot_name()}.")
        all_results.extend(process_model(cfg, logger, model))

    outfile = pjoin(outdir, "npxxy_pdbs.csv")
    write_results(outfile, all_results)
    logger.info(f"Done — {len(all_results)} rows written to {outfile}.")


if __name__ == "__main__":
    main()
