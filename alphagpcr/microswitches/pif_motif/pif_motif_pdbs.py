"""
PIF motif microswitch (Microswitch 4) — PDB structures.

Measures the same six inter-residue distances as pif_motif.py but in
experimental PDB structures, enabling direct comparison between simulation
ensembles and crystal/cryo-EM snapshots.

PDB-specific BW-to-resid mapping is used so that author residue numbering in
each PDB is handled correctly.  Residue identity columns (resname_340,
resname_550, resname_644) are included for downstream filtering (V3.40,
L6.44, etc.).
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
from alphagpcr.microswitches.pif_motif.common import (
    ca_ca_dist,
    sc_com_dist,
    select_pif_atoms,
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
    Measure PIF motif metrics in a single PDB structure.

    Uses PDB-specific BW-to-resid mapping to handle author residue numbering.
    Returns a result dict, or None if the structure should be skipped.
    """
    try:
        pdb = PDB(uniprot_id, pdb_code)
        pdb_path = pdb.get_pdb_path()
    except FileNotFoundError as err:
        logger.warning(f"  [{pdb_code}] {err} — skipping.")
        return None

    resid_644 = pdb.bw2resid("6.44")
    if resid_644 is None:
        logger.warning(
            f"  [{pdb_code}] BW 6.44 not resolved in this structure — skipping."
        )
        return None

    resname_644 = pdb.get_resname(str(resid_644))
    resid_340   = pdb.bw2resid("3.40")
    resname_340 = pdb.get_resname(str(resid_340)) if resid_340 is not None else None
    resid_550   = pdb.bw2resid("5.50")
    resname_550 = pdb.get_resname(str(resid_550)) if resid_550 is not None else None

    u = mda.Universe(pdb_path)
    try:
        i340_CA, i340_SC, p550_CA, p550_SC, f644_CA, f644_SC = select_pif_atoms(
            u, resid_340, resid_550, resid_644, chain=chain,
        )
        i340_f644_ca  = ca_ca_dist(i340_CA, f644_CA)
        i340_f644_com = sc_com_dist(i340_SC, f644_SC)
        p550_i340_ca  = ca_ca_dist(p550_CA, i340_CA)
        p550_i340_com = sc_com_dist(p550_SC, i340_SC)
        p550_f644_ca  = ca_ca_dist(p550_CA, f644_CA)
        p550_f644_com = sc_com_dist(p550_SC, f644_SC)
    except (mda.SelectionError, IndexError, ValueError) as err:
        logger.warning(f"  [{pdb_code}] Atom selection failed: {err} — skipping.")
        return None

    return {
        "uniprotid":          uniprot_id,
        "pdb_code":           pdb_code,
        "state":              state,
        "resname_340":        resname_340,
        "resname_550":        resname_550,
        "resname_644":        resname_644,
        "I340_F644_CA_dist":  i340_f644_ca,
        "I340_F644_COM_dist": i340_f644_com,
        "P550_I340_CA_dist":  p550_i340_ca,
        "P550_I340_COM_dist": p550_i340_com,
        "P550_F644_CA_dist":  p550_f644_ca,
        "P550_F644_COM_dist": p550_f644_com,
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

    if model.bw2resid("6.44") is None:
        logger.warning(
            f"{model.get_uniprot_name()}: BW 6.44 not found in annotation, "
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
    cfg = load_analysis_config(cfg, cfg["configs"]["pif_motif"])

    outdir = cfg["analysis"]["paths"]["outdir"]
    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("Starting PIF motif (PDBs) analysis.")

    all_results = []
    for model in get_all_models():
        if model.get_class() != "A":
            continue
        logger.info(f"Processing {model.get_uniprot_name()}.")
        all_results.extend(process_model(cfg, logger, model))

    outfile = pjoin(outdir, "pif_motif_pdbs.csv")
    write_results(outfile, all_results)
    logger.info(f"Done — {len(all_results)} rows written to {outfile}.")


if __name__ == "__main__":
    main()
