"""
Ionic lock microswitch analysis (Microswitch 1) — PDB structures.

Measures the R3.50 – E6.30 ionic lock distances in experimental PDB structures
for all class A GPCRs. Complements ionic_lock.py (MD simulations) and uses
the same two metrics so simulation and crystal values can be directly compared:

  min_NO_distance : minimum heavy-atom distance between R3.50 {NE,NH1,NH2}
                    and E/D 6.30 {OE1,OE2 or OD1,OD2}. Captures salt-bridge geometry.

  CbCb_distance   : Cβ–Cβ distance. Rotation-insensitive TM3–TM6 separation
                    marker (Dror et al. 2009, PNAS).

PDB state ('active', 'inactive', etc.) comes directly from the GPCRdb metadata.

Receptors whose residue 6.30 is not ASP or GLU are recorded with a single sentinel
row (has_ionic_lock=False, NaN distances). Individual PDBs where the relevant
residues are not resolved are skipped and logged.
"""

import logging
import os
from os.path import join as pjoin

import MDAnalysis as mda

from alphagpcr.common.model import Model, get_all_models
from alphagpcr.common.pdb import PDB
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.loops.loops_pdbs import get_gpcrdb_pdbs_json
from alphagpcr.microswitches.ionic_lock.common import (
    get_o_atom_names,
    select_ionic_lock_atoms,
    compute_ionic_lock_distances,
)


def process_pdb(
    logger: logging.Logger,
    model: Model,
    pdb_code: str,
    state: str,
    chain: str,
    o_atoms: str,
) -> dict | None:
    """
    Measure ionic lock distances in a single PDB structure.

    Uses PDB-specific BW-to-resid mapping so that author residue numbering in the
    PDB file is handled correctly regardless of any offset from the model numbering.

    Args:
        logger: Logger instance.
        model: Receptor model (used for logging and uniprot_id).
        pdb_code: Four-letter PDB code (case-insensitive).
        state: Activation state label from GPCRdb ('active', 'inactive', ...).
        chain: Preferred GPCR chain ID in this PDB.
        o_atoms: Carboxylate oxygen atom names ('OE1 OE2' or 'OD1 OD2').

    Returns:
        Result dict, or None if the structure should be skipped.
    """
    uniprot_id = model.get_uniprot_id()

    try:
        pdb = PDB(uniprot_id, pdb_code)
        pdb_path = pdb.get_pdb_path()
    except FileNotFoundError as err:
        logger.warning(f"  [{pdb_code}] {err} — skipping.")
        return None

    pdb_resid_350 = pdb.bw2resid("3.50")
    pdb_resid_630 = pdb.bw2resid("6.30")

    if pdb_resid_350 is None or pdb_resid_630 is None:
        logger.warning(
            f"  [{pdb_code}] BW 3.50 or 6.30 not resolved in this structure — skipping."
        )
        return None

    u = mda.Universe(pdb_path)
    try:
        r350_N, e630_O, r350_CB, e630_CB = select_ionic_lock_atoms(
            u, pdb_resid_350, pdb_resid_630, o_atoms, chain=chain
        )
        min_no, cb_cb = compute_ionic_lock_distances(r350_N, e630_O, r350_CB, e630_CB)
    except (mda.SelectionError, IndexError, ValueError) as err:
        logger.warning(f"  [{pdb_code}] Atom selection failed: {err} — skipping.")
        return None

    return {
        "uniprotid": uniprot_id,
        "pdb_code": pdb_code,
        "state": state,
        "has_ionic_lock": True,
        "min_NO_distance": min_no,
        "CbCb_distance": cb_cb,
    }


def process_model(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
) -> list[dict]:
    """
    Process all PDB structures for a single class A GPCR model.

    Args:
        cfg: Configuration dictionary.
        logger: Logger instance.
        model: GPCR model to process.

    Returns:
        List of result records to be appended to the global output.
    """
    uniprot_id = model.get_uniprot_id()

    resid_630 = model.bw2resid("6.30")
    if model.bw2resid("3.50") is None or resid_630 is None:
        logger.warning(
            f"{model.get_uniprot_name()}: BW 3.50 or 6.30 not found in "
            f"annotation, skipping entirely."
        )
        return []

    resname_630 = model.get_resname(str(resid_630))
    o_atoms = get_o_atom_names(resname_630)
    has_lock = o_atoms is not None

    if not has_lock:
        logger.warning(
            f"{model.get_uniprot_name()}: residue 6.30 is {resname_630} "
            f"(not ASP/GLU) — ionic lock absent, writing NaN sentinel row."
        )
        return [{
            "uniprotid": uniprot_id,
            "pdb_code": None,
            "state": None,
            "has_ionic_lock": False,
            "min_NO_distance": None,
            "CbCb_distance": None,
        }]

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
        record = process_pdb(logger, model, pdb_code, state, chain, o_atoms)
        if record is not None:
            results.append(record)

    return results


def main() -> None:
    """
    Main entry point: iterate over all class A GPCR models and measure the ionic lock
    in their associated PDB structures.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["ionic_lock"])

    outdir = cfg["analysis"]["paths"]["outdir"]
    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("Starting ionic lock (PDBs) analysis.")

    all_results = []
    for model in get_all_models():
        if model.get_class() != "A":
            continue
        logger.info(f"Processing {model.get_uniprot_name()}.")
        all_results.extend(process_model(cfg, logger, model))

    outfile = pjoin(outdir, "ionic_lock_pdbs.csv")
    write_results(outfile, all_results)
    logger.info(f"Done — {len(all_results)} rows written to {outfile}.")


if __name__ == "__main__":
    main()
