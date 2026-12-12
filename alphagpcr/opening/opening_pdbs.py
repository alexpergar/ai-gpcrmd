"""
Analyzes intracellular opening distances in experimental GPCR structures.

Same geometry as opening.py, but measured on the experimentally resolved
structures of all classes, so they can be placed on the conformational
landscape spanned by the simulations. Produces one row per PDB structure.

Structures and their state and preferred chain are taken from the GPCRdb
structures list (all_structures.json). Residue numbers come from the
PDB-specific GPCRdb residue annotation. Structures whose PDB file or annotation
is missing are skipped and logged. Residues that are not resolved give None
distances.
"""


import json
import logging
from collections import Counter
from os.path import join as pjoin

import MDAnalysis as mda

from alphagpcr.activation.activation_pdbs import load_entry_name_to_uniprot
from alphagpcr.common.pdb import PDB
from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.opening.opening import (
    get_opening_bw_for_class,
    map_bw_to_atoms,
    compute_pairwise_distances,
)


def check_residue_names(
    logger: logging.Logger,
    pdb: PDB,
    bw2atom: dict,
    ) -> dict:
    """
    Discard the atoms whose residue name does not match the annotation, so a
    wrong chain or numbering mapping cannot pass silently.

    Args:
        logger (logging.Logger): Logger for logging information.
        pdb (PDB): The PDB structure being processed.
        bw2atom (dict): Mapping of BW residue numbers to CA atoms (or None).

    Returns:
        dict: The same mapping, with mismatching atoms set to None.
    """
    checked = {}
    for bw, atom in bw2atom.items():
        if atom is not None:
            resid = pdb.bw2resid(bw)
            expected = pdb.get_resname(resid)
            if atom.resname != expected:
                logger.warning(
                    f"[{pdb.get_pdb_code()}] Residue {resid} (BW {bw}) is "
                    f"{atom.resname} in the structure but {expected} in the "
                    f"annotation. Discarding it.")
                atom = None
        checked[bw] = atom
    return checked


def process_entry(
    cfg: dict,
    logger: logging.Logger,
    entry: dict,
    uniprot_id: str,
    ) -> tuple[dict | None, str | None]:
    """
    Measure the opening distances in a single PDB structure.

    Args:
        cfg (dict): Configuration dictionary with analysis parameters.
        logger (logging.Logger): Logger for logging information.
        entry (dict): GPCRdb entry of the structure.
        uniprot_id (str): UniProt ID of the receptor.

    Returns:
        tuple[dict | None, str | None]: The result record and None, or None
          and the reason why the structure was skipped.
    """
    pdb_code = entry["pdb_code"].lower()
    chain = entry["preferred_chain"]

    try:
        pdb = PDB(uniprot_id, pdb_code)
        pdb_path = pdb.get_pdb_path()
    except FileNotFoundError as err:
        logger.warning(f"[{pdb_code}] {err}. Skipping.")
        return None, "missing file"

    opening_bw = get_opening_bw_for_class(cfg, pdb.get_class())
    if not opening_bw:
        logger.info(
            f"[{pdb_code}] Class {pdb.get_class()} has no opening residues. "
            f"Skipping.")
        return None, "class without opening residues"

    u = mda.Universe(pdb_path)
    bw2atom = map_bw_to_atoms(pdb, u, opening_bw, chain=chain)
    bw2atom = check_residue_names(logger, pdb, bw2atom)

    missing = [bw for bw, atom in bw2atom.items() if atom is None]
    if missing:
        logger.info(f"[{pdb_code}] Residues not available: {missing}.")

    record = {
        "uniprotid": uniprot_id,
        "protein": entry["protein"],
        "pdb_code": pdb_code,
        "chain": chain,
        "class": pdb.get_class(),
        "state": entry["state"].lower(),
        "resolution": entry["resolution"],
        "method": entry["type"],
    }
    record.update(compute_pairwise_distances(bw2atom, opening_bw))
    return record, None


def main() -> None:
    """
    Main function to perform the intracellular opening analysis on the PDBs.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["opening"])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting intracellular opening analysis on PDBs.")

    with open(cfg["analysis"]["paths"]["structures_json"], "r") as json_fh:
        entries = json.load(json_fh)
    name2uniprot = load_entry_name_to_uniprot(cfg)
    logger.info(f"Found {len(entries)} structures.")

    results = []
    skipped = Counter()

    for entry in entries:
        uniprot_id = name2uniprot.get(entry["protein"])
        if uniprot_id is None:
            logger.warning(
                f"[{entry['pdb_code'].lower()}] Receptor {entry['protein']} "
                f"not in the GPCR list. Skipping.")
            skipped["receptor not in list"] += 1
            continue

        record, reason = process_entry(cfg, logger, entry, uniprot_id)
        if record is None:
            skipped[reason] += 1
        else:
            results.append(record)

    logger.info(
        f"Measured {len(results)} structures, skipped {sum(skipped.values())}: "
        f"{dict(skipped)}.")

    outfile = pjoin(cfg["analysis"]["paths"]["outdir"], "opening_pdbs.csv")
    write_results(outfile, results)
    logger.info(f"PDBs intracellular opening results written to {outfile}.")


if __name__ == "__main__":
    main()
