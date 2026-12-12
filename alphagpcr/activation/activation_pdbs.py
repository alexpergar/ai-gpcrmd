"""
Activation analysis for experimental class A GPCR structures.

Measures the same activation distance used for the models (CA-CA distance
between BW 2.46 and 6.37, see activation.py) on the experimentally resolved
class A structures, so we can check whether they follow the same trend.

Structures and their class, state and preferred chain are taken from the
GPCRdb structures list (all_structures.json). Residue numbers come from the
PDB-specific GPCRdb residue annotation. Structures whose PDB file, annotation
or residues are missing are skipped and logged.
"""


import csv
import json
import logging
from collections import Counter
from os.path import join as pjoin

import MDAnalysis as mda
from MDAnalysis.core.groups import Atom

from alphagpcr.activation.activation import measure_distance
from alphagpcr.common.pdb import PDB
from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config


def load_class_a_entries(cfg: dict) -> list[dict]:
    """
    Load the class A entries from the GPCRdb structures list.

    Args:
        cfg (dict): Configuration dictionary with analysis parameters.

    Returns:
        list[dict]: GPCRdb entries of class A structures.
    """
    with open(cfg["analysis"]["paths"]["structures_json"], "r") as json_fh:
        entries = json.load(json_fh)

    return [entry for entry in entries if entry["class"].startswith("Class A")]


def load_entry_name_to_uniprot(cfg: dict) -> dict:
    """
    Map GPCRdb/UniProt entry names (e.g. 'adrb2_human') to UniProt IDs.

    Args:
        cfg (dict): Configuration dictionary.

    Returns:
        dict: Mapping of entry name to UniProt ID.
    """
    name2uniprot = {}
    with open(cfg["paths"]["gpcr_list"], "r") as fh:
        for row in csv.DictReader(fh):
            name2uniprot.setdefault(row["gpcrdb_name"], row["uniprotid"])
            name2uniprot[row["uniprot_name"]] = row["uniprotid"]

    return name2uniprot


def select_ca(u: mda.Universe, chain: str, resid: int) -> Atom:
    """
    Select the alpha carbon of a residue in a given chain.

    Args:
        u (mda.Universe): MDAnalysis Universe with the structure.
        chain (str): Chain ID of the receptor.
        resid (int): Residue number.

    Returns:
        Atom: The alpha carbon atom (first one if there are altlocs).
    """
    return u.select_atoms(
        f"chainID {chain} and protein and name CA and resid {resid}")[0]


def process_entry(
    cfg: dict,
    logger: logging.Logger,
    entry: dict,
    uniprot_id: str,
    ) -> tuple[dict | None, str | None]:
    """
    Measure the activation distance in a single PDB structure.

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
    bw1, bw2 = cfg["analysis"]["activation_residues"]["A"]

    try:
        pdb = PDB(uniprot_id, pdb_code)
        pdb_path = pdb.get_pdb_path()
    except FileNotFoundError as err:
        logger.warning(f"[{pdb_code}] {err}. Skipping.")
        return None, "missing file"

    resid1 = pdb.bw2resid(bw1)
    resid2 = pdb.bw2resid(bw2)
    if resid1 is None or resid2 is None:
        logger.warning(
            f"[{pdb_code}] BW {bw1} or {bw2} not in annotation. Skipping.")
        return None, "residue not annotated"

    u = mda.Universe(pdb_path)
    try:
        sel1 = select_ca(u, chain, resid1)
        sel2 = select_ca(u, chain, resid2)
    except (mda.SelectionError, IndexError) as err:
        logger.warning(
            f"[{pdb_code}] Could not select CA of residues {resid1}/{resid2} "
            f"in chain {chain}. Skipping. Error: {err}")
        return None, "residue not resolved"

    # Check the structure numbering matches the annotation.
    for sel, resid in ((sel1, resid1), (sel2, resid2)):
        expected = pdb.get_resname(resid)
        if sel.resname != expected:
            logger.warning(
                f"[{pdb_code}] Residue {resid} is {sel.resname} in the "
                f"structure but {expected} in the annotation. Skipping.")
            return None, "residue name mismatch"

    record = {
        "uniprotid": uniprot_id,
        "protein": entry["protein"],
        "pdb_code": pdb_code,
        "chain": chain,
        "state": entry["state"].lower(),
        "resolution": entry["resolution"],
        "method": entry["type"],
        "distance": measure_distance(sel1, sel2),
    }
    return record, None


def main() -> None:
    """
    Main function to perform the activation analysis on the class A PDBs.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["activation"])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting activation analysis on class A PDBs.")

    entries = load_class_a_entries(cfg)
    name2uniprot = load_entry_name_to_uniprot(cfg)
    logger.info(f"Found {len(entries)} class A structures.")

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

    outfile = pjoin(cfg["analysis"]["paths"]["outdir"], "activation_pdbs.csv")
    write_results(outfile, results)
    logger.info(f"PDBs activation results written to {outfile}.")


if __name__ == "__main__":
    main()
