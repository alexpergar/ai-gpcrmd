"""
Module to analyze the conservation of loop segments in GPCR PDB structures.
"""


import json
from os.path import join as pjoin

import pandas as pd

from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.model import get_all_models
from alphagpcr.loops.loops_models import get_perc_segment_conserved
from alphagpcr.common.pdb import PDB
from alphagpcr.common.model import Model


def check_if_pdb_numbering_ok(model: Model, pdb: PDB, cfg: dict) -> bool:
    """
    Check if the Ballesteros-Weinstein numbering between a Model and a PDB
    match for the key conserved positions.
    Args:
        model (Model): The Model object.
        pdb (PDB): The PDB object.
        cfg (dict): The configuration dictionary.
    Returns:
        bool: True if the numbering is ok, False otherwise.
    """
    for bw in cfg["analysis"]["bw_to_check"]:
        model_resid = model.bw2resid(bw)
        pdb_resid = pdb.bw2resid(bw)
        # Skip if missing residue
        if None in (model_resid, pdb_resid):
            continue

        if model_resid != pdb_resid:
            return False

    return True


def get_gpcrdb_pdbs_json(uniprot_id: str, cfg: dict) -> list:
    """
    Get the associated PDBs to a Uniprot name from the GPCRdb JSON.
    Args:
        uniprot_id (str): The Uniprot ID of the receptor.
        cfg (dict): The configuration dictionary.
    Returns:
        list: A list of lists with PDB code, state and preferred chain.
    """
    json_path = f"{cfg['paths']['gpcrdb_structures_list']}/{uniprot_id}.json"
    with open(json_path, "r") as json_fh:
        entries = json.load(json_fh)

    # If its a single entry (dict), convert to list for the loop.
    if isinstance(entries, dict):
        entries = [entries]

    pdbs_info = [
        [ entry['pdb_code'],
          entry['state'].lower(),
          entry['preferred_chain'] ]
        for entry in entries ]

    return pdbs_info
    

def main():
    """
    Main function to analyze the conservation of loop segments in GPCR PDBs.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["loops"])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting loop segment conservation analysis in PDBs.")

    results = {
        "uniprot_id": [],
        "pdb_code": [],
        "state": [],
        "segment_name": [],
        "segment_length_original": [],
        "segment_length_trimmed": [],
        "perc_conserved": [],
    }

    for model in get_all_models():
        logger.info(f'Processing PDBs of model {model.get_uniprot_name()}...')

        uniprot_id = model.get_uniprot_id()
        pdb_entries = get_gpcrdb_pdbs_json(uniprot_id, cfg)
        if not pdb_entries:
            logger.info(f'\t[SKIP] No PDB entries found for {uniprot_id}.')
            continue

        for pdb_entry in pdb_entries:
            pdb_code, pdb_state, pdb_chain = pdb_entry

            try:
                pdb = PDB(uniprot_id, pdb_code)
                pdb_path = pdb.get_pdb_path()
            except FileNotFoundError as err:
                logger.info(f'\t[SKIP] Skipping PDB {pdb_code}: {err}')
                continue

            is_pdb_numbering_ok = check_if_pdb_numbering_ok(model, pdb, cfg)
            if not is_pdb_numbering_ok:
                logger.info(f'\t[SKIP] Skipping PDB {pdb_code}: BW numbering not correct.')
                continue

            for segment_name in cfg["analysis"]["segments"]:
                if segment_name not in model.get_segment_resids():
                    continue

                segment_resids = model.get_segment_resids()[segment_name]
                perc_conserved, n_residues_resolved = get_perc_segment_conserved(
                    pdb_path = pdb_path,
                    segment_resids = segment_resids,
                    gpcr_chain = pdb_chain)

                results["uniprot_id"].append(uniprot_id)
                results["pdb_code"].append(pdb_code)
                results["state"].append(pdb_state)
                results["segment_name"].append(segment_name)
                results["segment_length_original"].append(len(segment_resids))
                results["segment_length_trimmed"].append(n_residues_resolved)
                results["perc_conserved"].append(perc_conserved)


    outfile = pjoin(cfg["analysis"]["paths"]["pdbs_outfile"])
    write_results(outfile, results)
    logger.info(f"PDBs loop segment conservation results written to {outfile}.")


if __name__ == "__main__":
    main()

