"""
Script to align PDB structures to each other and calculate RMSD values of the
different segments (TM and loops) using UCSF Chimera and MDAnalysis.

1. The precomputed list of PDB entries matching our receptors is scanned. A
    list of PDB pairs is generated where both PDBs correspond to the same
    receptor and state.
2. Both PDB structures are aligned on the TM residues using Chimeras MatchMaker.
3. For each loop, the backbone RMSD (CA atoms) is calculated. If they don't
    have the same number of residues in the loop, RMSD is not calculated.
4. Results are saved in a CSV.

Example with environment modules (adapt it to your setup):
module load Chimera
module load Miniconda3
conda activate md_analysis
"""


from os.path import join as pjoin
from itertools import combinations

import pandas as pd

from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.model import get_all_models
from alphagpcr.common.pdb import PDB
import alphagpcr.models_vs_pdb.static.pdbs_to_model as perf


def generate_matching_pdb_pairs(pdbs_csv):
    """Generate pairs of PDBs to compare against each other.
    Args:
        pdbs_csv (str): Path to the CSV file containing PDBs information
                        (format: pdb_id;receptor;state;chain).
    Returns:
        list[dict]: List of matching PDB pairs with their details.
    """
    matching_pairs = []

    # Read and parse entries once
    entries = []
    with open(pdbs_csv, "r") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]

    # Skip header
    lines = lines[1:]

    for line in lines:
        parts = [p.strip() for p in line.split(";")]
        pdb_id, receptor, state, chain = map(str.lower, parts[:4])
        entries.append((pdb_id, receptor, state, chain))

    # Create unique unordered pairs using combinations (no duplicates)
    for (pdb1, rec1, st1, ch1), (pdb2, rec2, st2, ch2) in combinations(entries, 2):
        if rec1 == rec2 and st1 == st2 and pdb1 != pdb2:

            # Ensure pdb1 is always the first alphabetically (case-insensitive)
            if pdb1.lower() <= pdb2.lower():
                first_pdb, first_chain, second_pdb, second_chain = pdb1, ch1, pdb2, ch2
            else:
                first_pdb, first_chain, second_pdb, second_chain = pdb2, ch2, pdb1, ch1

            matching_pairs.append({
                "pdb1": first_pdb,
                "chain1": first_chain,
                "pdb2": second_pdb,
                "chain2": second_chain,
                "receptor": rec1,
                "state": st1
            })

    return matching_pairs


def main():
    """
    Main function to perform PDB-to-PDB RMSD calculations.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg['configs']['models_vs_pdb_static'])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting PDB to PDB RMSD analysis.")

    results = {
        "receptor": [],
        "state": [],
        "pdb1": [],
        "pdb2": [],
        "tm_rmsd": [],
        "ecl1_rmsd": [],
        "ecl2_rmsd": [],
        "ecl3_rmsd": [],
        "icl1_rmsd": [],
        "icl2_rmsd": [],
        "icl3_rmsd": [],
    }

    # Load the simulated models information as a dict
    uniprot_name2id = {
        model.get_uniprot_name(): model.get_uniprot_id() 
        for model in get_all_models()
    }

    # Load the target PDBs
    matching_pairs = generate_matching_pdb_pairs(
        cfg['analysis']['paths']['list_of_pdbs'])

    for pair in matching_pairs:
        pdb1_code = pair["pdb1"]
        chain1 = pair["chain1"]
        pdb2_code = pair["pdb2"]
        chain2 = pair["chain2"]
        receptor = pair["receptor"]
        state = pair["state"]
        uniprot_id = uniprot_name2id.get(receptor)

        # Check if we have a model for this receptor
        if receptor not in uniprot_name2id:
            continue

        # Skip intermediate states, as we don't have an intermediate model
        if state not in cfg['analysis']['states']:
            continue

        logger.info(f"[*] Processing PDBs {pdb1_code} and {pdb2_code} for receptor {receptor} in state {state}...")

        # Get the PDB files
        try:
            pdb1 = PDB(uniprot_id, pdb1_code)
            pdb_path = pdb1.get_pdb_path()
            pdb2 = PDB(uniprot_id, pdb2_code)
            pdb_path = pdb2.get_pdb_path()
        except FileNotFoundError as err:
            logger.warning(f"Exception occurred while getting PDBs {pdb1_code} or {pdb2_code}: {err}")
            continue

        # Get the TM residues selection and convert them to Chimera range format
        pdb1_tm_residues = pdb1.get_segment_resids()["tm"]
        pdb2_tm_residues = pdb2.get_segment_resids()["tm"]
        if None in (pdb1_tm_residues, pdb2_tm_residues):
            logger.warning(f"Could not retrieve TM residue numbering for PDBs {pdb1_code} or {pdb2_code}. Skipping...")
            continue
        pdb1_tm_residues_range = perf.convert_to_ranges(pdb1_tm_residues)
        pdb2_tm_residues_range = perf.convert_to_ranges(pdb2_tm_residues)

        # Align the PDB to the model on TM residues
        tm_rmsd, aligned_pdb2_path = perf.chimera_align(
            ref_path = pdb1.get_pdb_path(),
            mob_path = pdb2.get_pdb_path(),
            tm_resids_ref = pdb1_tm_residues_range,
            tm_resids_mob = pdb2_tm_residues_range,
            ref_chain = chain1,
            mob_chain = chain2,
            cfg = cfg
        )

        # Obtain per-loop RMSD values
        loop_rmsd_values = {}
        for loop in cfg['analysis']['segments']:
            # Get the specific loop residues
            pdb1_loop_resids = pdb1.get_segment_resids().get(loop)
            pdb2_loop_resids = pdb2.get_segment_resids().get(loop)

            # Check if the loop is present
            if None in (pdb1_loop_resids, pdb2_loop_resids):
                logger.warning(f"\tCould not retrieve residue numbering for loop {loop} in PDBs {pdb1_code} or {pdb2_code}. Skipping...")
                loop_rmsd_values[loop] = None
                continue

            # Compute RMSD for the specific loop
            try:
                loop_rmsd = perf.rmsd_from_residues(
                    pdb1_path = pdb1.get_pdb_path(),
                    pdb2_path = aligned_pdb2_path,
                    pdb1_resids = pdb1_loop_resids,
                    pdb2_resids = pdb2_loop_resids,
                    pdb1_chain = chain1,
                    pdb2_chain = chain2
                )
            except Exception as e:
                logger.warning(f"Exception occurred while computing RMSD for loop {loop} between PDBs {pdb1_code} and {pdb2_code}: {e}")
                loop_rmsd = None

            # Save the loop RMSD value
            loop_rmsd = round(loop_rmsd, 3) if loop_rmsd is not None else None
            loop_rmsd_values[loop] = loop_rmsd

        # Store results
        results["receptor"].append(receptor)
        results["state"].append(state)
        results["pdb1"].append(pdb1_code)
        results["pdb2"].append(pdb2_code)
        results["tm_rmsd"].append(tm_rmsd)
        results["ecl1_rmsd"].append(loop_rmsd_values["ecl1"])
        results["ecl2_rmsd"].append(loop_rmsd_values["ecl2"])
        results["ecl3_rmsd"].append(loop_rmsd_values["ecl3"])
        results["icl1_rmsd"].append(loop_rmsd_values["icl1"])
        results["icl2_rmsd"].append(loop_rmsd_values["icl2"])
        results["icl3_rmsd"].append(loop_rmsd_values["icl3"])


    outfile = pjoin(cfg['analysis']['paths']['outdir'], "pdbs_to_pdbs_rmsd.csv")
    write_results(outfile, results)
    logger.info(f"PDBs to PDBs RMSD analysis completed. Results saved to {outfile}.")



if __name__ == "__main__":
    main()