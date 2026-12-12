"""
Script to align PDB structures to their models and calculate RMSD values of the
different segments (TM and loops) using UCSF Chimera and MDAnalysis.

1. A precomputed list of PDB entries matching our receptors is scanned. The
    list includes the PDB code, receptor name, annotated state, and the
    preferred chain for analysis.
2. Each PDB is paired with the corresponding model based on the annotated state.
3. The model and PDB structures are aligned on the TM residues using Chimeras
    MatchMaker.
4. For each loop, the backbone RMSD (CA atoms) is calculated. If they don't
    have the same number of residues in the loop, RMSD is not calculated.
5. Results are saved in a CSV.

Example with environment modules (adapt it to your setup; do it in this order):
module load Chimera
module load Miniconda3
conda activate md_analysis
"""


import os
import subprocess
import uuid
from os.path import join as pjoin

import numpy as np
from MDAnalysis.analysis.rms import rmsd as mda_rmsd
import MDAnalysis as mda
import pandas as pd

from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.model import get_all_models, Model
from alphagpcr.common.pdb import PDB


# Functions
def load_pdbs_csv(pdbs_csv_path: str) -> list:
    """
    Load the target PDBs information from a CSV file.
    Args:
        pdbs_csv_path (str): Path to the CSV file.
    Returns:
        list: List of dicts with PDB information.
    """
    pdbs_list = []
    pdbs_csv_fh = open(pdbs_csv_path)
    next(pdbs_csv_fh)  # Skip header
    for line in pdbs_csv_fh:
        # pdb_code, receptor, state, chain
        split = line.strip().split(";")
        pdbs_list.append({
            "pdb_code": split[0],
            "receptor": split[1],
            "state": split[2],
            "chain": split[3]
        })
    pdbs_csv_fh.close()
    return pdbs_list


def convert_to_ranges(resids: list) -> str:
    """
    Converts a list of residue IDs into a range format (e.g., 33-94,102-137).
    This is for a correct functioning of Chimera's mm command.
    Args:
        resids (list of int): List of residue IDs.
    Returns:
        str: A string with ranges of residue IDs.
    """
    resids = list(map(int, resids))
    resids = sorted(set(resids)) # Sort and remove duplicates
    ranges = []
    start = resids[0]
    end = resids[0]

    for i in range(1, len(resids)):
        if resids[i] == end + 1:
            # Extend the range
            end = resids[i]
        else:
            # Close the current range and start a new one
            if start == end:
                ranges.append(f"{start}")
            else:
                ranges.append(f"{start}-{end}")
            start = resids[i]
            end = resids[i]

    # Add the final range
    if start == end:
        ranges.append(f"{start}")
    else:
        ranges.append(f"{start}-{end}")

    return ",".join(ranges)


def chimera_align(
    ref_path: str,
    mob_path: str,
    tm_resids_ref: str,
    tm_resids_mob: str,
    ref_chain: str,
    mob_chain: str,
    cfg: dict,
    ) -> float:
    """
    Align two PDB files using Chimera on specified TM residues and compute RMSD.
    Args:
        ref_path (str): Path to the reference PDB file.
        mob_path (str): Path to the mobile PDB file to be aligned.
        tm_resids_ref (str): TM residue ranges in the reference PDB (Chimera format).
        tm_resids_mob (str): TM residue ranges in the mobile PDB (Chimera format).
        ref_chain (str): Chain identifier in the reference PDB.
        mob_chain (str): Chain identifier in the mobile PDB.
    Returns:
        float: RMSD value after alignment.
    """
    # Construct aligned PDB path.
    ref_code = os.path.basename(ref_path).replace(".pdb", "")
    mob_code = os.path.basename(mob_path).replace(".pdb", "")
    if ref_code == "structure": ref_code = "model"
    aligned_mob_path = pjoin(
        cfg['analysis']['paths']['aligned_pdbs_dir'],
        f"{mob_code}_tmalignedto_{ref_code}.pdb")

    # Prepare Chimera script components.
    chimera_script = (
        f'open {ref_path}; ' # Model #0
        f'open {mob_path}; ' # Model #1 (the structure to align, not the reference)
        f'mm #1:{tm_resids_mob}.{mob_chain} #0:{tm_resids_ref}.{ref_chain}; '  # Align model #1 to #0
        f'select #1 & protein; write selected relative 0 #1 {aligned_mob_path};' # Save aligned target
    )

    # Writing and executing the chimera align script.
    tmp_script = os.path.join(
        cfg['paths']['tmp'], f'tmp_chimera_script_{str(uuid.uuid4())}')
    with open(tmp_script, "w") as fh:
        print(chimera_script, file=fh)

    result = subprocess.run(
        [cfg['software']['chimera'], '--nogui', f'cmd:{tmp_script}'], 
        stdout=subprocess.PIPE,  # Capture standard output
        text=True                # Decode output as string
    )

    # Extract the RMSD value from the Chimera output.
    terminal_output = result.stdout
    for line in terminal_output.split("\n"):
        if line.startswith("RMSD between"):
            align_rmsd = line.split("pairs: ")[1].strip(")")
    
    # Clean up the temporary files.
    os.remove(tmp_script)

    return (align_rmsd, aligned_mob_path)


def rmsd_from_residues(
    pdb1_path: str,
    pdb2_path: str,
    pdb1_resids: list[int],
    pdb2_resids: list[int],
    pdb1_chain: str,
    pdb2_chain: str
    ) -> float:
    """
    Compute RMSD between two PDB files based on specified residue IDs.
    Args:
        pdb1_path : str
            Path to the first PDB file.
        pdb2_path : str
            Path to the second PDB file.
        pdb1_resids : list of int
            List of residue IDs for the first PDB.
        pdb2_resids : list of int
            List of residue IDs for the second PDB.
        pdb1_chain : str
            Chain identifier for the first PDB.
        pdb2_chain : str
            Chain identifier for the second PDB.
    Returns:
        float or None
            RMSD (Å) if both selections have the same number of atoms,
            otherwise None.
    """
    u_pdb1 = mda.Universe(pdb1_path)
    u_pdb2 = mda.Universe(pdb2_path)

    # Select atoms corresponding to given residue IDs
    sel_pdb1 = u_pdb1.select_atoms(f"name CA and resid {' '.join(map(str, pdb1_resids))} and chainID {pdb1_chain.upper()}")
    sel_pdb2 = u_pdb2.select_atoms(f"name CA and resid {' '.join(map(str, pdb2_resids))} and chainID {pdb2_chain.upper()}")

    coords_pdb1 = np.float32(sel_pdb1.positions)
    coords_pdb2 = np.float32(sel_pdb2.positions)

    # Check atom count
    if coords_pdb1.shape != coords_pdb2.shape:
        return None

    # Compute RMSD
    return mda_rmsd(coords_pdb1, coords_pdb2)


def main():
    """
    Main function to align PDBs to models and compute RMSD values.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg['configs']['models_vs_pdb_static'])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting PDB to model RMSD analysis.")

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
    for pdb_info in load_pdbs_csv(cfg['analysis']['paths']['list_of_pdbs']):

        pdb_code = pdb_info["pdb_code"]
        receptor = pdb_info["receptor"]
        state = pdb_info["state"]
        chain = pdb_info["chain"]

        # Check if we have a model for this receptor
        if receptor not in uniprot_name2id:
            continue

        # Skip intermediate states, as we don't have an intermediate model
        if state not in cfg['analysis']['states']:
            continue

        logger.info(f"Processing PDB {pdb_code} for receptor {receptor} in state {state}.")

        # Load model and PDB info
        model_uniprotid = uniprot_name2id.get(receptor)
        model = Model(model_uniprotid)

        try:
            pdb = PDB(model_uniprotid, pdb_code)
        except FileNotFoundError as err:
            logger.info(f'\t[SKIP] Skipping PDB {pdb_code}: {err}')
            continue

        # Get residues and convert to Chimera range format
        model_tm_residues = model.get_segment_resids()["tm"]
        pdb_tm_residues = pdb.get_segment_resids()["tm"]
        model_tm_residues_range = convert_to_ranges(model_tm_residues)
        pdb_tm_residues_range = convert_to_ranges(pdb_tm_residues)
        
        # Align the PDB to the model on TM residues
        tm_rmsd, aligned_pdb_path = chimera_align(
            ref_path = model.get_pdb_path(state),
            mob_path = pdb.get_pdb_path(),
            tm_resids_ref = model_tm_residues_range,
            tm_resids_mob = pdb_tm_residues_range,
            ref_chain = "P", # Model chain is always "P"
            mob_chain = chain,
            cfg = cfg
        )

        # Obtain per-loop RMSD values
        loop_rmsd_values = {}
        for loop in cfg['analysis']['segments']:
            
            model_loop_resids = model.get_segment_resids().get(loop)
            pdb_loop_resids = pdb.get_segment_resids().get(loop)

            try:
                loop_rmsd = rmsd_from_residues(
                    pdb1_path = model.get_pdb_path(state),
                    pdb2_path = aligned_pdb_path,
                    pdb1_resids = model_loop_resids,
                    pdb2_resids = pdb_loop_resids,
                    pdb1_chain = "P",
                    pdb2_chain = chain
                )
            except Exception as e:
                logger.warning(f"Exception occurred while computing RMSD for loop {loop} between the model and {pdb_code}: {e}")
                loop_rmsd = None

            # Save the loop RMSD value
            loop_rmsd = round(loop_rmsd, 3) if loop_rmsd is not None else None
            loop_rmsd_values[loop] = loop_rmsd

        # Store results
        results["receptor"].append(receptor)
        results["state"].append(state)
        results["pdb1"].append("msafmodel")
        results["pdb2"].append(pdb_code)
        results["tm_rmsd"].append(tm_rmsd)
        results["ecl1_rmsd"].append(loop_rmsd_values["ecl1"])
        results["ecl2_rmsd"].append(loop_rmsd_values["ecl2"])
        results["ecl3_rmsd"].append(loop_rmsd_values["ecl3"])
        results["icl1_rmsd"].append(loop_rmsd_values["icl1"])
        results["icl2_rmsd"].append(loop_rmsd_values["icl2"])
        results["icl3_rmsd"].append(loop_rmsd_values["icl3"])


    outfile = pjoin(cfg['analysis']['paths']['outdir'], "pdbs_to_model_rmsd.csv")
    write_results(outfile, results)
    logger.info(f"PDBs to model RMSD analysis completed. Results saved to {outfile}.")


if __name__ == "__main__":
    main()