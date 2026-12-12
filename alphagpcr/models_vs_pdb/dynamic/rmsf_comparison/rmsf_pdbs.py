"""
This module calculates the Root Mean Square Fluctuation (RMSF) for all PDB
simulations. It uses VMD to process trajectory files and compute RMSF values,
which are then aggregated and saved to a CSV file.

To run this module, ensure that VMD is installed and accessible.

Example with environment modules (adapt it to your setup):
module load VMD
conda activate md_analysis
"""


import os
from os.path import join as pjoin

import pandas as pd

from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.pdb import PDB
from alphagpcr.models_vs_pdb.dynamic.rmsf_comparison.rmsf_models import run_tcl_script


def get_all_pdbs_uniprotids(dirpath: str) -> list:
    """
    Get all PDBs simulations from GPCRmd simulations directory.
    Args:
        dirpath (str): Path to the GPCRmd simulations directory.
    Returns:
        List of tuples with (uniprot_id, state, replicate, psf_path, traj_path).
    """
    return (os.listdir(dirpath))


def get_replicate_paths(dirpath: str) -> list:
    """
    Get all replicates for a given PDB simulation directory.
    Args:
        dirpath (str): Path to the PDB simulation directory.
    Returns:
        List of paths to replicate trajectory files.
    """
    replicates = []
    for root, dirs, files in os.walk(dirpath):
        for file in files:
            if file.startswith("wrapped_aligned") and file.endswith(".xtc"):
                replicates.append(pjoin(root, file))
    return replicates


def get_psf_path(dirpath: str) -> str:
    """
    Get the PSF file path for a given PDB simulation directory.
    Args:
        dirpath (str): Path to the PDB simulation directory.
    Returns:
        Path to the PSF file.
    """
    for root, dirs, files in os.walk(dirpath):
        for file in files:
            if file.endswith(".psf"):
                return pjoin(root, file)
    return None


def extract_pdb_code(filepath: str) -> str:
    """
    Extract the PDB code from the directory path.
    Args:
        filepath (str): Path to the PSF file.
    Returns:
        PDB code as a string.
    """
    return os.path.basename(os.path.dirname(filepath)).lower()


def extract_repnum(rep_path: str) -> str:
    """
    Extract the replicate number from the replicate path.
    Args:
        rep_path (str): Path to the replicate trajectory file.
    Returns:
        Replicate number as an string.
    """
    basename = os.path.basename(rep_path)
    xnumber = basename.split("_")[-1].split(".")[0]
    number = xnumber.replace("x", "")
    return number


def main():
    """
    Main method to calculate RMSF for all PDBs replicates.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["models_vs_pdb_dynamic"])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting PDB RMSF analysis.")

    results = {
        'uniprotid': [],
        'state': [],
        'replicate': [],
        'resid': [],
        'bw': [],
        'segment': [],
        'rmsf': []
    }

    gpcrmd_sims_dir = cfg["analysis"]["paths"]["gpcrmd_sims"]
    for uniprot_id in get_all_pdbs_uniprotids(gpcrmd_sims_dir):
        receptor_dir = pjoin(gpcrmd_sims_dir, uniprot_id)
 
        for state in cfg["analysis"]["states"]:
            state_dir = pjoin(receptor_dir, state)
            psf = get_psf_path(state_dir)
            if psf is None:
                continue

            pdb_code = extract_pdb_code(psf)
            replicate_paths = get_replicate_paths(state_dir)
            pdb = PDB(uniprot_id, pdb_code)

            for traj in replicate_paths:
                rep = extract_repnum(traj)
                rmsf_path = pjoin(
                    cfg["analysis"]["paths"]["outdir"], "pdbs",
                    f"{uniprot_id}_{state}_{pdb_code}_rep{rep}_rmsf.csv")
                
                logger.info(f"Processing {uniprot_id}, {state}, {pdb_code}, rep{rep}.")
                run_tcl_script(
                    cfg["analysis"]["paths"]["rmsf_tcl"],
                    cfg["paths"]["tmp"],
                    psf,
                    traj,
                    rmsf_path)
                
                with open(rmsf_path, "r") as fh:
                    next(fh)  # Skip header
                    for line in fh:
                        resid, rmsf = line.strip().split(";")
                        segment = pdb.get_segment(resid)
                        bw = pdb.resid2bw(resid)

                        results['uniprotid'].append(uniprot_id)
                        results['state'].append(state)
                        results['replicate'].append(rep)
                        results['resid'].append(resid)
                        results['bw'].append(bw)
                        results['segment'].append(segment)
                        results['rmsf'].append(float(rmsf))


    outfile = pjoin(cfg['analysis']['paths']['outdir'], "rmsf_pdbs.csv")
    write_results(outfile, results)
    logger.info(f"PDBs RMSF analysis complete. Results saved to {outfile}.")


if __name__ == "__main__":
    main()