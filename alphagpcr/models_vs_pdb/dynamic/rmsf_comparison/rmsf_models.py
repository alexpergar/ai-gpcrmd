"""
This module calculates the Root Mean Square Fluctuation (RMSF) for all model
simulations. It uses VMD to process trajectory files and compute RMSF values,
which are then aggregated and saved to a CSV file.

To run this module, ensure that VMD is installed and accessible.

Example with environment modules (adapt it to your setup):
module load VMD
conda activate md_analysis
"""


import os
import uuid
from os.path import join as pjoin

import pandas as pd

from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.model import get_all_models


def run_tcl_script(tcl_script: str, tmpdir: str, *args) -> None:
    """
    Generic method to run a TCL script. Arguments should be written
    in the TCL script with placeholders like '{0}' for each of 
    the arguments.
    Args:
        tcl_script (str): Path to the TCL script.
        tmpdir (str): Path to a temporary directory to store
            the generated TCL script.
        *args: Arguments to be formatted into the TCL script.
    """
    with open(tcl_script, "r") as fh:
        script = fh.read()
    script = script.format(*args)

    tmp_path = pjoin(tmpdir, f'tmp_script_{str(uuid.uuid4())}.tcl')
    with open(tmp_path, "w") as fh:
        print(script, file=fh)

    os.system(f'vmd -dispdev none -e {tmp_path} > /dev/null 2> /dev/null')
    os.remove(tmp_path)


def main():
    """
    Main method to calculate RMSF for all models, states, and replicates.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["models_vs_pdb_dynamic"])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting models RMSF analysis.")

    results = {
        'uniprotid': [],
        'state': [],
        'replicate': [],
        'resid': [],
        'bw': [],
        'segment': [],
        'rmsf': []
    }

    for model in get_all_models():
        uniprot_id = model.get_uniprot_id()
        logger.info(f"Calculating RMSF for model {uniprot_id}.")

        for state in cfg["analysis"]["states"]:
            psf = model.get_psf_path(state)

            for rep in cfg["analysis"]["replicates"]:
                traj = model.get_traj_path(state, rep)
                rmsf_path = pjoin(
                    cfg["analysis"]["paths"]["outdir"],
                    "models",
                    f"{uniprot_id}_{state}_rep{rep}_rmsf.csv")

                logger.info(f"Processing {uniprot_id}, {state}, rep{rep}.")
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
                        segment = model.get_segment(resid)
                        bw = model.resid2bw(resid)

                        results['uniprotid'].append(uniprot_id)
                        results['state'].append(state)
                        results['replicate'].append(rep)
                        results['resid'].append(resid)
                        results['bw'].append(bw)
                        results['segment'].append(segment)
                        results['rmsf'].append(float(rmsf))


    outfile = pjoin(cfg['analysis']['paths']['outdir'], "rmsf.csv")
    write_results(outfile, results)
    logger.info(f"Models RMSF analysis complete. Results saved to {outfile}.")


if __name__ == "__main__":
    main()