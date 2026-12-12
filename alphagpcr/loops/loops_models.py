"""
Module to analyze the conservation of loop segments in GPCR models.
"""


from os.path import join as pjoin
from typing import Optional, Tuple

import pandas as pd
import MDAnalysis as mda

from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.model import get_all_models


def get_perc_segment_conserved(
    pdb_path: str, 
    segment_resids: list, 
    gpcr_chain: Optional[str] = None
    ) -> Tuple[float, int]:
    """
    Calculate the percentage of a segment that is conserved in the trimmed
    model. It returns a tuple with the percentage and the number of residues
    that are maintained.
    """
    universe = mda.Universe(pdb_path)
    selection = f'protein and name CA and resid {" ".join(segment_resids)}'
    if gpcr_chain:
        selection += f' and chainID {gpcr_chain}'
    ca_atoms = universe.select_atoms(selection)
    
    perc_maintained = round(len(ca_atoms)/len(segment_resids), 3)
    return (perc_maintained, len(ca_atoms))


def main():
    """
    Main function to analyze the conservation of loop segments in GPCR models.
    """

    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["loops"])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting loop segment conservation analysis in models.")
        
    results = {
        "uniprot_id": [],
        "state": [],
        "segment_name": [],
        "segment_length_original": [],
        "segment_length_trimmed": [],
        "perc_conserved": [],
    }
    for model in get_all_models():
        logger.info(f'Processing model {model.get_uniprot_name()}.')

        for state in cfg["analysis"]["states"]:

            for segment_name in cfg["analysis"]["segments"]:
                if segment_name not in model.get_segment_resids():
                    continue

                segment_resids = model.get_segment_resids()[segment_name]
                perc_conserved, n_residues_after_trim =  \
                    get_perc_segment_conserved(model.get_pdb_path(state), segment_resids)

                results["uniprot_id"].append(model.get_uniprot_id())
                results["state"].append(state)
                results["segment_name"].append(segment_name)
                results["segment_length_original"].append(len(segment_resids))
                results["segment_length_trimmed"].append(n_residues_after_trim)
                results["perc_conserved"].append(perc_conserved)


    outfile = pjoin(cfg["analysis"]["paths"]["models_outfile"])
    write_results(outfile, results)
    logger.info(f"Model loop segment conservation results written to {outfile}.")


if __name__ == "__main__":
    main()