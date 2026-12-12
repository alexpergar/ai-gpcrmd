"""
Activation analysis for GPCR models.
This module performs an analysis of the activation state of GPCR models by
measuring the distance between specific residues that are indicative of the
activation state. The results are saved to CSV files for further analysis and
visualization.
"""


import logging
from os.path import join as pjoin
from typing import Tuple

import numpy as np
import MDAnalysis as mda
from MDAnalysis.core.groups import Atom

from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.model import get_all_models, Model


def select_residues(
    u: mda.Universe,
    resid1: str,
    resid2: str
    ) -> Tuple[Atom, Atom]:
    """
    Select the alpha carbon atoms of the specified residues in the given
      universe.

    Args:
        u (mda.Universe): MDAnalysis Universe containing the molecular system.
        resid1 (str): Residue identifier for the first residue.
        resid2 (str): Residue identifier for the second residue.

    Returns:
        Tuple[Atom, Atom]: A tuple containing the selected alpha carbon atoms
          for the two residues.
    """
    sel1 = u.select_atoms(f'protein and name CA and resid {resid1}')[0]
    sel2 = u.select_atoms(f'protein and name CA and resid {resid2}')[0]
    return (sel1, sel2)


def measure_distance(sel1: Atom, sel2: Atom) -> float:
    """
    Calculate the distance between two selected atoms.

    Args:
        sel1 (Atom): The first selected atom.
        sel2 (Atom): The second selected atom.

    Returns:
        float: The distance between the two atoms.
    """
    vector = sel1.position - sel2.position
    return np.linalg.norm(vector)


def process_trajectory(
    model: Model,
    universe: mda.Universe,
    replicate: int,
    state: str,
    sel1: Atom,
    sel2: Atom,
    ) -> list[dict]:
    """
    Process all frames in a trajectory and measure activation distances.

    Args:
        model (Model): The GPCR model being processed.
        universe (mda.Universe): MDAnalysis Universe with the trajectory.
        state (str): State being processed (e.g., 'active', 'inactive').
        replicate (int): Replicate number.
        sel1 (Atom): First selected atom (CA).
        sel2 (Atom): Second selected atom (CA).
        
    Returns:
        list[dict]: List of records with measurements for each frame.
    """
    results = []
    
    for ts in universe.trajectory:
        distance = measure_distance(sel1, sel2)
        record = {
            "uniprotid": model.get_uniprot_id(),
            "state": state,
            "replicate": replicate,
            "frame": ts.frame,
            "distance": distance,
        }
        results.append(record)
    
    return results


def process_replicate(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
    state: str,
    replicate: int,
    resid1: str,
    resid2: str,
    ) -> list[dict]:
    """
    Process a single replicate for activation analysis.

    Args:
        cfg (dict): Configuration dictionary with analysis parameters.
        logger (logging.Logger): Logger for logging information.
        model (Model): The GPCR model being processed.
        state (str): State being processed (e.g., 'active', 'inactive').
        replicate (int): Replicate number.
        resid1 (str): Residue identifier for the first residue.
        resid2 (str): Residue identifier for the second residue.

    Returns:
        list[dict]: List of records with measurements.
    """
    logger.info(f'Processing replicate {replicate}.')
    
    psf = model.get_psf_path(state)
    traj = model.get_traj_path(state, replicate)
    stride = cfg["analysis"]["stride"]
    u = mda.Universe(psf, traj, in_memory=True, in_memory_step=stride)
    sel1, sel2 = select_residues(u, resid1, resid2)
    
    return process_trajectory(model, u, state, replicate, sel1, sel2, )


def process_state(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
    state: str,
    resid1: str,
    resid2: str,
    ) -> Tuple[list[dict], list[dict]] | Tuple[None, None]:
    """
    Process a state for activation analysis, including initial structure.

    Args:
        cfg (dict): Configuration dictionary with analysis parameters.
        logger (logging.Logger): Logger for logging information.
        model (Model): The GPCR model being processed.
        state (str): State being processed (e.g., 'active', 'inactive').
        resid1 (str): Residue identifier for the first residue.
        resid2 (str): Residue identifier for the second residue.

    Returns:
         Tuple[list[dict], list[dict]]: Tuple containing activation results and
           initial structure results.
    """
    logger.info(f'Processing state {state}.')
    
    # Process initial structure
    initial_pdb = model.get_pdb_path(state)
    u_initial = mda.Universe(initial_pdb)
    
    try:
        sel1_initial, sel2_initial = select_residues(u_initial, resid1, resid2)
    except (mda.SelectionError, IndexError) as err:
        logger.warning(
            f"Could not select residues of model {model.get_uniprot_name()} "
            f"in state {state}. Skipping. Error: {err}"
        )
        return None, None
    
    distance_initial = measure_distance(sel1_initial, sel2_initial)
    results_initial = [{
        "uniprotid": model.get_uniprot_id(),
        "state": state,
        "distance": distance_initial,
    }]
    
    # Process trajectory replicates
    results_activation = []
    
    replicates = cfg["analysis"]["replicates"]
    for rep in replicates:
        rep_results = process_replicate(
            cfg, logger, model, state, rep, resid1, resid2)
        results_activation.extend(rep_results)
    
    return results_activation, results_initial


def process_model(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
    ) -> Tuple[list[dict], list[dict]]:
    """
    Process a single GPCR model for activation analysis.

    Args:
        cfg (dict): Configuration dictionary with analysis parameters.
        logger (logging.Logger): Logger for logging information.
        model (Model): The GPCR model to process.

    Returns:
        Tuple[list[dict], list[dict]]: Tuple containing activation results and
          initial structure results.
    """
    logger.info(f'Processing model {model.get_uniprot_name()}.')

    activation_residues = cfg["analysis"]["activation_residues"]
    states = cfg["analysis"]["states"]
    
    bw1, bw2 = activation_residues[model.get_class()]
    resid1 = model.bw2resid(bw1)
    resid2 = model.bw2resid(bw2)
    
    results_activation = []
    results_initial = []
    
    for state in states:
        state_activation, state_initial = process_state(
            cfg, logger, model, state, resid1, resid2
        )
        
        if state_activation is not None:
            results_activation.extend(state_activation)
            results_initial.extend(state_initial)
    
    return results_activation, results_initial


def main() -> None:
    """
    Main function to perform the activation analysis on the models.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["activation"])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting activation analysis.")
    
    results_activation = []
    results_initial = []

    for model in get_all_models():
        model_activation, model_initial = process_model(cfg, logger, model)
        
        results_activation.extend(model_activation)
        results_initial.extend(model_initial)

    outfile = pjoin(cfg["analysis"]["paths"]["outdir"], "activation_initial.csv")
    write_results(outfile, results_initial)
    logger.info(f"Models initial activation results written to {outfile}.")

    outfile = pjoin(cfg["analysis"]["paths"]["outdir"], "activation.csv")
    write_results(outfile, results_activation)
    logger.info(f"Models activation results written to {outfile}.")


if __name__ == "__main__":
    main()