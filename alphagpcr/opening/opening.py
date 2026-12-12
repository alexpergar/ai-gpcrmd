"""
Analyzes intracellular opening distances in GPCR models.

This module calculates distances between transmembrane helices at the
intracellular side to quantify receptor opening states.
"""


from os.path import join as pjoin
from itertools import combinations
import logging

import numpy as np
import MDAnalysis as mda
from MDAnalysis.core.groups import Atom

from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.model import get_all_models, Model


def get_ca_atom(
    u: mda.Universe,
    resid: str,
    chain: str | None = None
    ) -> Atom | None:
    """
    Select the alpha carbon atom of the specified residue in the given
      universe.

    Args:
        u (mda.Universe): MDAnalysis Universe containing the molecular system.
        resid (str): Residue identifier for the residue.
        chain (str | None): Chain ID to restrict the selection to (used for
          multi-chain PDB structures).

    Returns:
        Atom | None: The selected alpha carbon atom for the residue, or None if not found.
    """
    chain_filter = f'chainID {chain} and ' if chain else ''
    try:
        return u.select_atoms(
            f'{chain_filter}protein and name CA and resid {resid}')[0]
    except (mda.SelectionError, IndexError):
        return None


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


def get_opening_bw_for_class(
    cfg: dict,
    model_class: str
    ) -> list[str]:
    """
    Retrieve the list of Ballesteros-Weinstein residue numbers for opening
    analysis.

    Args:
        cfg (dict): Configuration dictionary with analysis parameters.
        model_class (str): The class of the GPCR model.

    Returns:
        list[str]: List of BW residue numbers for opening analysis. If the
        model class is not recognized, an empty list is returned.
    """
    opening_bw_per_class = cfg["analysis"]["opening_bw"]
    if model_class not in opening_bw_per_class:
        return []
    return opening_bw_per_class[model_class]


def map_bw_to_atoms(
    model: Model,
    universe: mda.Universe,
    bw_residues: list[str],
    chain: str | None = None
    ) -> dict:
    """
    Map the Ballesteros-Weinstein residue numbers to the actual residue numbers
      in the structure.

    Args:
        model: The model for which the mapping is to be performed.
        universe: The MDAnalysis Universe containing the molecular system.
        bw_residues (list): List of Ballesteros-Weinstein residue numbers.
        chain (str | None): Chain ID to restrict the selection to (used for
          multi-chain PDB structures).

    Returns:
        dict: A dictionary mapping the BW residue numbers to the actual residue
          numbers in the structure. If the residue is absent, the value will be
          None.
    """
    mapping = {}
    for bw in bw_residues:
        resid = model.bw2resid(bw)
        atom = get_ca_atom(universe, resid, chain)
        mapping[bw] = atom
    return mapping


def compute_pairwise_distances(
    bw2atom: dict,
    opening_bw: list[str]
    ) -> dict:
    """
    Compute the pairwise CA-CA distances between all opening BW residues.

    Args:
        bw2atom (dict): Mapping of BW residue numbers to CA atoms (or None when
          the residue is absent), as returned by ``map_bw_to_atoms``.
        opening_bw (list[str]): List of BW residue numbers for opening analysis.

    Returns:
        dict: Mapping of ``distance_tm<a>_to_tm<b>`` keys to the measured
          distance, or None when either residue is absent.
    """
    distances = {}
    for bw1, bw2 in combinations(opening_bw, 2):
        tm1 = bw1.split('.')[0]
        tm2 = bw2.split('.')[0]
        key = f'distance_tm{tm1}_to_tm{tm2}'
        atom1 = bw2atom.get(bw1)
        atom2 = bw2atom.get(bw2)
        if atom1 is not None and atom2 is not None:
            distances[key] = measure_distance(atom1, atom2)
        else:
            distances[key] = None
    return distances


def process_trajectory(
    model: Model,
    state: str,
    replicate: int,
    universe: mda.Universe,
    opening_bw: list[str]
    ) -> list[dict]:
    """
    Process all frames in a trajectory and calculate distances.

    Args:
        model: The GPCR model being processed.
        state: State being processed (e.g., 'active', 'inactive').
        replicate: Replicate number.
        universe: MDAnalysis Universe with the trajectory.
        opening_bw: List of BW residue numbers for opening analysis.

    Returns:
        list[dict]: List of records with distance measurements for each frame.
    """
    bw2atom = map_bw_to_atoms(model, universe, opening_bw)
    
    results = []
    for ts in universe.trajectory:
        record = {
            "uniprotid": model.get_uniprot_id(),
            "state": state,
            "replicate": replicate,
            "frame": ts.frame
        }
        record.update(compute_pairwise_distances(bw2atom, opening_bw))
        results.append(record)
    
    return results


def process_replicate(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
    state: str,
    replicate: int,
    opening_bw: list[str],
    ) -> list[dict]:
    """
    Process a single replicate for a given model and state.

    Args:
        cfg (dict): Configuration dictionary with analysis parameters.
        logger (logging.Logger): Logger for logging information.
        model (Model): The GPCR model to process.
        state (str): State being processed.
        replicate (int): Replicate number.
        opening_bw (list[str]): List of BW residue numbers for opening analysis.

    Returns:
        list[dict]: List of records with distance measurements.
    """
    logger.info(f'Processing replicate {replicate}.')
    
    u = mda.Universe(
        model.get_psf_path(state),
        model.get_traj_path(state, replicate),
        in_memory = True,
        in_memory_step = cfg["analysis"]["stride"])
     
    return process_trajectory(model, state, replicate, u, opening_bw)


def process_state(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
    state: str,
    opening_bw: list[str],
    ) -> list[dict]:
    """
    Process all replicates for a given model and state.

    Args:
        cfg (dict): Configuration dictionary with analysis parameters.
        logger (logging.Logger): Logger for logging information.
        model (Model): The GPCR model to process.
        state (str): State being processed.
        opening_bw (list[str]): List of BW residue numbers for opening analysis.

    Returns:
        list[dict]: List of records with distance measurements.
    """
    logger.info(f'Processing state {state}.')
    
    results = []
    for rep in cfg["analysis"]["replicates"]:
        rep_results = process_replicate(
            cfg, logger, model, state, rep, opening_bw)
        results.extend(rep_results)
    
    return results


def process_model(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
    ) -> list[dict]:
    """
    Process a single GPCR model across all states and replicates.

    Args:
        cfg (dict): Configuration dictionary with analysis parameters.
        logger (logging.Logger): Logger for logging information.
        model (Model): The GPCR model to process.
    
    Returns:
        list[dict]: List of records with distance measurements.
    """
    logger.info(f'Processing model {model.get_uniprot_id()}.')
    
    opening_bw = get_opening_bw_for_class(cfg, model.get_class())
    if not opening_bw:
        logger.info(f"Model class {model.get_class()} is not A, B, C, F or T. "
                    f"Skipping model.")
        return []

    results = []
    for state in cfg["analysis"]["states"]:
        state_results = process_state(cfg, logger, model, state, opening_bw)
        results.extend(state_results)
    
    return results


def main() -> None:
    """
    Main function to perform the intracellular opening analysis on the models.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["opening"])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting intracellular opening analysis.")
    
    results = []
    for model in get_all_models():
        model_results = process_model(cfg, logger, model)
        
        results.extend(model_results)

    outfile = pjoin(cfg["analysis"]["paths"]["outdir"], "opening.csv")
    write_results(outfile, results)
    logger.info(f"Intracellular opening results written to {outfile}.")
                

if __name__ == "__main__":
    main()