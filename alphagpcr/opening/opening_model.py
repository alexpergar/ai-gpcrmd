"""
Analyzes intracellular opening distances in the initial GPCR models.

Same geometry as opening.py, but measured on the initial model structure each
simulation starts from (the static structure.pdb obtained via
Model.get_pdb_path), rather than on the trajectory. Produces one row per
(uniprotid, state).

This is used to indicate where the initial coordinates sit on the conformational
landscape spanned by the simulations.
"""


from os.path import join as pjoin
from itertools import combinations
import logging

import MDAnalysis as mda

from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.model import get_all_models, Model
from alphagpcr.opening.opening import (
    get_ca_atom,
    measure_distance,
    get_opening_bw_for_class,
    map_bw_to_atoms,
)


def process_model_structure(
    model: Model,
    state: str,
    universe: mda.Universe,
    opening_bw: list[str],
    ) -> dict:
    """
    Measure opening distances on a single initial model structure.

    Args:
        model: The GPCR model being processed.
        state: State being processed (e.g., 'active', 'inactive').
        universe: MDAnalysis Universe with the initial structure.
        opening_bw: List of BW residue numbers for opening analysis.

    Returns:
        dict: A single record with distance measurements for the structure.
    """
    bw2atom = map_bw_to_atoms(model, universe, opening_bw)

    record = {
        "uniprotid": model.get_uniprot_id(),
        "state": state,
    }

    for bw1, bw2 in combinations(opening_bw, 2):
        tm1 = bw1.split('.')[0]
        tm2 = bw2.split('.')[0]
        key = f'distance_tm{tm1}_to_tm{tm2}'
        atom1 = bw2atom.get(bw1)
        atom2 = bw2atom.get(bw2)

        if atom1 is not None and atom2 is not None:
            record[key] = measure_distance(atom1, atom2)
        else:
            record[key] = None

    return record


def process_model(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
    ) -> list[dict]:
    """
    Process a single GPCR model across all states, measuring opening on the
    initial structure.

    Args:
        cfg (dict): Configuration dictionary with analysis parameters.
        logger (logging.Logger): Logger for logging information.
        model (Model): The GPCR model to process.

    Returns:
        list[dict]: List of records with distance measurements (one per state).
    """
    logger.info(f'Processing model {model.get_uniprot_id()}.')

    opening_bw = get_opening_bw_for_class(cfg, model.get_class())
    if not opening_bw:
        logger.info(f"Model class {model.get_class()} is not A, B, C, F or T. "
                    f"Skipping model.")
        return []

    results = []
    for state in cfg["analysis"]["states"]:
        try:
            pdb_path = model.get_pdb_path(state)
        except FileNotFoundError as e:
            logger.warning(f"{e} — skipping {state}.")
            continue

        u = mda.Universe(pdb_path)
        results.append(process_model_structure(model, state, u, opening_bw))

    return results


def main() -> None:
    """
    Main function to perform the intracellular opening analysis on the initial
    models.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["opening"])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting intracellular opening analysis of initial models.")

    results = []
    for model in get_all_models():
        model_results = process_model(cfg, logger, model)
        results.extend(model_results)

    outfile = pjoin(cfg["analysis"]["paths"]["outdir"], "opening_model.csv")
    write_results(outfile, results)
    logger.info(f"Initial model opening results written to {outfile}.")


if __name__ == "__main__":
    main()
