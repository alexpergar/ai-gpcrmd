"""
Analyzes intracellular opening distances in GPCR simulations from PDB crystals.

Same geometry as opening.py but reads from GPCRmd simulations organized as:
  <gpcrmd_sims_dir>/<uniprot_id>/<state>/<pdb_code>/structure.psf
  <gpcrmd_sims_dir>/<uniprot_id>/<state>/<pdb_code>/wrapped_aligned_x*.xtc

There is exactly one PDB per (uniprot_id, state). All wrapped_aligned trajectories
in that directory are treated as replicates, numbered 1, 2, 3, ... by sorted order.
"""


import glob
import os
from itertools import combinations
from os.path import join as pjoin
import logging

import numpy as np
import MDAnalysis as mda
from MDAnalysis.core.groups import Atom

from alphagpcr.common.pdb import PDB
from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config


class GPCRMDModel(PDB):
    """
    Wraps a GPCRmd simulation derived from a PDB crystal structure.
    Extends PDB to provide PSF and trajectory path accessors.
    """
    def __init__(self, uniprot_id: str, pdb_code: str, state: str, sim_dir: str):
        super().__init__(uniprot_id, pdb_code)
        self._state = state
        self._sim_dir = sim_dir

    def get_state(self) -> str:
        return self._state

    def get_psf_path(self) -> str:
        path = pjoin(self._sim_dir, "structure.psf")
        if not os.path.exists(path):
            raise FileNotFoundError(f"PSF not found: {path}")
        return path

    def get_traj_paths(self) -> list[str]:
        paths = sorted(glob.glob(pjoin(self._sim_dir, "wrapped_aligned_x*.xtc")))
        if not paths:
            raise FileNotFoundError(f"No trajectories found in: {self._sim_dir}")
        return paths


def get_all_gpcrmd_models(gpcrmd_sims_dir: str, logger: logging.Logger):
    """
    Scan gpcrmd_sims_dir and yield a GPCRMDModel for every
    (uniprot_id, state, pdb_code) triplet found on disk.
    """
    for uniprot_id in sorted(os.listdir(gpcrmd_sims_dir)):
        uniprot_dir = pjoin(gpcrmd_sims_dir, uniprot_id)
        if not os.path.isdir(uniprot_dir):
            continue
        for state in sorted(os.listdir(uniprot_dir)):
            state_dir = pjoin(uniprot_dir, state)
            if not os.path.isdir(state_dir):
                continue
            pdb_dirs = [d for d in os.listdir(state_dir)
                        if os.path.isdir(pjoin(state_dir, d))]
            if len(pdb_dirs) != 1:
                logger.warning(
                    f"{uniprot_id}/{state}: expected 1 PDB directory, "
                    f"found {len(pdb_dirs)} — skipping."
                )
                continue
            pdb_code = pdb_dirs[0]
            sim_dir = pjoin(state_dir, pdb_code)
            try:
                yield GPCRMDModel(uniprot_id, pdb_code, state, sim_dir)
            except Exception as e:
                logger.warning(
                    f"Could not load {uniprot_id}/{state}/{pdb_code}: {e} — skipping."
                )


def get_ca_atom(u: mda.Universe, resid: str) -> Atom | None:
    try:
        return u.select_atoms(f'protein and name CA and resid {resid}')[0]
    except (mda.SelectionError, IndexError):
        return None


def measure_distance(sel1: Atom, sel2: Atom) -> float:
    return np.linalg.norm(sel1.position - sel2.position)


def get_opening_bw_for_class(cfg: dict, model_class: str) -> list[str]:
    opening_bw_per_class = cfg["analysis"]["opening_bw"]
    if model_class not in opening_bw_per_class:
        return []
    return opening_bw_per_class[model_class]


def map_bw_to_atoms(
    model: GPCRMDModel,
    universe: mda.Universe,
    bw_residues: list[str],
) -> dict:
    mapping = {}
    for bw in bw_residues:
        resid = model.bw2resid(bw)
        mapping[bw] = get_ca_atom(universe, resid)
    return mapping


def process_trajectory(
    model: GPCRMDModel,
    replicate: int,
    universe: mda.Universe,
    opening_bw: list[str],
) -> list[dict]:
    bw2atom = map_bw_to_atoms(model, universe, opening_bw)
    results = []
    for ts in universe.trajectory:
        record = {
            "uniprotid": model.get_uniprot_id(),
            "pdb_code": model.get_pdb_code(),
            "state": model.get_state(),
            "replicate": replicate,
            "frame": ts.frame,
        }
        for bw1, bw2 in combinations(opening_bw, 2):
            tm1 = bw1.split('.')[0]
            tm2 = bw2.split('.')[0]
            key = f'distance_tm{tm1}_to_tm{tm2}'
            atom1 = bw2atom.get(bw1)
            atom2 = bw2atom.get(bw2)
            record[key] = measure_distance(atom1, atom2) if atom1 and atom2 else None
        results.append(record)
    return results


def process_model(
    cfg: dict,
    logger: logging.Logger,
    model: GPCRMDModel,
) -> list[dict]:
    uid = model.get_uniprot_id()
    logger.info(f"Processing {uid} / {model.get_state()} / {model.get_pdb_code()}.")

    try:
        model_class = model.get_class()
    except AttributeError:
        logger.warning(f"{uid} not in GPCR list — skipping.")
        return []

    opening_bw = get_opening_bw_for_class(cfg, model_class)
    if not opening_bw:
        logger.info(f"Class {model_class} not in opening_bw config — skipping.")
        return []

    try:
        traj_paths = model.get_traj_paths()
        psf_path = model.get_psf_path()
    except FileNotFoundError as e:
        logger.warning(str(e))
        return []

    results = []
    for rep, traj_path in enumerate(traj_paths, start=1):
        logger.info(f"  Replicate {rep}: {os.path.basename(traj_path)}")
        try:
            u = mda.Universe(
                psf_path,
                traj_path,
                in_memory=True,
                in_memory_step=cfg["analysis"]["stride"],
            )
        except Exception as e:
            logger.warning(f"  Could not load trajectory {traj_path}: {e}")
            continue
        results.extend(process_trajectory(model, rep, u, opening_bw))

    return results


def main() -> None:
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["opening_pdb_crystals"])
    outdir = cfg["analysis"]["paths"]["outdir"]
    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("Starting intracellular opening analysis for PDB crystal simulations.")

    gpcrmd_sims_dir = str(cfg["analysis"]["paths"]["gpcrmd_sims_dir"])

    results = []
    for model in get_all_gpcrmd_models(gpcrmd_sims_dir, logger):
        model_results = process_model(cfg, logger, model)
        results.extend(model_results)

    outfile = pjoin(str(outdir), "opening_pdb_crystals.csv")
    write_results(outfile, results)
    logger.info(f"Results written to {outfile}.")


if __name__ == "__main__":
    main()
