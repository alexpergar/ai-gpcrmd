"""
Example:
from alphagpcr.common.model import Model; model = Model("p07550")
"""


import json
import os
from os.path import join as pjoin

from alphagpcr.common.utils import load_root_config
from alphagpcr.common.receptor import Receptor


cfg = load_root_config()


class Model(Receptor):
    """
    """
    def __init__(self, uniprot_id: str):
        super().__init__(uniprot_id)

        self._annotation = self.load_annotation(pjoin(
            cfg["paths"]["annotations_dir"], "receptors",
            f"{self._uniprot_id}.json"))
        self._segment_resids = self.make_residue_numbering(self._annotation)

    def get_pdb_path(self, state: str) -> str:
        """
        Find the model path for a given receptor and state.
        Args:
            state (str): State of the receptor (e.g., "active", "inactive").
        """
        sim_dir = pjoin(cfg["paths"]["sims_dir"], self._uniprot_id, state)
        pdb_path = pjoin(sim_dir, "structure.pdb")
        if os.path.exists(pdb_path):
            return pdb_path
        else:
            raise FileNotFoundError(f"PDB file not found: {pdb_path}")
        
    def get_psf_path(self, state: str) -> str:
        """
        Find the model PSF path for a given receptor and state.
        Args:
            state (str): State of the receptor (e.g., "active", "inactive").
        """
        sim_dir = pjoin(cfg["paths"]["sims_dir"], self._uniprot_id, state)
        psf_path = pjoin(sim_dir, "structure.psf")
        if os.path.exists(psf_path):
            return psf_path
        else:
            raise FileNotFoundError(f"PSF file not found: {psf_path}")

    def get_traj_path(self, state: str, replicate: int) -> str:
        """
        Find the simulation path for a given receptor, state, and replicate.
        Args:
            state (str): State of the receptor (e.g., "active", "inactive").
            replicate (int): Replicate number.
        """
        sim_dir = pjoin(cfg["paths"]["sims_dir"], self._uniprot_id, state)
        traj_path = pjoin(sim_dir, f"wrapped_aligned_x{replicate}.xtc")
        if os.path.exists(traj_path):
            return traj_path
        else:
            raise FileNotFoundError(f"Trajectory file not found: {traj_path}")
    

def get_all_models():
    """
    Generator that yields Model objects for every receptor in the GPCR
    list.
    Yields:
        Model: An instance of the Model class for each receptor.
    """
    with open(cfg["paths"]["gpcr_list"]) as fh:
        next(fh)  # Skip header
        for line in fh:
            line = line.strip()
            if line:
                uniprot_id = line.split(',')[0]
                yield Model(uniprot_id)