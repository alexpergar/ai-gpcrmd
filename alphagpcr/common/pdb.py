"""
"""


import json
import os
from os.path import join as pjoin

from alphagpcr.common.utils import load_root_config
from alphagpcr.common.receptor import Receptor


cfg = load_root_config()


class PDB(Receptor):
    """
    """
    def __init__(self, uniprot_id: str, pdb_code: str):
        super().__init__(uniprot_id)

        self._pdb_code = pdb_code.lower()
        self._annotation = self.load_annotation(pjoin(
            cfg["paths"]["annotations_dir"], "pdbs",
            f"{self._pdb_code}.json"))        
        self._segment_resids = self.make_residue_numbering(self._annotation)

    def get_pdb_code(self) -> str:
        """
        Get the PDB code.
        """
        return self._pdb_code

    def get_pdb_path(self) -> str:
        """
        Find the file path for the given PDB.
        """
        pdb_path = pjoin(
            cfg["paths"]["pdbs"], f"{self._pdb_code}.pdb")

        if os.path.exists(pdb_path):
            return pdb_path
        else:
            raise FileNotFoundError(f"PDB file not found: {pdb_path}")
    
