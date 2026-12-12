"""
Example:
from alphagpcr.common.receptor import Receptor; receptor = Receptor("p07550")
"""


import json
import os
from os.path import join as pjoin

from alphagpcr.common.utils import load_root_config


cfg = load_root_config()


class Receptor:
    """
    Class to handle receptor information.
    Args:
        uniprot_id (str): The UniProt ID of the receptor.
    """
    def __init__(self, uniprot_id: str):
        self._uniprot_id = uniprot_id
        self._load_names()

    def get_uniprot_id(self):
        return self._uniprot_id

    def get_uniprot_name(self):
        return self._uniprot_name

    def get_gpcrdb_name(self):
        return self._gpcrdb_name
    
    def get_class(self):
        return self._class
    
    def get_subclass1(self):
        return self._subclass1
    
    def get_subclass2(self):
        return self._subclass2
    
    def get_subclass3(self):
        return self._subclass3

    def get_annotation(self):
        if not hasattr(self, "_annotation"):
            raise RuntimeError("Annotation not loaded for this receptor")
        return self._annotation

    def get_segment_resids(self):
        if not hasattr(self, "_segment_resids"):
            raise RuntimeError("Segment residue numbering not loaded for this receptor")
        return self._segment_resids

    def bw2resid(self, target_bw: str) -> str:
        """
        Get the residue number corresponding to a given Ballesteros-Weinstein
        number.
        Args:
            target_bw (str): The Ballesteros-Weinstein number (e.g., "3.50").
        Returns:
            int: The residue number corresponding to the given BW number.
        """
        if not hasattr(self, "_annotation"):
            raise RuntimeError("Annotation not loaded for this receptor")

        for residue in self._annotation:
            bw = residue.get("display_generic_number")
            if bw != None and bw.startswith(target_bw):
                return residue.get("sequence_number")

    def resid2bw(self, target_resid: str) -> str:
        """
        Get the Ballesteros-Weinstein number corresponding to a given residue
        number.
        Args:
            target_resid (str): The residue number.
        Returns:
            str: The Ballesteros-Weinstein number corresponding to the given
            residue number.
        """
        if not hasattr(self, "_annotation"):
            raise RuntimeError("Annotation not loaded for this receptor")

        target_resid = int(target_resid)
        for residue in self._annotation:
            resid = residue.get("sequence_number")
            if resid == target_resid:
                bw = residue.get("display_generic_number")
                if bw is None:
                    return None
                else:
                    return bw.split("x")[0]

    def get_resname(self, target_resid: str) -> str:
        """
        Get the three-letter amino acid code for a given residue number.
        Args:
            target_resid (str): The residue number.
        Returns:
            str: The three-letter amino acid code.
        """
        if not hasattr(self, "_annotation"):
            raise RuntimeError("Annotation not loaded for this receptor")

        aa1to3 = {'C': 'CYS', 'D': 'ASP', 'S': 'SER', 'Q': 'GLN', 'K': 'LYS',
                  'I': 'ILE', 'P': 'PRO', 'T': 'THR', 'F': 'PHE', 'N': 'ASN',
                  'G': 'GLY', 'H': 'HIS', 'L': 'LEU', 'R': 'ARG', 'W': 'TRP',
                  'A': 'ALA', 'V': 'VAL', 'E': 'GLU', 'Y': 'TYR', 'M': 'MET'}

        target_resid = int(target_resid)
        for residue in self._annotation:
            resid = residue.get("sequence_number")
            if resid == target_resid:
                resname = residue.get("amino_acid")
                return aa1to3[resname]
            
    def get_segment(self, target_resid: str) -> str:
        """
        Get the three-letter amino acid code for a given residue number.
        Args:
            target_resid (str): The residue number.
        Returns:
            str: The three-letter amino acid code.
        """
        if not hasattr(self, "_annotation"):
            raise RuntimeError("Annotation not loaded for this receptor")

        target_resid = int(target_resid)
        for residue in self._annotation:
            resid = residue.get("sequence_number")
            if resid == target_resid:
                segment = residue.get("protein_segment").lower()
                return segment

    def _load_names(self):
        """
        Load the GPCRdb name for the receptor using its Uniprot ID.
        """
        with open(cfg["paths"]["gpcr_list"]) as fh:
            next(fh)  # Skip header
            for line in fh:
                line = line.strip()
                uniprot_id = line.split(',')[0]
                if uniprot_id == self._uniprot_id:
                    self._uniprot_name = line.split(',')[1]
                    self._gpcrdb_name = line.split(',')[2]
                    self._class = line.split(',')[3]
                    self._subclass1 = line.split(',')[4]
                    self._subclass2 = line.split(',')[5]
                    self._subclass3 = line.split(',')[6]
                    break

    def load_annotation(self, annotation_path: str) -> dict:
        """
        Load residue annotation for the receptor. It also creates a mapping
        of protein segments to their corresponding residue numbers.
        """
        try:
            with open(annotation_path, "r") as json_fh:
                annotation = json.load(json_fh)
        except FileNotFoundError:
            raise FileNotFoundError(f"Annotation file not found: {annotation_path}")

        return annotation

    def make_residue_numbering(self, annotation: dict) -> dict:
        """
        Create a mapping of protein segments to their corresponding residue
        numbers.
        Returns:
            dict: A dictionary mapping protein segments to lists of residue
            numbers.
        """
        residues_numbering = {}
        for residue in annotation:
            protein_segment = residue["protein_segment"]
            if protein_segment is None:
                continue
            if protein_segment.startswith("TM"):
                protein_segment = "tm"
            residues_numbering.setdefault(protein_segment.lower(), [])
            residues_numbering[protein_segment.lower()].append(
                str(residue["sequence_number"]))
        return residues_numbering
    