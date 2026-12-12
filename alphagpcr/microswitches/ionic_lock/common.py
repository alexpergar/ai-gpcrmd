"""
Shared helpers for ionic lock distance measurements.
Used by both ionic_lock.py (MD simulations) and ionic_lock_pdbs.py (PDB structures).
"""

from typing import Optional, Tuple

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.distances import distance_array
from MDAnalysis.core.groups import AtomGroup


def get_o_atom_names(resname: str) -> Optional[str]:
    """
    Return carboxylate oxygen atom names for ASP or GLU, else None.

    Args:
        resname: Three-letter amino acid code.

    Returns:
        Space-separated atom name string ('OE1 OE2' or 'OD1 OD2'), or None.
    """
    if resname == "GLU":
        return "OE1 OE2"
    if resname == "ASP":
        return "OD1 OD2"
    return None


def select_ionic_lock_atoms(
    u: mda.Universe,
    resid_350: int,
    resid_630: int,
    o_atoms: str,
    chain: Optional[str] = None,
) -> Tuple[AtomGroup, AtomGroup, AtomGroup, AtomGroup]:
    """
    Select the four atom groups needed for ionic lock distance calculations.

    Args:
        u: MDAnalysis Universe.
        resid_350: Sequence residue number for BW 3.50 (R3.50).
        resid_630: Sequence residue number for BW 6.30 (E/D 6.30).
        o_atoms: Space-separated carboxylate oxygen names ('OE1 OE2' or 'OD1 OD2').
        chain: Chain ID for filtering (used in PDB multi-chain structures).

    Returns:
        Tuple of (r350_N, e630_O, r350_CB, e630_CB) AtomGroups.
    """
    chain_filter = f"chainID {chain} and " if chain else ""
    r350_N = u.select_atoms(
        f"{chain_filter}protein and resid {resid_350} and name NE NH1 NH2"
    )
    e630_O = u.select_atoms(
        f"{chain_filter}protein and resid {resid_630} and name {o_atoms}"
    )
    r350_CB = u.select_atoms(
        f"{chain_filter}protein and resid {resid_350} and name CB"
    )
    e630_CB = u.select_atoms(
        f"{chain_filter}protein and resid {resid_630} and name CB"
    )
    return r350_N, e630_O, r350_CB, e630_CB


def compute_ionic_lock_distances(
    r350_N: AtomGroup,
    e630_O: AtomGroup,
    r350_CB: AtomGroup,
    e630_CB: AtomGroup,
) -> Tuple[float, float]:
    """
    Compute both ionic lock distance metrics for the current frame.

    Args:
        r350_N:  Guanidinium N atoms of R3.50 (NE, NH1, NH2).
        e630_O:  Carboxylate O atoms of E/D 6.30 (OE1/OE2 or OD1/OD2).
        r350_CB: Cβ atom of R3.50.
        e630_CB: Cβ atom of E/D 6.30.

    Returns:
        Tuple of (min_NO_distance, CbCb_distance) in Angstroms.
    """
    d_mat = distance_array(r350_N.positions, e630_O.positions)
    min_no = float(d_mat.min())
    cb_cb = float(np.linalg.norm(r350_CB.positions[0] - e630_CB.positions[0]))
    return min_no, cb_cb
