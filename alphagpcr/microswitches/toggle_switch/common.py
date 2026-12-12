"""
Shared atom-selection helpers for Toggle Switch microswitch analysis (W6.48 / CWxP).
Used by both toggle_switch.py (MD simulations) and toggle_switch_pdbs.py (PDB structures).
"""

from typing import Optional, Tuple

import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import calc_dihedrals
from MDAnalysis.core.groups import AtomGroup


def get_ring_atom_names(resname: str) -> Optional[str]:
    """
    Return the MDAnalysis atom name string for the ring used in centroid calculation.

    TRP: 5-membered indole ring (as in Zhou et al. eLife 2019).
    PHE: 6-membered phenyl ring.
    Returns None for residues without a known aromatic ring.
    """
    if resname == "TRP":
        return "CG CD1 NE1 CE2 CZ2"
    if resname == "PHE":
        return "CG CD1 CD2 CE1 CE2 CZ"
    return None


def calc_chi1(
    N: AtomGroup,
    CA: AtomGroup,
    CB: AtomGroup,
    CG: AtomGroup,
) -> Optional[float]:
    """
    χ1 dihedral N–Cα–Cβ–Cγ in degrees.
    Returns None if any atom group is empty.
    """
    if any(len(g) == 0 for g in (N, CA, CB, CG)):
        return None
    rad = calc_dihedrals(
        N.positions,
        CA.positions,
        CB.positions,
        CG.positions,
    )
    return float(np.degrees(rad[0]))


def ring_centroid_to_cb(
    ring_atoms: AtomGroup,
    cb_atom: AtomGroup,
) -> Optional[float]:
    """
    Distance from the mean position of ring_atoms to cb_atom[0].
    Returns None if either group is empty.
    """
    if len(ring_atoms) == 0 or len(cb_atom) == 0:
        return None
    centroid = ring_atoms.positions.mean(axis=0)
    return float(np.linalg.norm(centroid - cb_atom.positions[0]))


def select_toggle_atoms(
    u: mda.Universe,
    resid_648: int,
    resname_648: str,
    resid_340: Optional[int],
    chain: Optional[str] = None,
) -> Tuple[AtomGroup, AtomGroup, AtomGroup, AtomGroup, AtomGroup, AtomGroup, AtomGroup]:
    """
    Select all atom groups required for toggle switch measurements.

    Args:
        u: MDAnalysis Universe.
        resid_648: Sequence residue number for BW 6.48 (W6.48).
        resname_648: Three-letter residue name at 6.48 (used to pick ring atoms).
        resid_340: Sequence residue number for BW 3.40, or None if absent.
        chain: Chain ID for filtering (used in PDB multi-chain structures).

    Returns:
        Tuple of (chi1_N, chi1_CA, chi1_CB, chi1_CG, chi2_CD1, ring_atoms, i340_CB).
        chi2_CD1 is CD1 of W6.48 — used to compute χ2 = Cα–Cβ–CG–CD1 (indole flip).
        ring_atoms is empty when resname_648 has no known aromatic ring.
        i340_CB is an empty sentinel group when resid_340 is None.
    """
    pf = f"chainID {chain} and " if chain else ""
    base = f"{pf}protein and resid {resid_648}"

    chi1_N   = u.select_atoms(f"{base} and name N")
    chi1_CA  = u.select_atoms(f"{base} and name CA")
    chi1_CB  = u.select_atoms(f"{base} and name CB")
    chi1_CG  = u.select_atoms(f"{base} and name CG")
    chi2_CD1 = u.select_atoms(f"{base} and name CD1")

    ring_names = get_ring_atom_names(resname_648)
    if ring_names is not None:
        ring_atoms = u.select_atoms(f"{base} and name {ring_names}")
    else:
        ring_atoms = u.select_atoms("protein and resid -1")  # empty sentinel

    if resid_340 is not None:
        i340_CB = u.select_atoms(f"{pf}protein and resid {resid_340} and name CB")
    else:
        i340_CB = u.select_atoms("protein and resid -1")  # empty sentinel

    return chi1_N, chi1_CA, chi1_CB, chi1_CG, chi2_CD1, ring_atoms, i340_CB
