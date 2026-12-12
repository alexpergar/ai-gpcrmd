"""
Shared atom-selection and measurement helpers for NPxxY microswitch analysis.
Used by both npxxy.py (MD simulations) and npxxy_pdbs.py (PDB structures).

NPxxY = N7.49–P7.50–x7.51–x7.52–Y7.53 at the cytoplasmic end of TM7.
Four metrics are reported:
  chi1_753        : χ1 dihedral N–Cα–Cβ–Cγ of Y7.53 in degrees.
  chi2_753        : χ2 dihedral Cα–Cβ–CG–CD1 of Y7.53 in degrees.
  Y753_D250_CA_dist: Cα–Cα inter-helix distance between Y7.53 (TM7) and D2.50 (TM2).
  CzCz_distance   : Cζ–Cζ distance between Y7.53 and Y5.58 (YY motif arm from TM7 side).
"""

from typing import Optional, Tuple

import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import calc_dihedrals
from MDAnalysis.core.groups import AtomGroup


def calc_chi1(
    N: AtomGroup,
    CA: AtomGroup,
    CB: AtomGroup,
    CG: AtomGroup,
) -> Optional[float]:
    """
    χ1 dihedral N–Cα–Cβ–Cγ in degrees (−180 to +180).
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


def ca_ca_dist(ca1: AtomGroup, ca2: AtomGroup) -> Optional[float]:
    """
    Euclidean Cα–Cα distance in Å.
    Returns None if either group is empty.
    """
    if len(ca1) == 0 or len(ca2) == 0:
        return None
    return float(np.linalg.norm(ca1.positions[0] - ca2.positions[0]))


def select_npxxy_atoms(
    u: mda.Universe,
    resid_753: int,
    resid_250: Optional[int],
    resid_558: Optional[int],
    chain: Optional[str] = None,
) -> Tuple[AtomGroup, AtomGroup, AtomGroup, AtomGroup, AtomGroup, AtomGroup, AtomGroup, AtomGroup, AtomGroup]:
    """
    Select all atom groups required for NPxxY measurements.

    Args:
        u: MDAnalysis Universe.
        resid_753: Sequence residue number for BW 7.53 (Y7.53). Required.
        resid_250: Sequence residue number for BW 2.50 (D2.50), or None if absent.
        resid_558: Sequence residue number for BW 5.58 (Y5.58), or None if absent.
        chain: Chain ID for filtering (used in PDB multi-chain structures).

    Returns:
        Tuple of (chi1_N, chi1_CA, chi1_CB, chi1_CG, chi2_CD1,
                  y753_CA, d250_CA, y753_CZ, y558_CZ).
        chi1_* and y753_CA/CZ are from resid_753 (TYR and PHE both have CG, CD1, CZ atoms).
        chi2_CD1: CD1 atom of resid_753, used for χ2 = Cα–Cβ–CG–CD1.
        d250_CA is an empty sentinel when resid_250 is None.
        y558_CZ is an empty sentinel when resid_558 is None.
    """
    pf   = f"chainID {chain} and " if chain else ""
    base = f"{pf}protein and resid {resid_753}"

    chi1_N   = u.select_atoms(f"{base} and name N")
    chi1_CA  = u.select_atoms(f"{base} and name CA")
    chi1_CB  = u.select_atoms(f"{base} and name CB")
    chi1_CG  = u.select_atoms(f"{base} and name CG")
    chi2_CD1 = u.select_atoms(f"{base} and name CD1")
    y753_CA  = chi1_CA  # same atom, aliased for distance calculation
    y753_CZ  = u.select_atoms(f"{base} and name CZ")

    if resid_250 is not None:
        d250_CA = u.select_atoms(f"{pf}protein and resid {resid_250} and name CA")
    else:
        d250_CA = u.select_atoms("protein and resid -1")  # empty sentinel

    if resid_558 is not None:
        y558_CZ = u.select_atoms(f"{pf}protein and resid {resid_558} and name CZ")
    else:
        y558_CZ = u.select_atoms("protein and resid -1")  # empty sentinel

    return chi1_N, chi1_CA, chi1_CB, chi1_CG, chi2_CD1, y753_CA, d250_CA, y753_CZ, y558_CZ
