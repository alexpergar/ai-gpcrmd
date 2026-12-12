"""
Shared atom-selection and measurement helpers for PIF motif microswitch analysis.
Used by both pif_motif.py (MD simulations) and pif_motif_pdbs.py (PDB structures).

PIF = P5.50 / I3.40 / F6.44 (hydrophobic connector triad in TM5/TM3/TM6).
Six distance metrics are reported for all three pairwise combinations:
  *_CA_dist  : Cα–Cα inter-helix distance (Å) — backbone proxy.
  *_COM_dist : Side-chain heavy-atom COM–COM distance (Å) — contact proxy.

Pairs (TM3–TM6, TM5–TM3, TM5–TM6):
  I340_F644_CA_dist,  I340_F644_COM_dist
  P550_I340_CA_dist,  P550_I340_COM_dist
  P550_F644_CA_dist,  P550_F644_COM_dist

Side-chain COM uses all non-backbone atoms (backbone = N, CA, C, O).
BW 6.44 is required; BW 3.40 and 5.50 are optional (metrics NaN when absent).
"""

from typing import Optional, Tuple

import numpy as np
import MDAnalysis as mda
from MDAnalysis.core.groups import AtomGroup


def ca_ca_dist(ca1: AtomGroup, ca2: AtomGroup) -> Optional[float]:
    """Euclidean Cα–Cα distance in Å. Returns None if either group is empty."""
    if len(ca1) == 0 or len(ca2) == 0:
        return None
    return float(np.linalg.norm(ca1.positions[0] - ca2.positions[0]))


def sc_com_dist(sc1: AtomGroup, sc2: AtomGroup) -> Optional[float]:
    """
    Euclidean distance between side-chain heavy-atom centres of mass (Å).
    Returns None if either group is empty (Gly has no side chain; absent residue).
    """
    if len(sc1) == 0 or len(sc2) == 0:
        return None
    return float(np.linalg.norm(sc1.center_of_mass() - sc2.center_of_mass()))


def select_pif_atoms(
    u: mda.Universe,
    resid_340: Optional[int],
    resid_550: Optional[int],
    resid_644: int,
    chain: Optional[str] = None,
) -> Tuple[AtomGroup, AtomGroup, AtomGroup, AtomGroup, AtomGroup, AtomGroup]:
    """
    Select Cα and side-chain atoms for the three PIF residues.

    Args:
        u: MDAnalysis Universe.
        resid_340: Sequence residue number for BW 3.40 (I3.40), or None.
        resid_550: Sequence residue number for BW 5.50 (P5.50), or None.
        resid_644: Sequence residue number for BW 6.44 (F6.44). Required.
        chain: Chain ID for filtering (multi-chain PDB structures).

    Returns:
        Tuple: (i340_CA, i340_SC, p550_CA, p550_SC, f644_CA, f644_SC)
        *_SC contains all non-backbone atoms (backbone = N, CA, C, O).
        Empty sentinel groups are returned for absent/optional residues.
    """
    pf    = f"chainID {chain} and " if chain else ""
    empty = u.select_atoms("protein and resid -1")

    def _select(resid: int) -> Tuple[AtomGroup, AtomGroup]:
        base = f"{pf}protein and resid {resid}"
        ca   = u.select_atoms(f"{base} and name CA")
        sc   = u.select_atoms(f"{base} and not backbone")
        return ca, sc

    if resid_340 is not None:
        i340_CA, i340_SC = _select(resid_340)
    else:
        i340_CA = i340_SC = empty

    if resid_550 is not None:
        p550_CA, p550_SC = _select(resid_550)
    else:
        p550_CA = p550_SC = empty

    f644_CA, f644_SC = _select(resid_644)

    return i340_CA, i340_SC, p550_CA, p550_SC, f644_CA, f644_SC
