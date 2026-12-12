"""
Toggle Switch microswitch (Microswitch 3) — MD simulations.

Measures the conformational state of the conserved W6.48 residue (CWxP motif) at the
base of the orthosteric binding pocket.  Two complementary metrics are reported per frame:

  chi1_648        : χ1 dihedral N–Cα–Cβ–Cγ of W6.48 in degrees (−180 to +180).
                    Backbone torsion; constrained by protein geometry and not strongly
                    state-discriminating (~−75° in both states for TRP).
                    NaN if backbone atoms N/CA/CB/CG are absent.

  chi2_648        : χ2 dihedral Cα–Cβ–CG–CD1 of W6.48 in degrees (−180 to +180).
                    Describes the indole ring orientation relative to the backbone.
                    Canonical states (Yuan et al. 2014; Bhatt et al.):
                      inactive: χ2 ≈ +90° to +100° (indole toward TM7/H8)
                      active:   χ2 ≈ −80° to −100° (indole rotated toward TM5/interior)
                    TRP and PHE both carry a CD1 atom, so the metric is valid for
                    F6.48 variants.  NaN if CB/CG/CD1 atoms are absent.

  W648_I340_dist  : Distance (Å) from the W6.48 ring centroid to I3.40 Cβ.
                    TRP ring centroid: 5-membered ring atoms {CG, CD1, NE1, CE2, CZ2}
                    (Zhou et al. eLife 2019).
                    PHE ring centroid: 6-membered ring atoms {CG, CD1, CD2, CE1, CE2, CZ}.
                    NaN if resname has no known ring, I3.40 is absent, or lacks Cβ.

Residue identity at 6.48 (resname_648) and 3.40 (resname_340) is stored so downstream
filtering by amino-acid type is straightforward.
Receptors where BW 6.48 cannot be mapped are skipped entirely (annotation gap).
BW 3.40 is optional — W648_I340_dist becomes NaN if absent.
"""

import logging
import os
from os.path import join as pjoin
from typing import Optional

import MDAnalysis as mda

from alphagpcr.common.model import Model, get_all_models
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.microswitches.toggle_switch.common import (
    calc_chi1,
    ring_centroid_to_cb,
    select_toggle_atoms,
)


# ── Core processing ───────────────────────────────────────────────────────────

def process_replicate(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
    state: str,
    replicate: int,
    resid_648: int,
    resname_648: str,
    resid_340: Optional[int],
    resname_340: Optional[str],
) -> list[dict]:
    """
    Load a single trajectory replicate and measure toggle switch metrics per frame.
    """
    psf  = model.get_psf_path(state)
    traj = model.get_traj_path(state, replicate)

    if not os.path.exists(psf) or not os.path.exists(traj):
        logger.warning(
            f"{model.get_uniprot_name()} {state} rep{replicate}: "
            f"simulation files not found, skipping."
        )
        return []

    logger.info(f"  {state} replicate {replicate}")
    stride = cfg["analysis"]["stride"]
    u = mda.Universe(psf, traj, in_memory=True, in_memory_step=stride)

    chi1_N, chi1_CA, chi1_CB, chi1_CG, chi2_CD1, ring_atoms, i340_CB = select_toggle_atoms(
        u, resid_648, resname_648, resid_340
    )

    results = []
    for ts in u.trajectory:
        results.append({
            "uniprotid":      model.get_uniprot_id(),
            "state":          state,
            "replicate":      replicate,
            "frame":          ts.frame,
            "resname_648":    resname_648,
            "resname_340":    resname_340,
            "chi1_648":       calc_chi1(chi1_N, chi1_CA, chi1_CB, chi1_CG),
            "chi2_648":       calc_chi1(chi1_CA, chi1_CB, chi1_CG, chi2_CD1),
            "W648_I340_dist": ring_centroid_to_cb(ring_atoms, i340_CB),
        })

    return results


def process_model(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
) -> list[dict]:
    """
    Process all states and replicates for a single class A GPCR model.
    """
    resid_648 = model.bw2resid("6.48")

    if resid_648 is None:
        logger.warning(
            f"{model.get_uniprot_name()}: BW 6.48 not found in annotation, "
            f"skipping entirely."
        )
        return []

    resname_648 = model.get_resname(str(resid_648))
    resid_340   = model.bw2resid("3.40")  # None is OK — distance becomes NaN
    resname_340 = model.get_resname(str(resid_340)) if resid_340 is not None else None

    logger.info(
        f"  6.48={resname_648}({resid_648})"
        + (f"  3.40={resname_340}({resid_340})" if resid_340 else "  3.40=absent")
    )

    results = []
    for state in cfg["analysis"]["states"]:
        for replicate in cfg["analysis"]["replicates"]:
            results.extend(
                process_replicate(
                    cfg, logger, model, state, replicate,
                    resid_648, resname_648, resid_340, resname_340,
                )
            )

    return results


def main() -> None:
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["toggle_switch"])

    outdir = cfg["analysis"]["paths"]["outdir"]
    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("Starting Toggle Switch (simulations) analysis.")

    all_results = []
    for model in get_all_models():
        if model.get_class() != "A":
            continue
        logger.info(f"Processing {model.get_uniprot_name()}.")
        all_results.extend(process_model(cfg, logger, model))

    outfile = pjoin(outdir, "toggle_switch.csv")
    write_results(outfile, all_results)
    logger.info(f"Done — {len(all_results)} rows written to {outfile}.")


if __name__ == "__main__":
    main()
