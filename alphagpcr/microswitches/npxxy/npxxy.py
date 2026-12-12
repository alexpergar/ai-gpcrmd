"""
NPxxY microswitch (Microswitch 6) — MD simulations.

Measures the conformational state of the NPxxY motif (N7.49–P7.50–x7.51–x7.52–Y7.53)
at the cytoplasmic end of TM7.  Two metrics are reported per frame:

  chi1_753         : χ1 dihedral N–Cα–Cβ–Cγ of Y7.53 in degrees (−180 to +180).
                     Canonical rotamer states (Yuan et al. 2014, Nat Commun):
                       YI  (inactive)    χ1 ≈ −60° to −90°  (gauche−)
                       YIII (meta-active) χ1 ≈ 120° to 150°
                       YII  (G-protein active) χ1 ≈ +60° to +90° (gauche+)
                     TYR and PHE both carry a CG atom, so the metric is valid for
                     F7.53 variants (PHE at 7.53) — the hydroxyl interpretation
                     does not apply, but the rotameric classification is retained.
                     NaN if N/CA/CB/CG atoms are absent.

  Y753_D250_CA_dist: Cα–Cα inter-helix distance between Y7.53 (TM7) and D2.50 (TM2),
                     in Å.  In the inactive state the cytoplasmic end of TM7 is
                     positioned toward TM2; the NPxxY inward twist moves it away.
                     This is a reference-structure–free proxy for the backbone
                     displacement that otherwise requires an NPxxY backbone RMSD.
                     NaN when BW 2.50 is not annotated for the receptor.

  CzCz_distance    : Cζ–Cζ distance between Y7.53 and Y5.58 (Å).
                     Metric C from the NPxxY literature: when Y7.53 rotates to YII/YIII
                     its CZ approaches Y5.58 CZ, enabling the water-mediated H-bond
                     network. Active: ~8–9 Å; inactive: ~11–13 Å.
                     NaN when BW 5.58 is not annotated or residue lacks a CZ atom.

Residue identity at 7.53 (resname_753), 2.50 (resname_250), and 5.58 (resname_558) is
stored so non-canonical residues can be filtered downstream.
BW 7.53 is required; receptor is skipped entirely if absent.
BW 2.50 and 5.58 are optional — their metrics become NaN when absent.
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
from alphagpcr.microswitches.npxxy.common import (
    calc_chi1,
    ca_ca_dist,
    select_npxxy_atoms,
)


# ── Core processing ───────────────────────────────────────────────────────────

def process_replicate(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
    state: str,
    replicate: int,
    resid_753: int,
    resname_753: str,
    resid_250: Optional[int],
    resname_250: Optional[str],
    resid_558: Optional[int],
    resname_558: Optional[str],
) -> list[dict]:
    """
    Load a single trajectory replicate and measure NPxxY metrics per frame.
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

    chi1_N, chi1_CA, chi1_CB, chi1_CG, chi2_CD1, y753_CA, d250_CA, y753_CZ, y558_CZ = \
        select_npxxy_atoms(u, resid_753, resid_250, resid_558)

    results = []
    for ts in u.trajectory:
        results.append({
            "uniprotid":         model.get_uniprot_id(),
            "state":             state,
            "replicate":         replicate,
            "frame":             ts.frame,
            "resname_753":       resname_753,
            "resname_250":       resname_250,
            "resname_558":       resname_558,
            "chi1_753":          calc_chi1(chi1_N, chi1_CA, chi1_CB, chi1_CG),
            "chi2_753":          calc_chi1(chi1_CA, chi1_CB, chi1_CG, chi2_CD1),
            "Y753_D250_CA_dist": ca_ca_dist(y753_CA, d250_CA),
            "CzCz_distance":     ca_ca_dist(y753_CZ, y558_CZ),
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
    resid_753 = model.bw2resid("7.53")

    if resid_753 is None:
        logger.warning(
            f"{model.get_uniprot_name()}: BW 7.53 not found in annotation, "
            f"skipping entirely."
        )
        return []

    resname_753 = model.get_resname(str(resid_753))
    resid_250   = model.bw2resid("2.50")
    resname_250 = model.get_resname(str(resid_250)) if resid_250 is not None else None
    resid_558   = model.bw2resid("5.58")
    resname_558 = model.get_resname(str(resid_558)) if resid_558 is not None else None

    logger.info(
        f"  7.53={resname_753}({resid_753})"
        + (f"  2.50={resname_250}({resid_250})" if resid_250 else "  2.50=absent")
        + (f"  5.58={resname_558}({resid_558})" if resid_558 else "  5.58=absent")
    )

    results = []
    for state in cfg["analysis"]["states"]:
        for replicate in cfg["analysis"]["replicates"]:
            results.extend(
                process_replicate(
                    cfg, logger, model, state, replicate,
                    resid_753, resname_753,
                    resid_250, resname_250,
                    resid_558, resname_558,
                )
            )

    return results


def main() -> None:
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["npxxy"])

    outdir = cfg["analysis"]["paths"]["outdir"]
    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("Starting NPxxY (simulations) analysis.")

    all_results = []
    for model in get_all_models():
        if model.get_class() != "A":
            continue
        logger.info(f"Processing {model.get_uniprot_name()}.")
        all_results.extend(process_model(cfg, logger, model))

    outfile = pjoin(outdir, "npxxy.csv")
    write_results(outfile, all_results)
    logger.info(f"Done — {len(all_results)} rows written to {outfile}.")


if __name__ == "__main__":
    main()
