"""
PIF motif microswitch (Microswitch 4) — MD simulations.

Measures inter-residue distances within the hydrophobic connector triad
P5.50 / I3.40 / F6.44 (TM5/TM3/TM6), which transmits orthosteric signals
to the G-protein interface.  Six metrics per frame:

  I340_F644_CA_dist  : Cα–Cα distance I3.40 (TM3) — F6.44 (TM6), Å.
  I340_F644_COM_dist : Side-chain COM–COM distance I3.40 — F6.44, Å.
  P550_I340_CA_dist  : Cα–Cα distance P5.50 (TM5) — I3.40 (TM3), Å.
  P550_I340_COM_dist : Side-chain COM–COM distance P5.50 — I3.40, Å.
  P550_F644_CA_dist  : Cα–Cα distance P5.50 (TM5) — F6.44 (TM6), Å.
  P550_F644_COM_dist : Side-chain COM–COM distance P5.50 — F6.44, Å.

Side-chain COM uses all non-backbone atoms (backbone = N, CA, C, O).
NaN when a residue is absent from annotation or has no side-chain atoms (Gly).

BW 6.44 required; BW 3.40 and 5.50 optional.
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
from alphagpcr.microswitches.pif_motif.common import (
    ca_ca_dist,
    sc_com_dist,
    select_pif_atoms,
)


# ── Core processing ───────────────────────────────────────────────────────────

def process_replicate(
    cfg: dict,
    logger: logging.Logger,
    model: Model,
    state: str,
    replicate: int,
    resid_340: Optional[int],
    resname_340: Optional[str],
    resid_550: Optional[int],
    resname_550: Optional[str],
    resid_644: int,
    resname_644: str,
) -> list[dict]:
    """
    Load a single trajectory replicate and measure PIF motif metrics per frame.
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

    i340_CA, i340_SC, p550_CA, p550_SC, f644_CA, f644_SC = select_pif_atoms(
        u, resid_340, resid_550, resid_644
    )

    results = []
    for ts in u.trajectory:
        results.append({
            "uniprotid":          model.get_uniprot_id(),
            "state":              state,
            "replicate":          replicate,
            "frame":              ts.frame,
            "resname_340":        resname_340,
            "resname_550":        resname_550,
            "resname_644":        resname_644,
            "I340_F644_CA_dist":  ca_ca_dist(i340_CA, f644_CA),
            "I340_F644_COM_dist": sc_com_dist(i340_SC, f644_SC),
            "P550_I340_CA_dist":  ca_ca_dist(p550_CA, i340_CA),
            "P550_I340_COM_dist": sc_com_dist(p550_SC, i340_SC),
            "P550_F644_CA_dist":  ca_ca_dist(p550_CA, f644_CA),
            "P550_F644_COM_dist": sc_com_dist(p550_SC, f644_SC),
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
    resid_644 = model.bw2resid("6.44")

    if resid_644 is None:
        logger.warning(
            f"{model.get_uniprot_name()}: BW 6.44 not found in annotation, "
            f"skipping entirely."
        )
        return []

    resname_644 = model.get_resname(str(resid_644))
    resid_340   = model.bw2resid("3.40")
    resname_340 = model.get_resname(str(resid_340)) if resid_340 is not None else None
    resid_550   = model.bw2resid("5.50")
    resname_550 = model.get_resname(str(resid_550)) if resid_550 is not None else None

    logger.info(
        f"  6.44={resname_644}({resid_644})"
        + (f"  3.40={resname_340}({resid_340})" if resid_340 else "  3.40=absent")
        + (f"  5.50={resname_550}({resid_550})" if resid_550 else "  5.50=absent")
    )

    results = []
    for state in cfg["analysis"]["states"]:
        for replicate in cfg["analysis"]["replicates"]:
            results.extend(
                process_replicate(
                    cfg, logger, model, state, replicate,
                    resid_340, resname_340,
                    resid_550, resname_550,
                    resid_644, resname_644,
                )
            )

    return results


def main() -> None:
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["pif_motif"])

    outdir = cfg["analysis"]["paths"]["outdir"]
    os.makedirs(outdir, exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("Starting PIF motif (simulations) analysis.")

    all_results = []
    for model in get_all_models():
        if model.get_class() != "A":
            continue
        logger.info(f"Processing {model.get_uniprot_name()}.")
        all_results.extend(process_model(cfg, logger, model))

    outfile = pjoin(outdir, "pif_motif.csv")
    write_results(outfile, all_results)
    logger.info(f"Done — {len(all_results)} rows written to {outfile}.")


if __name__ == "__main__":
    main()
