"""
TM backbone pairwise RMSD matrix for cluster intra/inter analysis.

For each GPCR receptor, all frames from active and inactive MD simulations
(3 replicates each, stride-sampled) are collected and their transmembrane (TM)
Cα coordinates are extracted. Frames are globally aligned via the Kabsch
algorithm and a symmetric pairwise RMSD matrix is computed.

This matrix is intended for downstream computation of intra- and inter-cluster
backbone RMSD, which characterises the structural distinctness of the
orthosteric-pocket clusters.

Outputs per receptor (written to results/rmsd_tm_clusters/):
  {uniprotid}_rmsd_matrix.npz  — float32 symmetric matrix (N×N) under key
                                  'rmsd_matrix', where N is the total number of
                                  sampled frames across all states/replicates.
  {uniprotid}_frame_index.csv  — maps each matrix row/column index to the
                                  originating state, replicate, and trajectory
                                  frame number.

Frame ordering in the matrix follows: states (outer) → replicates (middle) →
trajectory frames (inner), matching the ordering used in the clustering
analysis.

Algorithm — vectorised Kabsch RMSD:
  1. Centre each frame by subtracting its TM Cα centroid.
  2. For every coordinate pair (p, q) ∈ {x,y,z}², compute the (N×N) slice of
     the cross-covariance matrix H using a single BLAS matrix multiplication.
  3. Obtain the singular values of each 3×3 H[i,j] via batched numpy SVD.
  4. RMSD²[i,j] = (||a_c||² + ||b_c||² − 2·ΣS[i,j]) / n_atoms.

The reflection correction (det < 0 case of Kabsch) is omitted; reflections are
negligible for protein TM backbone comparisons.
"""

import logging
import os
import time
from os.path import join as pjoin
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import MDAnalysis as mda

from alphagpcr.common.model import Model, get_all_models
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.logger import setup_logger


# ---------------------------------------------------------------------------
# Frame collection
# ---------------------------------------------------------------------------

def _build_tm_ca_selection(tm_resids: list[str]) -> str:
    """Build an MDAnalysis selection string for TM Cα atoms.

    Args:
        tm_resids: Residue IDs annotated as transmembrane (as strings).

    Returns:
        MDAnalysis selection string selecting Cα atoms for those residues.
    """
    resid_str = " ".join(tm_resids)
    return f"protein and name CA and resid {resid_str}"


def _load_replicate_positions(
    psf: str,
    traj: str,
    selection: str,
    stride: int,
    state: str,
    replicate: int,
    logger: logging.Logger,
    start_matrix_idx: int,
) -> tuple[Optional[np.ndarray], list[dict]]:
    """Load TM Cα positions for a single trajectory replicate.

    Reads every ``stride``-th frame into memory and returns an array of
    Cα coordinates together with metadata records linking each row to its
    originating (state, replicate, frame).

    Args:
        psf: Path to the PSF topology file.
        traj: Path to the XTC trajectory file.
        selection: MDAnalysis atom selection string for TM Cα atoms.
        stride: Step used when sampling frames (every nth frame is loaded).
        state: Simulation state label (e.g. ``'active'``).
        replicate: Replicate number (1-indexed).
        logger: Logger instance.
        start_matrix_idx: Matrix row index assigned to the first frame of
            this replicate.

    Returns:
        A tuple ``(positions, frame_records)`` where ``positions`` is a float64
        array of shape ``(n_sampled_frames, n_atoms, 3)`` and ``frame_records``
        is a list of dicts with keys ``matrix_idx``, ``state``, ``replicate``,
        and ``frame``.  Returns ``(None, [])`` if simulation files are absent.
    """
    if not os.path.exists(psf) or not os.path.exists(traj):
        logger.warning(
            f"  {state} rep{replicate}: simulation files not found, skipping."
        )
        return None, []

    logger.info(f"  Loading {state} replicate {replicate}.")
    u = mda.Universe(psf, traj, in_memory=True, in_memory_step=stride)
    ca_sel = u.select_atoms(selection)

    if len(ca_sel) == 0:
        logger.warning(
            f"  {state} rep{replicate}: no TM Cα atoms found with selection "
            f"'{selection}', skipping."
        )
        return None, []

    logger.info(
        f"  {state} rep{replicate}: {len(u.trajectory)} sampled frames, "
        f"{len(ca_sel)} TM Cα atoms."
    )

    positions_list = []
    frame_records = []
    for idx, ts in enumerate(u.trajectory):
        positions_list.append(ca_sel.positions.copy())
        frame_records.append({
            "matrix_idx": start_matrix_idx + idx,
            "state":      state,
            "replicate":  replicate,
            "frame":      ts.frame,
        })

    return np.stack(positions_list), frame_records


def collect_tm_ca_positions(
    model: Model,
    cfg: dict,
    logger: logging.Logger,
) -> tuple[Optional[np.ndarray], list[dict]]:
    """Collect TM Cα positions for all states and replicates of a receptor.

    Iterates over states and replicates as specified in ``cfg['analysis']``,
    loading each trajectory at the configured stride.  The atom selection is
    determined once from the receptor's TM annotation; all trajectories must
    contain at least those residues (a warning is logged if any are absent).

    Args:
        model: Model instance for the receptor.
        cfg: Configuration dictionary (root merged with analysis config).
        logger: Logger instance.

    Returns:
        A tuple ``(positions, frame_records)`` where ``positions`` is a float64
        array of shape ``(N_total, n_tm_atoms, 3)`` and ``frame_records`` is a
        list of dicts (one per frame) with keys ``matrix_idx``, ``state``,
        ``replicate``, ``frame``.  Returns ``(None, [])`` if no frames could
        be loaded.
    """
    tm_resids = model.get_segment_resids().get("tm", [])
    if not tm_resids:
        logger.warning(
            f"{model.get_uniprot_name()}: no TM residues found in annotation, "
            f"skipping."
        )
        return None, []

    selection = _build_tm_ca_selection(tm_resids)
    states    = cfg["analysis"]["states"]
    replicates = cfg["analysis"]["replicates"]
    stride    = cfg["analysis"]["stride"]

    all_positions: list[np.ndarray] = []
    all_records:   list[dict]       = []
    n_atoms_ref: Optional[int] = None

    for state in states:
        try:
            psf = model.get_psf_path(state)
        except FileNotFoundError:
            logger.warning(
                f"{model.get_uniprot_name()} {state}: PSF not found, skipping state."
            )
            continue

        for rep in replicates:
            try:
                traj = model.get_traj_path(state, rep)
            except FileNotFoundError:
                logger.warning(
                    f"{model.get_uniprot_name()} {state} rep{rep}: "
                    f"trajectory not found, skipping replicate."
                )
                continue

            start_idx = len(all_records)
            positions, records = _load_replicate_positions(
                psf, traj, selection, stride, state, rep, logger, start_idx
            )

            if positions is None:
                continue

            # Enforce consistent atom count across all trajectories.
            if n_atoms_ref is None:
                n_atoms_ref = positions.shape[1]
            elif positions.shape[1] != n_atoms_ref:
                logger.warning(
                    f"{model.get_uniprot_name()} {state} rep{rep}: "
                    f"TM Cα count {positions.shape[1]} differs from reference "
                    f"{n_atoms_ref}; skipping this replicate."
                )
                continue

            all_positions.append(positions)
            all_records.extend(records)

    if not all_positions:
        logger.warning(
            f"{model.get_uniprot_name()}: no frames collected, skipping."
        )
        return None, []

    # Correct matrix_idx values after any skipped replicates.
    stacked = np.concatenate(all_positions, axis=0)
    for i, rec in enumerate(all_records):
        rec["matrix_idx"] = i

    return stacked, all_records


# ---------------------------------------------------------------------------
# RMSD matrix computation
# ---------------------------------------------------------------------------

def compute_pairwise_rmsd_matrix(
    positions: np.ndarray,
    logger: logging.Logger,
) -> np.ndarray:
    """Compute the pairwise TM Cα RMSD matrix via the vectorised Kabsch algorithm.

    Each frame pair (i, j) is superimposed optimally (translation + rotation)
    before RMSD is measured.  The computation avoids a Python-level double loop
    by:

    1. Centring every frame to remove translational degrees of freedom.
    2. Computing all N² cross-covariance matrices H[i,j] = pc[i].T @ pc[j]
       using 9 BLAS matrix multiplications (one per coordinate pair (p,q)).
    3. Extracting singular values via batched numpy SVD on the (N, N, 3, 3)
       tensor.
    4. Applying the Kabsch formula:
       RMSD²[i,j] = (||a_c||² + ||b_c||² − 2·ΣS[i,j]) / n_atoms.

    The reflection correction (sign flip of the smallest singular value when
    det(U·Vt) < 0) is omitted because reflections are negligible for protein
    TM backbone comparisons.

    Args:
        positions: Float64 array of shape ``(N, A, 3)`` — N frames, A TM Cα
            atoms, 3 Cartesian coordinates.
        logger: Logger instance used to report timing of the main steps.

    Returns:
        Symmetric float32 RMSD matrix of shape ``(N, N)`` in Angstroms.
        The diagonal is zero by construction.
    """
    n_frames, n_atoms, _ = positions.shape
    logger.info(
        f"  Computing pairwise RMSD matrix: {n_frames} frames × {n_atoms} TM Cα atoms."
    )

    # Step 1 — centre each frame.
    centers = positions.mean(axis=1, keepdims=True)  # (N, 1, 3)
    pc = positions - centers                          # (N, A, 3)

    # Squared norm of each centred frame.
    sq_norms = (pc ** 2).sum(axis=(1, 2))             # (N,)

    # Step 2 — build cross-covariance matrices H[i,j] = pc[i].T @ pc[j].
    # H has shape (N, N, 3, 3); each (p,q) slice is a BLAS (N,A)@(A,N) call.
    t0 = time.perf_counter()
    H = np.zeros((n_frames, n_frames, 3, 3), dtype=np.float64)
    for p in range(3):
        for q in range(3):
            H[:, :, p, q] = pc[:, :, p] @ pc[:, :, q].T
    logger.info(
        f"  Cross-covariance matrices built in {time.perf_counter() - t0:.1f}s."
    )

    # Step 3 — batched SVD; only singular values needed.
    t0 = time.perf_counter()
    S = np.linalg.svd(H, compute_uv=False)           # (N, N, 3)
    logger.info(f"  Batched SVD completed in {time.perf_counter() - t0:.1f}s.")

    # Step 4 — Kabsch RMSD.
    sq_rmsd = (
        sq_norms[:, None] + sq_norms[None, :] - 2.0 * S.sum(axis=2)
    ) / n_atoms
    rmsd_matrix = np.sqrt(np.clip(sq_rmsd, 0.0, None)).astype(np.float32)
    np.fill_diagonal(rmsd_matrix, 0.0)

    return rmsd_matrix


# ---------------------------------------------------------------------------
# Per-receptor orchestration
# ---------------------------------------------------------------------------

def process_model(
    model: Model,
    cfg: dict,
    logger: logging.Logger,
) -> None:
    """Compute and save the pairwise TM RMSD matrix for a single receptor.

    Skips the receptor if output files already exist.  Writes two files to
    ``cfg['analysis']['paths']['outdir']``:

    * ``{uniprotid}_rmsd_matrix.npz`` — compressed float32 matrix.
    * ``{uniprotid}_frame_index.csv`` — frame metadata table.

    Args:
        model: Model instance for the receptor.
        cfg: Merged configuration dictionary.
        logger: Logger instance.
    """
    uid     = model.get_uniprot_id()
    outdir  = cfg["analysis"]["paths"]["outdir"]
    mat_path   = pjoin(str(outdir), f"{uid}_rmsd_matrix.npz")
    index_path = pjoin(str(outdir), f"{uid}_frame_index.csv")

    if os.path.exists(mat_path) and os.path.exists(index_path):
        logger.info(f"{model.get_uniprot_name()}: output already exists, skipping.")
        return

    logger.info(f"Processing {model.get_uniprot_name()} ({uid}).")

    positions, frame_records = collect_tm_ca_positions(model, cfg, logger)
    if positions is None:
        return

    logger.info(
        f"  {len(frame_records)} frames collected "
        f"({positions.shape[1]} TM Cα atoms per frame)."
    )

    t_total = time.perf_counter()
    rmsd_matrix = compute_pairwise_rmsd_matrix(positions, logger)
    logger.info(
        f"  RMSD matrix computed in {time.perf_counter() - t_total:.1f}s. "
        f"Shape: {rmsd_matrix.shape}."
    )

    np.savez_compressed(mat_path, rmsd_matrix=rmsd_matrix)
    logger.info(f"  Matrix saved → {mat_path}")

    pd.DataFrame(frame_records).to_csv(index_path, index=False)
    logger.info(f"  Frame index saved → {index_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the TM backbone pairwise RMSD analysis for all receptors.

    Loads configuration, sets up logging, and iterates over all receptors in
    the GPCR list.  No GPCR-class filter is applied.
    """
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["tm_backbone_rmsd"])

    outdir = cfg["analysis"]["paths"]["outdir"]
    os.makedirs(str(outdir), exist_ok=True)
    logger = setup_logger(outdir)
    logger.info("Starting rmsd_tm_clusters analysis.")

    n_done = 0
    for model in get_all_models():
        process_model(model, cfg, logger)
        n_done += 1

    logger.info(f"Done — processed {n_done} receptors.")


if __name__ == "__main__":
    main()
