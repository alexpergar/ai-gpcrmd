#!/usr/bin/env python3
"""
Compute DBSCAN parameter sensitivity grids for all receptors in the RMSD file.

For every receptor and every (EPS, MIN_SAMPLES) combination, DBSCAN is run on:
  - the raw RMSD distance matrix
  - the RMSD^4 distance matrix (used in the original analysis)

Two metrics are recorded for each fit:
  - number of clusters (excluding noise)
  - percentage of noise frames

Results are stored per-receptor in a .npz file that the plotting notebook can
load directly without re-running DBSCAN.

Usage
-----
    python compute_cluster_grids.py \\
        --rmsd_file /path/to/rmsd_universal_pocket.csv \\
        --output    /path/to/cluster_grids.npz

Tip: to run only a subset of receptors (e.g. for a quick test), pass
    --uniprotids p08908 p07550 p41595
"""

import argparse
import gc
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

# ---------------------------------------------------------------------------
# Parameter sweep — keep these in sync with the plotting notebook
# ---------------------------------------------------------------------------
EPS_VALUES         = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
MIN_SAMPLES_VALUES = [4, 8, 12, 16, 20, 24, 28, 32]

# Only these 4 columns are needed; skipping frame*_state/replicate columns
# cuts the in-memory size by ~60 %.
_USECOLS = ['uniprotid', 'frame1', 'frame2', 'rmsd']

# Compact dtypes reduce memory further (~3–4x vs pandas defaults).
# frame indices fit in int16 (max 1199); rmsd precision is fine as float32.
_DTYPES  = {'uniprotid': 'category', 'frame1': 'int16', 'frame2': 'int16', 'rmsd': 'float32'}


def prepare_matrices(df):
    """Return (matrix_raw, matrix_4th) from a single-receptor RMSD DataFrame."""
    df = df[['frame1', 'frame2', 'rmsd']].copy()
    df['frame1'] = df['frame1'].astype(int)
    df['frame2'] = df['frame2'].astype(int)

    df_swapped = df.rename(columns={'frame1': 'frame2', 'frame2': 'frame1'})
    df_full = (
        pd.concat([df, df_swapped])
        .drop_duplicates(subset=['frame1', 'frame2'])
    )

    matrix_raw = (
        df_full
        .pivot(index='frame2', columns='frame1', values='rmsd')
        .reset_index()
        .drop('frame2', axis=1)
        .values
    )
    matrix_4th = matrix_raw ** 4
    return matrix_raw, matrix_4th


def run_dbscan_grid(data_matrix, eps_values, min_samples_values):
    """Run DBSCAN for every (eps, min_samples) pair.

    Returns
    -------
    n_clusters_grid : ndarray, shape (len(min_samples_values), len(eps_values))
    noise_pct_grid  : same shape — % of frames labelled as noise
    """
    n_clusters_grid = np.zeros((len(min_samples_values), len(eps_values)))
    noise_pct_grid  = np.zeros((len(min_samples_values), len(eps_values)))
    n_frames = data_matrix.shape[0]

    for i, min_s in enumerate(min_samples_values):
        for j, eps in enumerate(eps_values):
            labels = DBSCAN(
                eps=eps, min_samples=min_s, metric="precomputed"
            ).fit_predict(data_matrix)
            n_clusters            = len(set(labels)) - (1 if -1 in labels else 0)
            n_clusters_grid[i, j] = n_clusters
            noise_pct_grid[i, j]  = np.sum(labels == -1) / n_frames * 100

    return n_clusters_grid, noise_pct_grid


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--rmsd_file',  required=True,
                        help='Path to the RMSD CSV file')
    parser.add_argument('--output',     required=True,
                        help='Destination path for the .npz results file')
    parser.add_argument('--uniprotids', nargs='+', default=None,
                        help='Optional subset of UniProt IDs to process')
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load only the 4 needed columns with compact dtypes, then immediately
    # split into a per-receptor dict and free the monolithic DataFrame.
    # This keeps peak RSS well below loading the full wide CSV at once.
    # ------------------------------------------------------------------
    print(f"Loading {args.rmsd_file} ...", flush=True)
    df_original = pd.read_csv(
        args.rmsd_file,
        sep=",",
        usecols=_USECOLS,
        dtype=_DTYPES,
    )
    print(f"  {len(df_original):,} rows loaded. Splitting by receptor ...", flush=True)

    # reset_index creates real copies so del df_original actually frees RAM
    receptor_data = {
        str(uid): grp.reset_index(drop=True)
        for uid, grp in df_original.groupby('uniprotid', observed=True)
    }
    del df_original
    gc.collect()

    if args.uniprotids:
        all_uniprotids = args.uniprotids
    else:
        all_uniprotids = list(receptor_data.keys())

    n_receptors = len(all_uniprotids)
    print(f"Processing {n_receptors} receptor(s).", flush=True)

    grid_shape = (len(MIN_SAMPLES_VALUES), len(EPS_VALUES))

    all_n_clusters_4th = np.zeros((n_receptors, *grid_shape))
    all_noise_pct_4th  = np.zeros((n_receptors, *grid_shape))
    all_n_clusters_raw = np.zeros((n_receptors, *grid_shape))
    all_noise_pct_raw  = np.zeros((n_receptors, *grid_shape))
    ok_mask            = np.ones(n_receptors, dtype=bool)

    for idx, uid in enumerate(all_uniprotids):
        print(f"[{idx + 1}/{n_receptors}] {uid}", end="  ", flush=True)
        try:
            # pop() removes the entry from the dict, freeing its memory
            df_receptor = receptor_data.pop(uid)

            mat_raw, mat_4th = prepare_matrices(df_receptor)
            del df_receptor

            all_n_clusters_4th[idx], all_noise_pct_4th[idx] = run_dbscan_grid(
                mat_4th, EPS_VALUES, MIN_SAMPLES_VALUES
            )
            all_n_clusters_raw[idx], all_noise_pct_raw[idx] = run_dbscan_grid(
                mat_raw, EPS_VALUES, MIN_SAMPLES_VALUES
            )
            del mat_raw, mat_4th
            print("OK", flush=True)
        except Exception as exc:
            ok_mask[idx] = False
            print(f"FAILED: {exc}", flush=True)

    n_ok = int(ok_mask.sum())
    print(f"\nDone: {n_ok}/{n_receptors} receptors OK.", flush=True)

    np.savez_compressed(
        args.output,
        uniprotids         = np.array(all_uniprotids, dtype=str),
        ok_mask            = ok_mask,
        eps_values         = np.array(EPS_VALUES),
        min_samples_values = np.array(MIN_SAMPLES_VALUES),
        n_clusters_4th     = all_n_clusters_4th,
        noise_pct_4th      = all_noise_pct_4th,
        n_clusters_raw     = all_n_clusters_raw,
        noise_pct_raw      = all_noise_pct_raw,
    )
    print(f"Saved → {args.output}", flush=True)


if __name__ == '__main__':
    main()