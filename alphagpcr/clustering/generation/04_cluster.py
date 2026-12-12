"""
DBSCAN clustering of the pocket RMSD matrix of every receptor (the 4th power of
the RMSD is used as the distance matrix). Input and output files are defined in
the config.yaml of this module.
"""

import math
import os

import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN

from alphagpcr.common.utils import load_root_config, load_analysis_config



def get_n_separated_clusters(cluster_labels):
    n_separated_clusters = 0
    previous_cluster = None
    for frame_cluster in cluster_labels:
        if previous_cluster == None or frame_cluster != previous_cluster:
            previous_cluster = frame_cluster
            n_separated_clusters += 1
        else:
            continue
    return n_separated_clusters


def calculate_avg_rmsd_between_groups(df_pivoted, group1_frames, group2_frames):
    rmsds = []
    rmsds_per_group1_frame = df_pivoted.loc[group1_frames, group2_frames].values.tolist()
    # Exclude 0.0 values (comparison against oneself)
    for rmsds_group in rmsds_per_group1_frame:
        rmsds += [ rmsd for rmsd in rmsds_group if rmsd != 0.0 ]
    return (np.mean(rmsds), np.std(rmsds))


def get_pocket_resids_from_csv(csv_path, target_uniprotid):
    with open(csv_path, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        line = line.strip();
        uniprotid, _, _, _, _, pocket_resids = line.split(",")
        if uniprotid.lower() == target_uniprotid.lower():
            return pocket_resids



def main():
    # Arguments.
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["clustering_generation"])
    acfg = cfg["analysis"]

    rmsd_matrix_file = acfg["paths"]["rmsd_matrix_file"]
    rmsd_additional_file = acfg["paths"]["rmsd_additional_file"]
    outdir = acfg["paths"]["outdir_clustering"]
    outfile_suffix = acfg["clustering"]["outfile_suffix"]
    os.makedirs(outdir, exist_ok=True)

    # Clustering parameters.
    EPS = acfg["clustering"]["eps"]
    MIN_SAMPLES = acfg["clustering"]["min_samples"]

    # Initializing the files.
    clustering_uniprot_data_path = os.path.join(outdir, f"clustering_uniprot_data_{outfile_suffix}.csv")
    clustering_cluster_data_path = os.path.join(outdir, f"clustering_cluster_data_{outfile_suffix}.csv")

    # Loading the data.
    print('[*] Loading the .CSV. This can take a while...')
    df = pd.read_csv(rmsd_matrix_file, sep=",")
    df['frame1'] = df['frame1'].astype(int)
    df['frame2'] = df['frame2'].astype(int)

    # Clustering.
    clustering_uniprot_data_fh = open(clustering_uniprot_data_path, "w")
    clustering_cluster_data_fh = open(clustering_cluster_data_path, "w")
    print('uniprotid;n_diff_clusters;n_noise_points;n_separated_fragments;avg_intra_rmsd;avg_inter_rmsd;pocket_resids', file=clustering_uniprot_data_fh)
    print('uniprotid;cluster_id;n_frames;time_ns;intra_rmsd;frames', file=clustering_cluster_data_fh)

    for uniprotid in df['uniprotid'].unique():

        print(f'[*] Processing {uniprotid}...')

        # Getting only the data for the uniprotid.
        df_single = df[df['uniprotid'] == uniprotid]

        # Creating the other half of the matrix with the same values.
        df_swapped = df_single.rename(columns={'frame1': 'frame2', 'frame2': 'frame1'})
        df_full = pd.concat([df_single, df_swapped])
        df_full = df_full.drop_duplicates(subset=['frame1', 'frame2'])

        # Adding the 4th power of the RMSD (to be used as a distance matrix).
        df_full_4th = df_full.copy()
        df_full_4th['rmsd'] = df_full['rmsd'] ** 4

        # Pivoting the matrix
        df_pivoted_4th = df_full_4th.pivot(index='frame2', columns='frame1', values='rmsd').reset_index().drop('frame2', axis=1)
        df_pivoted = df_full.pivot(index='frame2', columns='frame1', values='rmsd').reset_index().drop('frame2', axis=1)

        # DBSCAN clustering.
        dbscan = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES, metric="precomputed")
        dbscan.fit(df_pivoted_4th.values)

        # Get cluster labels
        cluster_labels = dbscan.labels_

        # Get some descriptors.
        n_diff_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
        noise_points = list(cluster_labels).count(-1)
        n_separated_clusters = get_n_separated_clusters(cluster_labels)
    
        # Calculate average intra-group RMSD.
        intra_cluster_rmsds = []
        n_cluster, n_frames = np.unique(cluster_labels, return_counts=True)
        for cluster, n_frames in zip(n_cluster, n_frames):
            # Intra-group RMSD.
            cluster_frames = df_pivoted.index[cluster_labels == cluster]
            intra_rmsd = calculate_avg_rmsd_between_groups(df_pivoted, cluster_frames, cluster_frames)
            if cluster != -1: # Skip noise group for average intra rmsd.
                intra_cluster_rmsds.append(intra_rmsd[0])

            ns = n_frames * 5 # Stride 25, so 0.2 -> 5
            list_frames = " ".join(map(str, cluster_frames.tolist()))

            # Print the results per cluster.
            print(";".join([uniprotid, str(cluster), str(n_frames), str(ns), str(round(intra_rmsd[0], 2)), list_frames]), file=clustering_cluster_data_fh)

        # Calculate average inter-group RMSD.
        inter_cluster_rmsds = []
        for cluster_1 in np.unique(cluster_labels):   
            for cluster_2 in np.unique(cluster_labels):
                # Skip same clusters or noise
                if cluster_1 == cluster_2 or -1 in [cluster_1, cluster_2]:
                    continue
                clusters_frames_1 = df_pivoted.index[cluster_labels == cluster_1]
                clusters_frames_2 = df_pivoted.index[cluster_labels == cluster_2]
                inter_rmsd = calculate_avg_rmsd_between_groups(df_pivoted, clusters_frames_1, clusters_frames_2)
                inter_cluster_rmsds.append(inter_rmsd[0])

        avg_intra_rmsd = round(np.mean(intra_cluster_rmsds), 2)
        avg_inter_rmsd = round(np.mean(inter_cluster_rmsds), 2)

        # Find the pocket resids.
        pocket_resids = get_pocket_resids_from_csv(rmsd_additional_file, uniprotid)

        print(";".join([uniprotid, str(n_diff_clusters), str(noise_points), str(n_separated_clusters), str(avg_intra_rmsd), str(avg_inter_rmsd), pocket_resids]), file=clustering_uniprot_data_fh)

    clustering_uniprot_data_fh.close()
    clustering_cluster_data_fh.close()


if __name__ == "__main__":
    main()
