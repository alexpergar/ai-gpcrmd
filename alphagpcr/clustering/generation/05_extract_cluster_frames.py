"""
This scripts takes the clustering results from the clustering step, finds the
average frame per cluster and extracts the closest frame to this average.

The closest frames are written as PDBs in the output folder, and a line per
cluster (uniprotid;cluster;frame;state;replicate;replicate frame;rmsd) is
printed to the standard output.
"""


import os

import pandas as pd
import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import align

from alphagpcr.common.utils import load_root_config, load_analysis_config


cfg = load_root_config()
cfg = load_analysis_config(cfg, cfg["configs"]["clustering_generation"])
acfg = cfg["analysis"]

SIMS_DIR = acfg["paths"]["sims_dir"]

STRIDE = acfg["stride"]
N_FRAMES = acfg["extract_cluster_frames"]["n_frames"] # 1 us
N_FRAMES_REPLICATE = N_FRAMES / STRIDE

outfile_suffix = acfg["clustering"]["outfile_suffix"]
percluster_csv_path = os.path.join(acfg["paths"]["outdir_clustering"], f"clustering_cluster_data_{outfile_suffix}.csv")
general_csv_path = os.path.join(acfg["paths"]["outdir_clustering"], f"clustering_uniprot_data_{outfile_suffix}.csv")
output_folder = acfg["paths"]["outdir_closest_pdbs"]


def read_percluster_csv(csv_path):
    """
    Read the csv file with the per cluster clustering results.
    """
    clusters_dict = {}
    with open(csv_path, 'r') as f:
        lines = f.readlines()

    for line in lines[1:]:
        line = line.strip()
        [ uniprotid, cluster_id, n_frames,
          time_ns, intra_rmsd, frames ] = line.split(";")
        frames = frames.split(" ")
        clusters_dict.setdefault(uniprotid, {})
        clusters_dict[uniprotid].setdefault(cluster_id, {})
        clusters_dict[uniprotid][cluster_id]['n_frames'] = n_frames
        clusters_dict[uniprotid][cluster_id]['time_ns'] = time_ns
        clusters_dict[uniprotid][cluster_id]['intra_rmsd'] = intra_rmsd
        clusters_dict[uniprotid][cluster_id]['frames'] = frames

    return clusters_dict


def read_general_csv(csv_path):
    """
    Read the csv file with the general clustering results.
    """
    clusters_dict = {}
    with open(csv_path, 'r') as f:
        lines = f.readlines()

    for line in lines[1:]:
        line = line.strip()
        [ uniprotid, _, _, _, _, _, pocket_resids ] = line.split(";")
        clusters_dict.setdefault(uniprotid, pocket_resids)
    
    return clusters_dict


def load_simulation_replicates(uniprotid, state):
    """
    Load the three trajectories of a receptor.
    """
    target_dir = os.path.join(SIMS_DIR, uniprotid, state)
    psf = os.path.join(target_dir, 'structure.psf')
    rep_1 = os.path.join(target_dir, 'wrapped_aligned_x1.xtc')
    rep_2 = os.path.join(target_dir, 'wrapped_aligned_x2.xtc')
    rep_3 = os.path.join(target_dir, 'wrapped_aligned_x3.xtc')

    u = mda.Universe(psf, rep_1, rep_2, rep_3, in_memory=True, in_memory_step=STRIDE)
    return u


def absframe_2_repframe(frame):
    """
    Convert an absolute frame to a replicate frame.
    """
    if frame > (N_FRAMES_REPLICATE * 3) - 1: # Active is from 0 to 599
        state = 'inactive'
    else:
        state = 'active'

    replicate = int(frame // N_FRAMES_REPLICATE)+1
    frame = int(frame - ((replicate-1) * N_FRAMES_REPLICATE))
    if state == 'inactive':
        replicate -= 3

    return [state, replicate, frame]


def repframe_2_absframe(state, replicate, frame):
    """
    Convert an replicate frame to a absolute frame.
    """
    if state == 'inactive':
        replicate += 3
    return int((replicate-1) * N_FRAMES_REPLICATE + frame)


def align_sim_to_pocket(u_to_align, u_ref, resids_to_align):
    """
    Aligns the whole simulation to the binding pocket.

    Parameters:
    sim (Simulation): The simulation object to align.
    resids_to_align (list): A list of residue IDs to align.
    to_frame (int): The frame number to align to.
    """
    u_ref.trajectory[0]
    selection_str = ('protein and not backbone and not name H* and resid ' + ' '.join(resids_to_align))
    align.AlignTraj(
        u_to_align,
        u_ref,
        select=selection_str,
        match_atoms=True,
        in_memory=True
    ).run()


def get_average_positions(active_universe, inactive_universe, frames, resids):
    """
    Get the positions of the atoms in the given frames.
    """
    resids_string = " ".join(resids)

    positions = []
    for frame in frames:

        if frame >= N_FRAMES_REPLICATE*3:
            frame_3_reps = int(frame - N_FRAMES_REPLICATE*3)
            universe = inactive_universe
        else:
            frame_3_reps = frame
            universe = active_universe
        
        universe.trajectory[frame_3_reps]
        positions.append(universe.select_atoms(
            f'protein and not name H* and resid {resids_string}').positions.copy())
    return np.array(positions).mean(axis=0)


def closest_frame_to_average(active_universe, inactive_universe, frames, resids, average_positions):
    """
    Finds the closest frame to the average cluster frame based on RMSD.

    Parameters:
    active_universe (Universe): The active universe object.
    inactive_universe (Universe): The inactive universe object.
    frames (list): List of frame indices.
    resids (list): List of residue IDs.
    average_positions (array-like): The average positions of the cluster frame.

    Returns:
    tuple: A tuple containing the closest universe object and the index of the closest frame.
    """
    resids_string = " ".join(resids)

    best_frame = None
    best_frame_3_reps = None
    best_rmsd = 1000
    best_universe = None
    for frame in frames:

        if frame >= N_FRAMES_REPLICATE*3:
            frame_3_reps = int(frame - N_FRAMES_REPLICATE*3)
            universe = inactive_universe
        else:
            frame_3_reps = frame
            universe = active_universe
            
        universe.trajectory[frame_3_reps]
        frame_positions = universe.select_atoms(
            f'protein and not name H* and resid {resids_string}').positions.copy()

        rmsd = mda.analysis.rms.rmsd(frame_positions, average_positions)
        if rmsd < best_rmsd:
            best_rmsd = rmsd
            best_frame = frame
            best_universe = universe
            best_frame_3_reps = frame_3_reps
    
    # Setting the correct universe in the correct frame.
    best_universe.trajectory[best_frame_3_reps]
    # print(f'\t[*] Closest frame to average cluster frame: {best_frame}, RMSD: {best_rmsd}')
    return (best_universe, best_frame, best_rmsd)


def main():
    os.makedirs(output_folder, exist_ok=True)
    clusters_percluster_dict = read_percluster_csv(percluster_csv_path)
    clusters_general_dict = read_general_csv(general_csv_path)

    for uniprotid, clusters_data in clusters_percluster_dict.items():

        # Skip if the protein is already processed
        if os.path.exists(os.path.join(output_folder, uniprotid)):
            continue

        print(f'[*] Processing {uniprotid}...')

        # Load the strided simulations.
        universe_active = load_simulation_replicates(uniprotid, 'active')
        universe_inactive = load_simulation_replicates(uniprotid, 'inactive')

        # Get the pocket resids.
        pocket_resids = clusters_general_dict[uniprotid].split(" ")

        # Align simulations to pocket.
        try:
            align_sim_to_pocket(universe_active, universe_active, pocket_resids)
            align_sim_to_pocket(universe_inactive, universe_active, pocket_resids)
        except Exception as e:
            print(f'\t[ERROR] {e}')
            continue

        # Create directory.
        if not os.path.exists(os.path.join(output_folder, uniprotid)):
            os.makedirs(os.path.join(output_folder, uniprotid))

        # Make a copy of the universe not to modify the original.   
        pocket_residues = universe_active.copy().select_atoms(f'protein and not name H* and resid {" ".join(pocket_resids)}')

        for cluster_id, cluster_data in clusters_data.items():

            # Ignore noise cluster.
            if cluster_id == '-1':
                continue

            # Find average positions.
            frames = list(map(int, cluster_data['frames']))
            average_positions = get_average_positions(universe_active, universe_inactive, frames, pocket_resids)
            pocket_residues.positions = average_positions

            # Write average positions in a PDB.
            #avg_f_file = f'avg_{uniprotid}_c{cluster_id}.pdb'
            #pocket_residues.write(os.path.join(output_folder, uniprotid, avg_f_file))

            # Get the closest frame to the average positions.
            u_closest, closest_frame, best_rmsd = closest_frame_to_average(universe_active, universe_inactive, frames, pocket_resids, average_positions)

            # Print the results in a CSV.
            rep_state, rep_replicate, rep_frame = absframe_2_repframe(closest_frame)
            print(f'{uniprotid};{cluster_id};{closest_frame};{rep_state};{rep_replicate};{rep_frame};{round(best_rmsd, 2)}')

            # Write the closest frame to the average positions.
            closest_f_file = f'closest_{uniprotid}_c{cluster_id}_{rep_state}_x{rep_replicate}_{rep_frame}.pdb'
            protein = u_closest.select_atoms('protein')
            protein.write(os.path.join(output_folder, uniprotid, closest_f_file))
        


if __name__ == "__main__":
    main()
