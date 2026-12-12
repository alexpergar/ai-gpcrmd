"""
Common functions for the RMSD analysis of MD simulations.
"""


import os
import requests
from os.path import join as pjoin

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import align


def load_simulation_replicates(sims_dir, uniprotid, state, stride=1):
    """
    Load simulation replicates for a given UniProt ID.

    Parameters:
    uniprotid (str): The UniProt ID for which to load the simulation replicates.

    Returns:
    dict: A dictionary containing the loaded simulation replicates. The keys are in the format '{state}_x{rep}',
          where 'state' represents the simulation state ('active' or 'inactive') and 'rep' represents the replicate number.
    """
    universes = {}
    uniprot_dir = os.path.join(sims_dir, uniprotid, state)
    psf = os.path.join(uniprot_dir, 'structure.psf')
    for rep in ['1', '2', '3']:
        traj = os.path.join(uniprot_dir, f'wrapped_aligned_x{rep}.xtc')
        universes[f'{state}_x{rep}'] = mda.Universe(psf, traj, in_memory=True, in_memory_step=stride)
    return universes


def uniprot_id2uniprot_name(uniprotid):
    """
    Get the Uniprot name (e.g. cb2_human) from a Uniprot ID (e.g. P12345).
    """
    response = requests.get(
        "https://www.uniprot.org/uniprot/" + uniprotid + ".xml")
    for line in response.text.split("\n"):
        line = line.strip()
        if line.startswith("<name>"):
            uniprot_name = line.split("<name>")[1].split("</name>")[0].lower()
            return uniprot_name


def request_residues_numbering(name):
    """
    Request loop residues from GPCRdb for a given receptor or PDB ID.
    Args:
        name (str): Receptor name or PDB ID.
    Returns:
        dict: Dictionary with residue numbering for each segment.
    """
    residues_numbering = {}

    url = f"https://gpcrdb.org/services/residues/extended/{name}/"
    response = requests.get(url)
    if response.status_code != 200:
        return None
    
    residues = response.json()
    for residue in residues:
        protein_segment = residue["protein_segment"]
        if protein_segment.startswith("TM"):
            protein_segment = "tm"
        if protein_segment.startswith("ECL"):
            protein_segment = "ecl"
        if protein_segment.startswith("ICL"):
            protein_segment = "icl"
        residues_numbering.setdefault(protein_segment.lower(), [])
        residues_numbering[protein_segment.lower()].append(residue["sequence_number"])

    return residues_numbering


def align_sim_to_pocket(u_mob, u_ref, sele_mob_str, sele_ref_str):
    """
    """
    u_mob_indices = u_mob.select_atoms(sele_mob_str).indices
    u_ref_indices = u_ref.select_atoms(sele_ref_str).indices

    # Perform the alignment and RMSD calculation.
    results_alignment = align.AlignTraj(
        u_mob, # This is a trajectory
        u_ref, # This is not a trajectory, is a pdb or frame
        select={
            'mobile': f'index {" ".join(map(str, u_mob_indices))}',
            'reference': f'index {" ".join(map(str, u_ref_indices))}'
        },
        match_atoms=False, # If true, fails because of atom weights missmatch.
        in_memory=True
    ).run()

    return list(zip(range(0, u_mob.trajectory.n_frames), results_alignment.results.rmsd))
    

def add_row_to_dict(results_dict, aligned_to, selection, state, replicate, frame, rmsd):
    results_dict["aligned_to"].append(aligned_to)
    results_dict["selection"].append(selection)
    results_dict["state"].append(state)
    results_dict["replicate"].append(replicate)
    results_dict["frame"].append(frame)
    results_dict["rmsd"].append(rmsd)


def compute_rmsd(u1, u2, sele1_str, sele2_str):
    # u1_atoms = u1.select_atoms(sele1_str)
    # u2_atoms = u2.select_atoms(sele2_str)


    # Sort the atom indices in the mobile universe to ensure consistent comparison.
    u1_indices = np.array([])
    # u1_names = np.array([])
    sele_u1 = u1.select_atoms(sele1_str)
    resids_u1 = set(sele_u1.resids)
    for resid in resids_u1:
        residue_atoms = sele_u1[sele_u1.resids == resid]
        residue_atoms_sort = residue_atoms.sort("names")
        if u1_indices.size == 0:
            u1_indices = residue_atoms_sort.indices
            # u1_names = residue_atoms_sort.names
        else:
            u1_indices = np.concatenate((u1_indices, residue_atoms_sort.indices), axis=0)
            # u1_names = np.concatenate((u1_names, residue_atoms_sort.names), axis=0)
    # print(u1_names) # To check if the comparison with u_ref is correct.

    # Sort the atom indices in the reference universe to ensure consistent comparison.
    u2_indices = np.array([])
    # u2_names = np.array([])
    sele_u2 = u2.select_atoms(sele2_str)
    resids_u2 = set(sele_u2.resids)
    for resid in resids_u2:
        residue_atoms = sele_u2[sele_u2.resids == resid]
        residue_atoms_sort = residue_atoms.sort("names")
        if u2_indices.size == 0:
            u2_indices = residue_atoms_sort.indices
            # u2_names = residue_atoms_sort.names
        else:
            u2_indices = np.concatenate((u2_indices, residue_atoms_sort.indices), axis=0)
            # u2_names = np.concatenate((u2_names, residue_atoms_sort.names), axis=0)
    # print(u2_names) # To check if the comparison with u_mob is correct.
    u1_sel = u1.select_atoms("index " + " ".join(map(str, u1_indices)))
    u2_sel = u2.select_atoms("index " + " ".join(map(str, u2_indices)))
    
    ecl_rmsd = mda_rmsd(u1_sel.positions,
                        u2_sel.positions,
                        superposition=False)

    return ecl_rmsd