'''
This scripts takes a PDB and a MS-AF simulation and checks how similar is the
binding pocket of the PDB to the binding pocket of the simulation frame by
frame. The residues taken are the ones near the ligand in the PDB.
'''


import os
from os.path import join as pjoin
import requests

import pandas as pd
import MDAnalysis as mda
from MDAnalysis.analysis import align

from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.adrb2_binding_site_similarity.request_and_cache import cache_request_wrap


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


def get_pdb_codes_from_gpcrdb(uniprotid_name):
    """
    Get the associated PDBs to a Uniprot name from GPCRdb.
    """

    response = requests.get(
       f"https://gpcrdb.org/services/structure/protein/{uniprotid_name}").json()
    if response == []:
        return None
    if isinstance(response, dict):
        response = [response]

    pdbs_info = {}
    for entry in response:

        if entry['ligands'] == []:
            continue

        for ligand in entry['ligands']:
            if 'agonist' in ligand['function'].lower() \
                    and ligand['type'].lower() == 'small-molecule':
                ligand_resname = ligand['PDB']
                ligand_type = ligand['type']

                pdbs_info[entry['pdb_code']] = {
                    'state': entry['state'].lower(),
                    'preferred_chain': entry['preferred_chain'],
                    'ligand_resname': ligand_resname,
                    'ligand_type': ligand_type
                }

    return pdbs_info


def load_simulation_replicates(uniprotid, sims_dir, stride):
    """
    Load simulation replicates for a given UniProt ID.

    Parameters:
    uniprotid (str): The UniProt ID for which to load the simulation replicates.
    sims_dir (str): Directory with the simulations.
    stride (int): Only every `stride` frame is loaded.

    Returns:
    dict: A dictionary containing the loaded simulation replicates. The keys are in the format '{state}_x{rep}',
          where 'state' represents the simulation state ('active' or 'inactive') and 'rep' represents the replicate number.
    """
    universes = {}
    uniprot_dir = os.path.join(sims_dir, uniprotid)
    for state in ['active', 'inactive']:
        psf = os.path.join(uniprot_dir, state, 'structure.psf')
        for rep in ['1', '2', '3']:
            traj = os.path.join(uniprot_dir, state, f'wrapped_aligned_x{rep}.xtc')
            universes[f'{state}_x{rep}'] = mda.Universe(psf, traj, in_memory=True, in_memory_step=stride)
    return universes


def align_sim_to_pocket(u_to_align, u_ref, u_ref_chainID, resids_to_align, sim_length):
    """
    Aligns the simulation trajectory to the reference structure based on the specified residues.

    Parameters:
    - u_to_align (MDAnalysis.Universe): The simulation trajectory to align.
    - u_ref (MDAnalysis.Universe): The reference structure to align to.
    - u_ref_chainID (str): The chain ID of the reference structure.
    - resids_to_align (list): A list of residue IDs to align.
    - sim_length (int): Number of frames of the (strided) simulation.

    Returns:
    - list: A list of tuples containing the frame index and the RMSD value for each frame.

    Note:
    - The alignment is performed based on the specified residues, excluding backbone atoms and hydrogen atoms.
    - The alignment is performed in memory for efficiency.
    """
    # u_ref.trajectory[0] Is not a trajectory, is a pdb.
    selection_str = ('protein and not backbone and not name H* and resid ' + ' '.join(map(str, resids_to_align)))
    results_alignment = align.AlignTraj(
        u_to_align,
        u_ref,
        select={
            'mobile': selection_str,
            'reference': selection_str + ' and chainID ' + u_ref_chainID
        },
        match_atoms=False, # If true, fails because of atom weights missmatch.
        in_memory=True
    ).run()

    return list(zip(range(0, sim_length), results_alignment.rmsd))


def obtain_pocket_resids(pdb_universe, chainID, ligand_resname, distance):
    """
    Obtains the residues up to {distance} around the universal ligand, using
    the first frame.
    """
    nearby_atoms = pdb_universe.select_atoms(
            f'protein and chainID {chainID} and around {distance} resname {ligand_resname}',
            periodic=False)

    contact_resids = set([atom.resid for atom in nearby_atoms])
    return contact_resids


def get_matching_perc(pdb_universe, pdb_info, universes, pocket_resids):
    """
    """
    # Find those resids that match.
    pdb_pocket_atoms = pdb_universe.select_atoms(
        f"protein and chainID {pdb_info['preferred_chain']} and not name H* and resid {' '.join(map(str, pocket_resids))}")
    coverage_perc = len(set(pdb_pocket_atoms.resids))/len(pocket_resids)
    if coverage_perc < 0.01:
        return None, None, None

    # Save only the matching residues with the same resname.
    matching_resids = []
    for resid in set(pdb_pocket_atoms.resids):
        try:
            resname_in_pdb = pdb_pocket_atoms.select_atoms(
                f"name CA and chainID {pdb_info['preferred_chain']} and resid {resid}").resnames[0]
            resname_in_af = universes['active_x1'].select_atoms(f"name CA and resid {resid}").resnames[0]
            if resname_in_pdb == resname_in_af:
                matching_resids.append(resid)

        except IndexError: # Skip residue if not found on PDB or AF.
            continue

    matching_perc = len(matching_resids)/len(set(pdb_pocket_atoms.resids))
    if matching_perc < 0.01:
        return None, None, None

    return (matching_resids, matching_perc, coverage_perc)


def main():
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["adrb2_binding_site_similarity"])
    acfg = cfg["analysis"]

    # Paths.
    SIMS_DIR = acfg["paths"]["sims_dir"]
    PDBS_DIR = cfg["paths"]["pdbs"]
    output_dir = acfg["paths"]["outdir"]
    cache_file = acfg["paths"]["uniprotid2uniprotname_cache"]

    # Parameters
    DISTANCE_TO_LIGAND = acfg["distance_to_ligand"] # Angstroms.
    STRIDE = acfg["stride"]
    SIM_LENGTH_ORIGINAL = acfg["sim_length_original"]
    SIM_LENGTH = int(SIM_LENGTH_ORIGINAL / STRIDE)

    uniprotid = acfg["uniprotid"]

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    cached_uniprot_id2uniprot_name = cache_request_wrap(
        uniprot_id2uniprot_name, str(cache_file))

    results = {
        'uniprotid': [],
        'pdb': [],
        'list_final_residues': [],
        'n_final_residues': [],
        'pocket_coverage_perc': [],
        'matching_resnames_perc': [],
        'state': [],
        'replicate': [],
        'frame': [],
        'rmsd': []
    }

    # Main.
    universes = load_simulation_replicates(uniprotid, SIMS_DIR, STRIDE)

    pdbs_info = get_pdb_codes_from_gpcrdb(cached_uniprot_id2uniprot_name(uniprotid))
    for pdb_code in pdbs_info:
        pdb_info = pdbs_info[pdb_code]
        print(f'[*] Processing {pdb_code}...')

        pdb_file = pjoin(PDBS_DIR, f'{pdb_code.lower()}.pdb')
        pdb_universe = mda.Universe(pdb_file)

        # Obtain the pocket residues.
        pocket_resids = obtain_pocket_resids(pdb_universe, pdb_info['preferred_chain'],
            pdb_info['ligand_resname'], DISTANCE_TO_LIGAND)
        if pocket_resids == None or len(pocket_resids) == 0:
            print('\t[*] No pocket residues found. Skipping...')
            continue

        # Get matching residues.
        matching_resids, matching_perc, coverage_perc = get_matching_perc(pdb_universe, pdb_info, universes, pocket_resids)
        if matching_resids == None or len(matching_resids) == 0:
            print('\t[*] No residues matching. Skipping...')
            continue

        # Aligning sims to PDB.
        for state in ['active', 'inactive']:
            for rep in ['1', '2', '3']:
                print(f'\t[*] Calculating for {state} replicate {rep} to {pdb_code}...')
                try:
                    rmsd_per_frame = align_sim_to_pocket(
                        universes[f'{state}_x{rep}'], pdb_universe, pdb_info['preferred_chain'], matching_resids, SIM_LENGTH)
                except mda.exceptions.SelectionError:
                    print(f'\t[*] SelectionError occurred for {state} replicate {rep} to {pdb_file}. Skipping...')
                    break
                for frame, rmsd in rmsd_per_frame:
                    results['uniprotid'].append(uniprotid)
                    results['pdb'].append(pdb_code)
                    results['list_final_residues'].append(matching_resids)
                    results['n_final_residues'].append(len(matching_resids))
                    results['pocket_coverage_perc'].append(coverage_perc)
                    results['matching_resnames_perc'].append(matching_perc)
                    results['state'].append(state)
                    results['replicate'].append(rep)
                    results['frame'].append(frame)
                    results['rmsd'].append(rmsd)

    # Save results.
    results_df = pd.DataFrame(results)
    results_df.to_csv(pjoin(output_dir, f'pocket_rmsd_{uniprotid}.csv'), index=False)


if __name__ == "__main__":
    main()
