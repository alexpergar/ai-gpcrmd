"""
This script iterates over all the receptors, aligns the first frame of the
active system to the reference GPCR (A2a) in the TM region, aligns every frame
to the pocket residues around the universal ligand (these residues are based
on the alignment to the reference GPCR) and calculates the RMSD of the pocket
residues between every pair of frames of the active and inactive simulations.

The results are saved in a CSV file, which will be used for the clustering.

Usage:
    python -m alphagpcr.clustering.generation.03_get_rmsd_pocket <start> <end>

<start> and <end> are the (inclusive) indexes in the list of receptors to
process, so the work can be split in several jobs. One CSV is written per job.
"""

import os
import requests
import sys
import uuid
import math
import datetime

import pandas as pd
import MDAnalysis as mda
from MDAnalysis.analysis import align

from alphagpcr.common.utils import load_root_config, load_analysis_config


cfg = load_root_config()
cfg = load_analysis_config(cfg, cfg["configs"]["clustering_generation"])
acfg = cfg["analysis"]

# Paths.
CHIMERA = cfg["software"]["chimera"]
TMP_DIR = cfg["paths"]["tmp"]
SIMS_DIR = acfg["paths"]["sims_dir"]
UNIVERSAL_LIGAND = acfg["paths"]["universal_ligand"]
REFERENCE_GPCR = acfg["paths"]["reference_gpcr"]
RESULTS_DIR = acfg["paths"]["aligned_first_frames_dir"]


# Parameters.
should_exclude_loops = acfg["rmsd_pocket"]["exclude_loops"]
DISTANCE_TO_UNIVERSAL_LIGAND = acfg["rmsd_pocket"]["distance_to_universal_ligand"]
STRIDE = acfg["stride"]
N_FRAMES = int(acfg["rmsd_pocket"]["sim_length_original"] / STRIDE)


def get_every_uniprotid():
    """
    Returns the 402 UniProt IDs that we have simulated.
    """
    return [
    "a6ngy5", "o75084", "p18825", "p28222", "p32248", "p41594",
    "p48146", "p59538", "q14833", "q7z602", "q8ngk1", "q96k78",
    "q9bxb1", "q9hbw9", "q9p1p4", "o00144", "o75388", "p20309",
    "p28223", "p32249", "p41595", "p48546", "p59539", "q15077",
    "q86sm5", "q8ngu9", "q96la9", "q9bxc0", "q9hbx8", "q9p1p5",
    "o00155", "o75473", "p21452", "p28335", "p32302", "p41597",
    "p49019", "p59540", "q15391", "q86sm8", "q8nh01", "q96lb0",
    "q9bxc1", "q9hbx9", "q9p1q5", "o00222", "o75899", "p21453",
    "p28336", "p32745", "p41968", "p49146", "p59541", "q15722",
    "q86sp6", "q8nh59", "q96lb1", "q9by15", "q9hc97", "q9p296",
    "o00254", "o95136", "p21462", "p28566", "p33032", "p43088",
    "p49190", "p59542", "q15743", "q86sq3", "q8nh61", "q96lb2",
    "q9by21", "q9npb9", "q9ubs5", "o00270", "o95665", "p21554",
    "p29274", "p34969", "p43115", "p49238", "p59543", "q15760",
    "q86sq6", "q8nh64", "q96n19", "q9bzj6", "q9npc1", "q9uby5",
    "o00398", "o95800", "p21728", "p29275", "p34972", "p43116",
    "p49286", "p59544", "q15761", "q86vz1", "q8tcb6", "q96p65",
    "q9bzj7", "q9npg1", "q9uhm6", "o00421", "o95838", "p21730",
    "p29371", "p34981", "p43119", "p49682", "p59551", "q16538",
    "q86w33", "q8tcw9", "q96p66", "q9bzj8", "q9nq84", "q9uj42",
    "o00574", "o95977", "p21731", "p30411", "p34995", "p43220",
    "p49683", "p60893", "q16570", "q86y34", "q8tds4", "q96p67",
    "q9gzn0", "q9nqs5", "q9ukp6", "o00590", "p03999", "p21917",
    "p30518", "p34998", "p43657", "p49685", "p61073", "q16581",
    "q8iyl9", "q8tds5", "q96p68", "q9gzq4", "q9ns66", "q9ulv1",
    "o14626", "p04000", "p21918", "p30542", "p35346", "p46089",
    "p50052", "q01718", "q16602", "q8iz08", "q8tds7", "q96p69",
    "q9gzq6", "q9ns67", "q9ulw2", "o14804", "p04001", "p22888",
    "p30550", "p35348", "p46091", "p50391", "q01726", "q49sq1",
    "q8izf3", "q8tdt2", "q96ri0", "q9h1c0", "q9ns75", "q9unw8",
    "o14842", "p04201", "p23945", "p30556", "p35367", "p46092",
    "p50406", "q02643", "q5nul3", "q8izf4", "q8tdu6", "q96ri8",
    "q9h1y3", "q9nsd7", "q9up38", "o14843", "p07550", "p24530",
    "p30559", "p35368", "p46093", "p51582", "q03431", "q5t601",
    "q8izf7", "q8tdu9", "q96ri9", "q9h228", "q9nym4", "q9upc5",
    "o15218", "p08100", "p25021", "p30872", "p35372", "p46094",
    "p51677", "q13255", "q5t6x5", "q8izp9", "q8tdv0", "q96rj0",
    "q9h244", "q9nyv7", "q9y271", "o15303", "p08172", "p25024",
    "p30874", "p35408", "p46095", "p51679", "q13258", "q5t848",
    "q8n6u8", "q8tdv2", "q99463", "q9h255", "q9nyv8", "q9y2t5",
    "o15354", "p08173", "p25025", "p30939", "p35410", "p46663",
    "p51681", "q13304", "q5uaw9", "q8ndv2", "q8tdv5", "q99500",
    "q9h2c8", "q9nyv9", "q9y2t6", "o15529", "p08588", "p25089",
    "p30968", "p35414", "p47211", "p51684", "q13324", "q5vw38",
    "q8nfj5", "q8te23", "q99527", "q9h339", "q9nyw0", "q9y5n1",
    "o15552", "p08908", "p25090", "p30988", "p35462", "p47775",
    "p51685", "q13467", "q6dwj6", "q8nfj6", "q8wxd0", "q99677",
    "q9h340", "q9nyw1", "q9y5p0", "o43193", "p08912", "p25100",
    "p30989", "p37288", "p47871", "p51686", "q13585", "q6nv75",
    "q8nfn8", "q92633", "q99678", "q9h341", "q9nyw2", "q9y5p1",
    "o43194", "p08913", "p25101", "p31391", "p41143", "p47872",
    "p51810", "q13639", "q6qnk2", "q8ngf3", "q92847", "q99679",
    "q9h342", "q9nyw3", "q9y5x5", "o43603", "p0dms8", "p25103",
    "p32238", "p41145", "p47890", "p55085", "q14330", "q6u736",
    "q8ngj5", "q969f8", "q99680", "q9h343", "q9nyw4", "q9y5y3",
    "o43613", "p11229", "p25105", "p32239", "p41146", "p47898",
    "p59533", "q14332", "q6w5p4", "q8ngj6", "q969n4", "q99705",
    "q9h344", "q9nyw5", "q9y5y4", "o43614", "p13945", "p25106",
    "p32241", "p41180", "p47900", "p59534", "q14416", "q7rtr8",
    "q8ngj7", "q969v1", "q99788", "q9h3n8", "q9nyw6", "q9y653",
    "o60353", "p14416", "p25116", "p32245", "p41231", "p47901",
    "p59535", "q14439", "q7rtx0", "q8ngj8", "q96am1", "q99835",
    "q9h461", "q9nyw7", "o60755", "p16473", "p25929", "p32246",
    "p41586", "p48039", "p59536", "q14831", "q7rtx1", "q8ngj9",
    "q96ch1", "q9bpv8", "q9hb89", "q9nzd1", "o60883", "p18089",
    "p28221", "p32247", "p41587", "p48145", "p59537", "q14832",
    "q7z601", "q8ngk0", "q96g91", "q9bxa5", "q9hbw0", "q9nzh0"]


def get_tm_resids(uniprot_name):
    """
    Get the transmembrane (TM) residue IDs for a given UniProt name.

    Parameters:
    uniprot_name (str): The UniProt name of the protein.

    Returns:
    list: A list of TM residue IDs.
    """
    residue_list = requests.get(
        'https://gpcrdb.org/services/residues/extended/'
        + uniprot_name
        + '/').json()
    
    resids = []
    for residue in residue_list:
        if residue["protein_segment"].startswith("TM"):
            resids.append(residue["sequence_number"])
    
    return resids


def uniprot_id2uniprot_name(uniprotid):
    """
    Get the UniProt name (e.g. cb2_human) from a UniProt ID (e.g. P12345).

    Parameters:
    uniprotid (str): The UniProt ID.

    Returns:
    str: The UniProt name.
    """
    response = requests.get(
        "https://www.uniprot.org/uniprot/" + uniprotid + ".xml")
    for line in response.text.split("\n"):
        line = line.strip()
        if line.startswith("<name>"):
            uniprot_name = line.split("<name>")[1].split("</name>")[0].lower()
            return uniprot_name


def align_first_frame_to_ref(uniprotid, universe, tm_resids_ref, tm_resids_target):
    """
    Aligns the first frame of the simulation to the reference GPCR (A2a).

    Parameters:
    uniprotid (str): The UniProt ID of the protein.
    universe (MDAnalysis.Universe): The MDAnalysis Universe object representing the simulation.
    tm_resids_ref (list): A list of residue IDs in the reference GPCR transmembrane region.
    tm_resids_target (list): A list of residue IDs in the target protein transmembrane region.

    Returns:
    str: The path to the aligned first frame PDB file.
    """
    aligned_first_frame = os.path.join(RESULTS_DIR, uniprotid, 'active',
        'replicate_1', 'aligned_first_frame_to_tm.pdb')

    # If the file already exists, return it.
    if os.path.exists(aligned_first_frame):
        return aligned_first_frame

    os.makedirs(os.path.join(RESULTS_DIR, uniprotid, 'active', 'replicate_1'), exist_ok=True)
    protein_atoms = universe.select_atoms("protein")

    # Write first frame in a temporary file.
    first_frame = os.path.join(TMP_DIR, f'first_frame_{str(uuid.uuid4())}.pdb')
    protein_atoms.atoms.write(first_frame)

    # Align the first frame to reference.
    chimera_script = (
        f'open {REFERENCE_GPCR}; open {first_frame}; '
        f'mm #1:{convert_to_ranges(tm_resids_target)} '
        f'#0:{convert_to_ranges(tm_resids_ref)}; '
        f'write relative 0 #1 {aligned_first_frame}')

    # Writing and executing the chimera align script.
    tmp_script = os.path.join(
        TMP_DIR, f'tmp_chimera_script_{str(uuid.uuid4())}')
    with open(tmp_script, "w") as fh:
        print(chimera_script, file=fh)
    os.system(f'{CHIMERA} --silent --nogui cmd:{tmp_script}')
    os.remove(tmp_script)
    os.remove(first_frame)

    return aligned_first_frame


def obtain_pocket_resids(first_frame_pdb, distance):
    """
    Obtains the residue IDs up to a certain distance around the universal ligand, using the first frame of the simulation.

    Parameters:
    first_frame_pdb (str): The path to the first frame PDB file.
    distance (float): The distance around the universal ligand to consider.

    Returns:
    set: A set of residue IDs in the binding pocket.
    """
    universal_ligand = mda.Universe(UNIVERSAL_LIGAND)
    first_frame_universe = mda.Universe(first_frame_pdb)

    merged_universe = mda.Merge(
        universal_ligand.atoms,
        first_frame_universe.atoms)

    nearby_atoms = merged_universe.select_atoms(
            f'protein and around {distance} resname DUM',
            periodic=False)

    contact_resids = set([atom.resid for atom in nearby_atoms])
    return contact_resids


def align_sim_to_pocket(u_to_align, u_ref, resids_to_align):
    """
    Aligns the whole simulation to the binding pocket.

    Parameters:
    u_to_align (MDAnalysis.Universe): The MDAnalysis Universe object representing the simulation to align.
    u_ref (MDAnalysis.Universe): The MDAnalysis Universe object representing the reference structure.
    resids_to_align (list): A list of residue IDs to align.
    """
    u_ref.trajectory[0]
    selection_str = ('protein and not backbone and not name H* and resid ' + ' '.join(resids_to_align))
    results_alignment = align.AlignTraj(
        u_to_align,
        u_ref,
        select=selection_str,
        match_atoms=False, # False because HSD atoms != HSP atoms.
        in_memory=True
    ).run()


def calculate_rmsds(u_active, u_inactive, resids_to_align):
    """
    Calculate the RMSD between two frames of the simulation.

    Parameters:
    u_active (MDAnalysis.Universe): The MDAnalysis Universe object representing the active state simulation.
    u_inactive (MDAnalysis.Universe): The MDAnalysis Universe object representing the inactive state simulation.
    resids_to_align (list): A list of residue IDs to align.

    Returns:
    float: The RMSD value.
    """
    selection_str = ('protein and not backbone and not name H* and resid ' + ' '.join(resids_to_align))

    positions = []

    # Load the positions of the active and inactive simulations.
    selection_act = u_active.select_atoms(selection_str)
    for frame in range(0, N_FRAMES*3):
        u_active.trajectory[frame]
        positions.append(selection_act.positions)

    selection_inact = u_inactive.select_atoms(selection_str)
    for frame in range(0, N_FRAMES*3):
        u_inactive.trajectory[frame]
        positions.append(selection_inact.positions)

    # Calculate the RMSD between all pairs of frames.
    rmsds = []
    for frame1 in range(0, N_FRAMES*6):
        #print(f'\t[*] Frame {frame1}. {frame1+1} out of {N_FRAMES*6}', flush=True)
        for frame2 in range(frame1, N_FRAMES*6):
            rmsd = mda.analysis.rms.rmsd(
                positions[frame1],
                positions[frame2])
            rmsds.append([frame1, frame2, rmsd])

    return rmsds


def load_simulation_replicates(uniprotid, state):
    """
    Load the three trajectories of a receptor.
    """
    target_dir = os.path.join(SIMS_DIR, uniprotid, state)
    psf = os.path.join(target_dir, 'structure.psf')
    rep_1 = os.path.join(target_dir, 'wrapped_aligned_x1.xtc')
    rep_2 = os.path.join(target_dir, 'wrapped_aligned_x2.xtc')
    rep_3 = os.path.join(target_dir, 'wrapped_aligned_x3.xtc')

    if not os.path.isfile(rep_1) or not os.path.isfile(rep_2) or not os.path.isfile(rep_3):
        print('\t[*] Files not found.')
        return None # Skip if missing a trajectory.

    u = mda.Universe(psf, rep_1, rep_2, rep_3, in_memory=True, in_memory_step=STRIDE)
    if u.trajectory.n_frames != (N_FRAMES*3):
        print('\t[*] Number of frames not correct: {u.trajectory.n_frames} != {N_FRAMES*3)')
        return None # Skip if incomplete trajetories.

    return u


def discard_absent_residues(universe, pocket_resids):
    """
    Active and inactive simulations can have different residues. This function
    discard the residues that are not present in the inactive simulation (or
    whatever simulation is passed as argument).
    """
    filtered_resids = []
    all_ca = universe.select_atoms(f'protein and name CA', periodic=False)
    all_resids = set([atom.resid for atom in all_ca])
    for resid in pocket_resids:
        if resid in all_resids:
            filtered_resids.append(resid)
    return filtered_resids


def discard_resids_exceptions(uniprotid, pocket_resids):
    """
    Discards specific residue IDs from the pocket_resids list based on the given uniprotid.
    This is used because some residues detected in the pocket are N- or C-terminal
    capping residues and should be excluded.

    Args:
        uniprotid (str): The UniProt ID of the protein.
        pocket_resids (list): A list of residue IDs in the pocket.

    Returns:
        list: The updated list of residue IDs after removing the exceptions.

    """
    if uniprotid == 'q03431': # resid 16 is the capping
        if 16 in pocket_resids:
            pocket_resids.remove(16)
    if uniprotid == 'q8nh01':
        if 9 in pocket_resids:
            pocket_resids.remove(9) # resid 9 is the capping

    return pocket_resids


def convert_to_ranges(residues):
    """
    Converts a list of residue IDs into a range format (e.g., 33-94,102-137).
    This is for a correct functioning of Chimera's mm command.

    Args:
        residues (list of int): List of residue IDs.

    Returns:
        str: A string with ranges of residue IDs.
    """
    residues = sorted(set(residues))  # Sort and remove duplicates
    ranges = []
    start = residues[0]
    end = residues[0]

    for i in range(1, len(residues)):
        if residues[i] == end + 1:
            # Extend the range
            end = residues[i]
        else:
            # Close the current range and start a new one
            if start == end:
                ranges.append(f"{start}")
            else:
                ranges.append(f"{start}-{end}")
            start = residues[i]
            end = residues[i]

    # Add the final range
    if start == end:
        ranges.append(f"{start}")
    else:
        ranges.append(f"{start}-{end}")

    return ",".join(ranges)


def correct_name_for_gpcrdb(uniprot_name):
    """
    If the name is not recognized by GPCRdb (because it was changed), use the
    old name.
    """
    if uniprot_name == 'mglyr_human':
        return 'gp158_human'
    else:
        return uniprot_name


def main():
    start = sys.argv[1]
    end = sys.argv[2]
    output_folder = acfg["paths"]["outdir_rmsd"]
    os.makedirs(output_folder, exist_ok=True)

    # Dictionaries to store the results.
    results = {
        'uniprotid': [],
        'frame1': [],
        'frame1_state': [],
        'frame1_replicate': [],
        'frame1_replicate_frame': [],
        'frame2': [],
        'frame2_state': [],
        'frame2_replicate': [],
        'frame2_replicate_frame': [],
        'rmsd': []
    }

    additional_info = {
        'uniprotid': [],
        'n_residues_pocket': [],
        'exclude_loops': [],
        'stride': [],
        'distance_to_universal_ligand': [],
        'pocket_resids': [],
        'perc_matching': [],
    }

    print(f'[START] {datetime.datetime.now()}')

    # Get the reference GPCR transmembrane residues.
    a2a_ref_uniprot_name = "aa2ar_human"
    tm_resids_ref = get_tm_resids(a2a_ref_uniprot_name)

    # Iterate over the proteins.
    for uniprotid in get_every_uniprotid()[int(start):int(end)+1]:
        uniprotid = uniprotid.lower()
        uniprot_name = uniprot_id2uniprot_name(uniprotid)
        print(f'[*] {uniprotid} - {uniprot_name}')

        # Look for the TM resids. Change the name for GPCRdb if the UniProt name
        # is different.
        try:
            tm_resids_target = get_tm_resids(correct_name_for_gpcrdb(uniprot_name))
        except IndexError as err:
            print(f'[ERROR] {err}')
            continue

        # Load the simulations.
        universe_active = load_simulation_replicates(uniprotid, 'active')
        if universe_active == None:
            print('\t[*] Incomplete active trajectories. Skipping.')
            continue
        universe_inactive = load_simulation_replicates(uniprotid, 'inactive')
        if universe_inactive == None:
            print('\t[*] Incomplete inactive trajectories. Skipping.')
            continue

        # Obtain residues near the universal ligand.
        # Use active system (arbitrary).
        print('\t[*] Obtaining pocket residues.')
        aligned_first_frame = align_first_frame_to_ref(
            uniprotid, universe_active, tm_resids_ref, tm_resids_target)
        pocket_resids = obtain_pocket_resids(aligned_first_frame,
                                             DISTANCE_TO_UNIVERSAL_LIGAND)

        # Discard residues that are not present in the inactive system
        # (they have to be present in both active and inactive systems).
        n_residues_start = len(pocket_resids)
        pocket_resids = discard_absent_residues(universe_inactive, pocket_resids)
        n_residues_end = len(pocket_resids)
        perc_matching = n_residues_end / n_residues_start

        # Discard residues in exceptions.
        pocket_resids = discard_resids_exceptions(uniprotid, pocket_resids)

        # Align the simulation to the pocket residues.
        pocket_resids = list(map(str, pocket_resids))
        try:
            align_sim_to_pocket(universe_active, universe_active, pocket_resids)
            align_sim_to_pocket(universe_inactive, universe_active, pocket_resids)
        except Exception as e:
            print(f'\t[ERROR] {e}')
            continue

        # Store additional information about the system.
        additional_info['uniprotid'].append(uniprotid)
        additional_info['n_residues_pocket'].append(len(pocket_resids))
        additional_info['exclude_loops'].append(should_exclude_loops)
        additional_info['stride'].append(STRIDE)
        additional_info['distance_to_universal_ligand'].append(DISTANCE_TO_UNIVERSAL_LIGAND)
        additional_info['pocket_resids'].append(" ".join(pocket_resids))
        additional_info['perc_matching'].append(perc_matching)

        # Make the comparisons for every frame.
        rmsd_results = calculate_rmsds(universe_active, universe_inactive, pocket_resids)
        for frame1, frame2, rmsd in rmsd_results:
    
            if frame1 >= N_FRAMES*3:
                frame1_state = 'inactive'
                frame1_replicate = math.floor((frame1-(N_FRAMES*3))/N_FRAMES)+1
            else:
                frame1_state = 'active'
                frame1_replicate = math.floor(frame1/N_FRAMES)+1
            frame1_replicate_frame = (frame1 % N_FRAMES)

            if frame2 >= N_FRAMES*3:
                frame2_state = 'inactive'
                frame2_replicate = math.floor((frame2-(N_FRAMES*3))/N_FRAMES)+1
            else:
                frame2_state = 'active'
                frame2_replicate = math.floor(frame2/N_FRAMES)+1
            frame2_replicate_frame = (frame2 % N_FRAMES)

            results['uniprotid'].append(uniprotid)
            results['frame1'].append(frame1)
            results['frame1_state'].append(frame1_state)
            results['frame1_replicate'].append(frame1_replicate)
            results['frame1_replicate_frame'].append(frame1_replicate_frame)
            results['frame2'].append(frame2)
            results['frame2_state'].append(frame2_state)
            results['frame2_replicate'].append(frame2_replicate)
            results['frame2_replicate_frame'].append(frame2_replicate_frame)
            results['rmsd'].append(rmsd)

    # Save the results.
    df_results = pd.DataFrame(results)
    df_results.to_csv(os.path.join(output_folder, f'rmsd_universal_pocket_{start}_{end}.csv'), index=False)

    df_additional = pd.DataFrame(additional_info)
    df_additional.to_csv(os.path.join(output_folder, f'rmsd_universal_pocket_additional_{start}_{end}.csv'), index=False)

    print(f'[END] {datetime.datetime.now()}')


if __name__ == "__main__":
    main()
