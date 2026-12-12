
import MDAnalysis as mda
from MDAnalysis.analysis.distances import distance_array
import numpy as np
import glob
import os


# https://github.com/Discngine/fpocket/blob/master/src/pscoring.c#L297
def druggability_score(df):
    """
    Calculate the druggability score for each pocket in the input DataFrame at every snapshot.  

    Parameters
    ----------
    df : pandas.DataFrame
    DataFrame containing MDpocket descriptors and pockets hierarchy information.

    Returns
    -------
    pandas.Series
    A Series of druggability scores, calculated for each pocket at every snapshot.
    """
    b0 = -9.5698768
    b1 = 7.479844
    b2 = 0.3696134
    b3 = -0.04671833

    mean_loc_hyd_dens_norm = (df['mean_loc_hyd_dens'] - 8.23) / (24.20 - 8.23)
    as_max_dst = df['as_max_dst']
    pock_pol_asa22 = df['pock_pol_asa22']
 
    z = b0 + b1 * mean_loc_hyd_dens_norm + b2 * as_max_dst + b3 * pock_pol_asa22
    score = 1 / (1 + np.exp(-z))
    return score



def pocket_score(df):
    """
    Calculate the pocket score for each pocket in the input DataFrame at every snapshot.

    Parameters
    ----------
    df : pandas.DataFrame
    DataFrame containing MDpocket descriptors and pockets hierarchy information.

    Returns
    -------
    pandas.Series
    A Series of pocket scores, calculated for each pocket at every snapshot.
    """
    b0 = -0.03783394
    b1 = 0.48461469
    b2 = 0.09093926
    b3 = 0.0004155899
    b4 = -0.003995233
    b5 = -0.004072336
    
    nas_norm = 0
    as_density = df['as_density'].fillna(0)
    convex_hull_volume = df['convex_hull_volume']
    surf_pol_vdw14 = df['pock_pol_asa']
    surf_apol_vdw14 = df['pock_apol_asa']

    score = b0 + b1 * nas_norm + b2 * as_density + b3 * convex_hull_volume + b4 * surf_pol_vdw14 + b5 * surf_apol_vdw14
    return score


# MDpocket
def extract_pocket_ISO(isomap_pdb, ligand_pdb, distance_cutoff=4.0, ligand_resname=None, name=None):
    """
    Extract the pocket from the filtered density map according to the selected cutoff from the ligand.

    Parameters:
    -----------
    isomap_pdb : str
        PDB file of the filtered density map.

    ligand_pdb : str
        PDB file containing the protein holo structure or the ligand alone (superimposed).

    distance_cutoff : float, optional (default = 4.0)
        Distance cutoff (in angstroms).

    ligand_resname : str, optional (default = None)
        Residue name of the ligand. 
        *Required if ligand_pdb contains the holo structure and not the single ligand.*

    name : str, optional (default = None)
        If provided, assign the given name to the saved PDB, otherwise assign the default name.

    Returns:
    --------
    None
    """

    isomap_u = mda.Universe(isomap_pdb)
    ligand_u = mda.Universe(ligand_pdb)

    if ligand_resname is None:
        ligand_atoms = ligand_u.atoms
    else:
        ligand_atoms = ligand_u.select_atoms(f"resname {ligand_resname}")

    if len(ligand_atoms) == 0:
        raise ValueError("No ligand atoms found with the specified selection.")

    distances = distance_array(isomap_u.atoms.positions, ligand_atoms.positions)

    min_distances = np.min(distances, axis=1)
    within_cutoff = min_distances <= distance_cutoff

    pocket_atoms = isomap_u.atoms[within_cutoff]

    if len(pocket_atoms) == 0:
        print("No map atoms found within the cutoff distance from the ligand.")
        return

    name = f"{name}.pdb" if name else f"pocket_co_{distance_cutoff}A.pdb"
    
    with mda.Writer(name, n_atoms=len(pocket_atoms)) as W:
        W.write(pocket_atoms)


# Dpocket
def merge_pockets(pdb_file, directory, ligand, min_ligand_atoms=5, distance_cutoff=2.0, name=None):
    """
    Identify and merge subpockets that contain at least `min_ligand_atoms` ligand atoms within a `distance_cutoff` distance.
    Saves the merged pocket in PDB format.

    Parameters:
    -----------
    pdb_file : str
        PDB file containing the bound structure.

    directory : str
        Directory path containing the pockets PDB files.

    ligand : str
        Name of the ligand of interest.

    min_ligand_atoms : int, optional (default = 5)
        Minimum number of ligand atoms that must be within a pocket for it to be considered.

    distance_cutoff : float, optional (default = 2.0)
        Distance cutoff (in angstroms) for considering ligand atoms as within a pocket.

    name : str, optional (default = None)
        If provided, assign the given name to the saved file(s), otherwise assign the default name.

    Returns:
    --------
    None
    """
    
    u = mda.Universe(pdb_file)

    ligand_atoms = u.select_atoms(f"resname {ligand}")
    if len(ligand_atoms) == 0:
        raise ValueError("No ligand atoms found with the specified selection.")
    ligand_coords = ligand_atoms.positions

    pocket_files = glob.glob(os.path.join(directory, 'pocket_*.pdb'))
    print(f"{len(pocket_files)} pocket files found.\n")
    if not pocket_files:
        raise ValueError("No pocket files found in the specified directory.")

    merged_coords_list = []
    atom_resindex_list = []
    resid_list = []
    resindex = 0

    for file in pocket_files:
        pocket_number = int(os.path.basename(file).replace('pocket_', '').split('.')[0])
        pocket_u = mda.Universe(file)
        pocket_coords = pocket_u.atoms.positions

        distances = distance_array(ligand_coords, pocket_coords)
        within_cutoff = distances <= distance_cutoff

        num_within_cutoff = np.sum(np.any(within_cutoff, axis=1))

        print(f"Pocket {pocket_number}: {num_within_cutoff} ligand atoms within cutoff.")

        if num_within_cutoff >= min_ligand_atoms:
            merged_coords_list.append(pocket_coords)
            num_atoms_in_pocket = len(pocket_coords)
            atom_resindex_list.extend([resindex] * num_atoms_in_pocket) # map atoms to current resindex
            resid_list.append(pocket_number)
            resindex += 1 

    if merged_coords_list:
        merged_coords = np.vstack(merged_coords_list)
        atom_resindex = np.array(atom_resindex_list, dtype=int)
        n_atoms = len(merged_coords)
        n_residues = len(resid_list) 

        # https://docs.mdanalysis.org/2.8.0/documentation_pages/core/universe.html#MDAnalysis.core.universe.Universe.empty
        merged_u = mda.Universe.empty(
            n_atoms,
            n_residues=n_residues,
            atom_resindex=atom_resindex,
            trajectory=True
            )

        merged_u.add_TopologyAttr('name', ['C'] * n_atoms)
        merged_u.add_TopologyAttr('type', ['C'] * n_atoms)
        merged_u.add_TopologyAttr('resname', ['PTH'] * n_residues)
        merged_u.add_TopologyAttr('resid', resid_list)

        merged_u.atoms.positions = merged_coords

        name = f"{name}.pdb" if name else f"merged_pocket_min_{min_ligand_atoms}_co_{distance_cutoff}A.pdb"
        with mda.Writer(name, n_atoms) as W:
            W.write(merged_u.atoms)

    else:
        print("No subpockets found containing the minimum number of ligand atoms.")