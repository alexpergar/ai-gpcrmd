"""
Extract pocket descriptors from the clustering results.
"""

import os

import pandas as pd
import MDAnalysis as mda

from alphagpcr.common.utils import load_root_config, load_analysis_config

def read_info_file(filepath):
    """
    """
    descriptors = {}

    with open(filepath, 'r') as f:
        lines = f.readlines()

    pocket_id = None
    read_n_lines = 0
    for line in lines:
        line = line.strip()
        if read_n_lines > 0:
            line = line.replace(" ", "")
            line = line.replace("\t", "")
            descriptor, value = line.split(":")
            descriptors[pocket_id][descriptor] = float(value)
            read_n_lines -= 1
                
        if line.startswith("Pocket"):
            line = line.replace(":", "")
            pocket_id = int(line[7:11])
            descriptors[pocket_id] = {}
            read_n_lines = 19

    return descriptors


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
        clusters_dict.setdefault(uniprotid, pocket_resids.split(" "))

    return clusters_dict


def get_resids_centroid(universe, resids):
    """
    """
    resids_str = list(map(str, resids))
    selection_str = ('protein and name CA and resid ' + ' '.join(resids_str))
    selected_atoms = universe.select_atoms(selection_str)
    coordinates = selected_atoms.positions
    centroid = coordinates.mean(axis=0)
    print(f'[*] The centroid is: {centroid}')
    return centroid


def get_coords_pocket(file):
    """
    """
    with open(file, 'r') as f:
        lines = f.readlines()

    coords = []
    for line in lines:
        line = line.strip()
        if line.startswith("ATOM"):
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            coords.append([x, y, z])
            print(f'pseudoatom my_point, pos=[{x}, {y}, {z}]')
    return coords


def get_distance_to_point(coords, point):
    """
    """
    distances = []
    for coord in coords:
        x = coord[0] - point[0]
        y = coord[1] - point[1]
        z = coord[2] - point[2]
        distance = (x**2 + y**2 + z**2)**0.5
        distances.append(distance)
    return min(distances)


def get_every_cluster(folder):
    """
    """
    clusters = []
    for uniprotid in os.listdir(folder):
        for cluster in os.listdir(os.path.join(folder, uniprotid)):
            clusters.append(os.path.join(folder, uniprotid, cluster))
    return clusters


def scan_for_closest_pocket(cluster_folder, centroid):
    """
    """ 
    closest_distance = 10000
    closest_pocket_id = None
    for pocket_file in os.listdir(os.path.join(cluster_folder, "pockets")):
        if pocket_file.endswith(".pqr"):
            pocket_id = int(pocket_file.split("_")[0][6:]) + 1 # 1-based index
            print(f'\n[*]Pocket ID: {pocket_id}')
            coords_pocket = get_coords_pocket(os.path.join(cluster_folder, "pockets", pocket_file))
            distance = get_distance_to_point(coords_pocket, centroid)
            if distance < closest_distance:
                closest_distance = distance
                closest_pocket_id = pocket_id
                print(f'[*] Closest now: {closest_pocket_id} with {closest_distance}')
                
    return closest_pocket_id, closest_distance


def main():
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["clustering_generation"])
    acfg = cfg["analysis"]

    general_csv_path = os.path.join(
        acfg["paths"]["outdir_clustering"],
        f"clustering_uniprot_data_{acfg['clustering']['outfile_suffix']}.csv")
    clusters_folder = acfg["paths"]["pockets_folder"]
    outdir = acfg["paths"]["outdir_descriptors"]

    results = {
        'uniprotid': [], 'cluster': [], 'state': [], 'replicate': [],
        'frame': [], 'pocket_id': [], 'centroid_to_pocket_dist': [], 'pocket_residues': [],
        'Score': [], 'DruggabilityScore': [], 'NumberofAlphaSpheres': [],
        'TotalSASA': [], 'PolarSASA': [], 'ApolarSASA': [], 'Volume': [],
        'Meanlocalhydrophobicdensity': [], 'Meanalphasphereradius': [],
        'Meanalp.sph.solventaccess': [], 'Apolaralphasphereproportion': [],
        'Hydrophobicityscore': [], 'Volumescore': [], 'Polarityscore': [],
        'Chargescore': [], 'Proportionofpolaratoms': [], 'Alphaspheredensity': [],
        'Cent.ofmass-AlphaSpheremaxdist': [], 'Flexibility': []
    }

    resids_dict = read_general_csv(general_csv_path)

    for cluster_folder in get_every_cluster(clusters_folder):

        cluster_name = os.path.basename(cluster_folder)[:-4] # remove the "out" suffix from the folder name
        _, uniprotid, cluster, state, replicate, frame, _ = os.path.basename(cluster_folder).split("_")

        if uniprotid != 'p60893':
            continue
        if cluster != 'c0':
            continue

        print(f'[*] Cluster: {cluster}')
        # Extract the descriptors for every pocket.
        csv_filename = cluster_name + "_info.txt"
        descriptors = read_info_file(os.path.join(cluster_folder, csv_filename))
    
        # Obtain the centroid of the pocket residues.
        pdb_filename = cluster_name + "_out.pdb"
        u = mda.Universe(os.path.join(cluster_folder, pdb_filename))
        centroid = get_resids_centroid(u, resids_dict[uniprotid])

        # Get the closest pocket to centroid.
        pocket_id, distance = scan_for_closest_pocket(cluster_folder, centroid)

        # Add the data to the dictionary.
        results['uniprotid'].append(uniprotid)
        results['cluster'].append(cluster[1:])
        results['state'].append(state)
        results['replicate'].append(replicate)
        results['frame'].append(frame)
        results['pocket_id'].append(pocket_id)
        results['centroid_to_pocket_dist'].append(distance)
        results['pocket_residues'].append(" ".join(resids_dict[uniprotid]))
        results['Score'].append(descriptors[pocket_id]['Score'])
        results['DruggabilityScore'].append(descriptors[pocket_id]['DruggabilityScore'])
        results['NumberofAlphaSpheres'].append(descriptors[pocket_id]['NumberofAlphaSpheres'])
        results['TotalSASA'].append(descriptors[pocket_id]['TotalSASA'])
        results['PolarSASA'].append(descriptors[pocket_id]['PolarSASA'])
        results['ApolarSASA'].append(descriptors[pocket_id]['ApolarSASA'])
        results['Volume'].append(descriptors[pocket_id]['Volume'])
        results['Meanlocalhydrophobicdensity'].append(descriptors[pocket_id]['Meanlocalhydrophobicdensity'])
        results['Meanalphasphereradius'].append(descriptors[pocket_id]['Meanalphasphereradius'])
        results['Meanalp.sph.solventaccess'].append(descriptors[pocket_id]['Meanalp.sph.solventaccess'])
        results['Apolaralphasphereproportion'].append(descriptors[pocket_id]['Apolaralphasphereproportion'])
        results['Hydrophobicityscore'].append(descriptors[pocket_id]['Hydrophobicityscore'])
        results['Volumescore'].append(descriptors[pocket_id]['Volumescore'])
        results['Polarityscore'].append(descriptors[pocket_id]['Polarityscore'])
        results['Chargescore'].append(descriptors[pocket_id]['Chargescore'])
        results['Proportionofpolaratoms'].append(descriptors[pocket_id]['Proportionofpolaratoms'])
        results['Alphaspheredensity'].append(descriptors[pocket_id]['Alphaspheredensity'])
        results['Cent.ofmass-AlphaSpheremaxdist'].append(descriptors[pocket_id]['Cent.ofmass-AlphaSpheremaxdist'])
        results['Flexibility'].append(descriptors[pocket_id]['Flexibility'])

    #pd.DataFrame(results).to_csv(os.path.join(outdir, "closest_pocket_results.csv"), index=False)


if __name__ == "__main__":
    main()
