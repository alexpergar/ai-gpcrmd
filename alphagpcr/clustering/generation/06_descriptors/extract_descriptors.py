"""
Collects the pocket descriptors computed by single.sh (mdpout_descriptors.txt)
and the percentage of universal ligand points captured by the protein and by
the pocket. One line per cluster is printed to the standard output.

Usage (from the project root, with the paths of config.yaml):
find results/clustering/generation/06_descriptors -name "mdpout_descriptors.txt" -exec python alphagpcr/clustering/generation/06_descriptors/extract_descriptors.py {} \\; > results/clustering/generation/06_descriptors/descriptors_iso05_maxalpha20.csv
"""

import os
import sys
from pathlib import Path

from alphagpcr.common.utils import load_root_config, load_analysis_config


cfg = load_root_config()
cfg = load_analysis_config(cfg, cfg["configs"]["clustering_generation"])
acfg = cfg["analysis"]

DISTANCE_UNIV_LIG_THRESHOLD = acfg["descriptors"]["distance_univ_lig_threshold"]
INPUT_PATH = str(acfg["paths"]["outdir_descriptors"]) + "/"


def get_coords(file, resname, exclude_resname=False):
    """
    """
    with open(file, 'r') as f:
        lines = f.readlines()

    coords = []
    for line in lines:
        line = line.strip()
        if exclude_resname:
            condition = (line.startswith("HETATM") or line.startswith("ATOM")) and resname not in line
        else:
            condition = (line.startswith("HETATM") or line.startswith("ATOM")) and resname in line
        if condition:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            coords.append([x, y, z])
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


def main():
    input_file = os.path.abspath(sys.argv[1])

    #print(input_file.split(INPUT_PATH))
    uniprotid = input_file.split(INPUT_PATH)[1].split("/")[0]
    cluster = input_file.split(INPUT_PATH)[1].split("/")[1]

    # Loading the PDBs to check distances.
    receptor_wunivlig_file = str(Path(input_file).parent.parent) + "/00_original/gpcr_wunivlig.pdb"
    pocket_points_file = str(Path(input_file).parent.parent) + "/04_pocket_extraction/pocket_co_4.0A.pdb"

    # Checking the % of universal ligand points with protein nearby.
    univ_lig_coords = get_coords(receptor_wunivlig_file, "DUM")
    protein_coords = get_coords(receptor_wunivlig_file, "DUM", exclude_resname=True)
    points_nearby = 0
    for univlig_point in univ_lig_coords:
        distance = get_distance_to_point(protein_coords, univlig_point)
        if distance < DISTANCE_UNIV_LIG_THRESHOLD:
            points_nearby += 1
    perc_univlig_captured_protein = str(round(points_nearby/len(univ_lig_coords), 2))

    # Checking the % of universal ligand points with pocket nearby.
    pocket_coords = get_coords(pocket_points_file, "PTH")
    points_nearby = 0
    for univlig_point in univ_lig_coords:
        distance = get_distance_to_point(pocket_coords, univlig_point)
        if distance < DISTANCE_UNIV_LIG_THRESHOLD:
            points_nearby += 1
    perc_univlig_captured_pocket = str(round(points_nearby/len(univ_lig_coords), 2))

    # Reading the descriptors.
    with open(input_file, "r") as fh:
        next(fh)
        descriptors = fh.readline().strip().split()

    # Printing the results.
    print(";".join([uniprotid, cluster] + descriptors + [perc_univlig_captured_pocket, perc_univlig_captured_protein]))


if __name__ == "__main__":
    main()
