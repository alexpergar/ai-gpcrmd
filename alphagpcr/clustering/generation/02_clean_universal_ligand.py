"""
This code performs cleaning operations on a PDB file containing coordinates of
a universal ligand. It extracts the coordinates from the PDB file, eliminates
redundant coordinates, eliminates non-dense coordinates, and prints the cleaned
coordinates in PDB format.

Usage (the cleaned ligand is printed to the standard output):
    python -m alphagpcr.clustering.generation.02_clean_universal_ligand > dense_ligand.pdb
"""


from alphagpcr.common.utils import load_root_config, load_analysis_config


# Functions
def extract_pdb_coordinates(file_path):
    """
    Extracts the coordinates from a PDB file.

    Args:
        file_path (str): The path to the PDB file.

    Returns:
        list: A list of coordinate tuples.
    """
    all_coords = []
    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith("HETATM") or line.startswith("ATOM"):
                coords = [
                    float(line[30:38].strip()),
                    float(line[38:46].strip()),
                    float(line[46:54].strip())
                ]
                all_coords.append(coords)
    return all_coords


def calculate_distance(coord1, coord2):
    """
    Calculates the Euclidean distance between two coordinates.

    Args:
        coord1 (tuple): The first coordinate (x, y, z).
        coord2 (tuple): The second coordinate (x, y, z).

    Returns:
        float: The distance between the two coordinates.
    """
    x1, y1, z1 = coord1
    x2, y2, z2 = coord2
    distance = ((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2) ** 0.5
    return distance


def eliminate_redundant_coords(all_coords):
    """
    Eliminates redundant coordinates from a list.

    Args:
        all_coords (list): A list of coordinate tuples.

    Returns:
        list: A list of unique coordinate tuples.
    """
    unique_coords = []
    for coord in all_coords:
        is_unique = True
        for unique_coord in unique_coords:
            if calculate_distance(coord, unique_coord) < 0.5:
                is_unique = False
                break
        if is_unique:
            unique_coords.append(coord)
    return unique_coords


def eliminate_non_dense(all_coords, density_threshold=7):
    """
    Eliminates non-dense coordinates from a list.

    Args:
        all_coords (list): A list of coordinate tuples.
        density_threshold (int, optional): The minimum number of contacts required for a coordinate to be considered dense. Defaults to 7.

    Returns:
        list: A list of dense coordinate tuples.
    """
    dense_coords = []
    for coord in all_coords:
        n_contacts = 0
        for coord2 in all_coords:
            if calculate_distance(coord, coord2) < 1:
                n_contacts += 1
        if n_contacts > density_threshold:
            dense_coords.append(coord)
    return dense_coords


def shrink(coords, shrink_distance):
    """
    Moves all points in the coordinate list a specified distance towards the centroid.

    Args:
        coords (list): A list of coordinate tuples.
        shrink_distance (float): The distance to move each point towards the centroid.

    Returns:
        list: A list of adjusted coordinates.
    """
    # Calculate the centroid
    centroid = [
        sum(coord[i] for coord in coords) / len(coords)
        for i in range(3)
    ]
    
    adjusted_coords = []
    for coord in coords:
        # Calculate the vector from the point to the centroid
        vector_to_centroid = [
            centroid[i] - coord[i] for i in range(3)
        ]
        
        # Calculate the vector's magnitude (distance to centroid)
        magnitude = (sum(v ** 2 for v in vector_to_centroid)) ** 0.5
        
        # Avoid division by zero (skip points already at the centroid)
        if magnitude == 0:
            adjusted_coords.append(coord)
            continue
        
        # Normalize the vector and scale by the shrink distance
        scaled_vector = [
            (v / magnitude) * shrink_distance for v in vector_to_centroid
        ]
        
        # Calculate the new coordinate
        new_coord = [
            coord[i] + scaled_vector[i] for i in range(3)
        ]
        adjusted_coords.append(new_coord)
    
    return adjusted_coords


def print_pdb_file(coords):
    """
    Prints the coordinates in PDB format.

    Args:
        coords (list): A list of coordinate tuples.

    """
    for i, coord in enumerate(coords):
        atom_line = f"ATOM  {i+1:5d}  DUM DUM A   1    {coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}"
        print(atom_line)


def main():
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["clustering_generation"])
    acfg = cfg["analysis"]

    pdb_file_path = acfg["paths"]["merged_ligands"]
    all_coords = extract_pdb_coordinates(pdb_file_path)
    unique_coords = eliminate_redundant_coords(all_coords)
    # dense_coords = eliminate_non_dense(unique_coords)
    adjusted_coords = shrink(unique_coords, 4)
    print_pdb_file(adjusted_coords)


if __name__ == "__main__":
    main()
