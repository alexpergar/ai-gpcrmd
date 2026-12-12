"""
As the input from the terminal it receives a uniprot ID. It prints a a string
to select the TM residues in a Chimera friendly format.
"""


import requests
import sys


uniprotid = sys.argv[1].lower()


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


if __name__ == "__main__":
    uniprot_name = uniprot_id2uniprot_name(uniprotid)
    uniprot_name = correct_name_for_gpcrdb(uniprot_name)
    tm_resids = get_tm_resids(uniprot_name)
    tm_resids_ranges = convert_to_ranges(tm_resids)
    print(tm_resids_ranges)
