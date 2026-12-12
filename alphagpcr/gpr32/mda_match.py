"""
Module to find matching residues between two PDB structures using MDAnalysis.
"""


# Warnings handling (deprecation mainly).
import warnings
from Bio import BiopythonDeprecationWarning
warnings.filterwarnings('ignore', category=BiopythonDeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="Bio.pairwise2")


import MDAnalysis as mda
from Bio import pairwise2
from Bio.PDB import PDBParser, PPBuilder


three_to_one = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y',
}


# Functions.
def log(message, is_log):
    """Logs a message if is_log is True."""
    if is_log:
        print(f"{message}")


def find_matching_residues(pdb1_path, pdb2_path, chain1, chain2,
                           sel_resids, sidechain_or_ca, is_log=False):
    """
    Finds matching residues between two PDB structures.
    WARNING: The first PDB must be correctly annotated to select it with the 
    input selection `sel_resids`.
    Args:
        pdb1_path (str): Path to the first PDB structure.
        pdb2_path (str): Path to the second PDB structure.
        chain1 (str): Chain ID for the first structure.
        chain2 (str): Chain ID for the second structure.
        sel_resids (list): List of residue IDs to consider for matching.
        sidechain_or_backbone (str): Whether to consider sidechain, backbone, or all atoms for matching. Defaults to "backbone".
        is_log (bool): Whether to log progress messages. Defaults to False.
    Returns:
        dict: A dictionary containing matching residue and atom indices, and the percentage of matched residues.
    """
    # Load the structures.
    u1 = mda.Universe(pdb1_path)
    u2 = mda.Universe(pdb2_path)

    # Map the residues and select only the specified residues.
    mapping = map_residues(pdb1_path, pdb2_path, chain1, chain2)
    log(f"[*] Initial mapping has {len(mapping)} residues.", is_log)
    mapping = [m for m in mapping if int(m[0]) in list(map(int, sel_resids))]
    log(f"[*] After applying selection, {len(mapping)} residues remain for matching.", is_log)

    residues_indexes = [[],[]]
    atom_indexes = [[],[]]
    for i in range(len(mapping)):
        resid1 = mapping[i][0]
        resid2 = mapping[i][1]

        if sidechain_or_ca == "sidechain":
            u1_sel = u1.select_atoms(f"protein and not backbone and not name H* and chainID {chain1} and resid {resid1}")
            u2_sel = u2.select_atoms(f"protein and not backbone and not name H* and chainID {chain2} and resid {resid2}")
        elif sidechain_or_ca == "sidechain_and_ca":
            u1_sel = u1.select_atoms(f"protein and (name CA or not backbone) and not name H* and chainID {chain1} and resid {resid1}")
            u2_sel = u2.select_atoms(f"protein and (name CA or not backbone) and not name H* and chainID {chain2} and resid {resid2}")
        elif sidechain_or_ca == "ca":
            u1_sel = u1.select_atoms(f"protein and name CA and chainID {chain1} and resid {resid1}")
            u2_sel = u2.select_atoms(f"protein and name CA and chainID {chain2} and resid {resid2}")
        else:
            raise ValueError("sidechain_or_ca must be 'sidechain', 'sidechain_and_ca', or 'ca'.")

        n_atoms_u1 = len(u1_sel.atoms)
        n_atoms_u2 = len(u2_sel.atoms)
        # If it has no atoms, skip.
        if 0 in [n_atoms_u1, n_atoms_u2]:
            log(f"[-] Skipping resid {resid1} -> {resid2}: {n_atoms_u1} != {n_atoms_u2}", is_log)
            continue

        resname_u1 = u1_sel.resnames[0]
        resname_u2 = u2_sel.resnames[0]

        # Map protonated histidines to standard HIS.
        if resname_u1 == 'HSD' or resname_u1 == 'HSE' or resname_u1 == 'HSP':
            resname_u1 = 'HIS'
        if resname_u2 == 'HSD' or resname_u2 == 'HSE' or resname_u2 == 'HSP':
            resname_u2 = 'HIS'

        # Skip if not same residue name or not same number of atoms.
        if not resname_u1 == resname_u2 or not n_atoms_u1 == n_atoms_u2:
            log(f"[-] Skipping resid {resid1} -> {resid2}: {resname_u1}({n_atoms_u1}) != {resname_u2}({n_atoms_u2})", is_log)
            continue

        log(f"[+] Matching resid {resid1} -> {resid2}: {resname_u1}({n_atoms_u1}) == {resname_u2}({n_atoms_u2})", is_log)
        residues_indexes[0].append(str(resid1))
        residues_indexes[1].append(str(resid2))
        atom_indexes[0].extend([str(x) for x in u1_sel.indices.tolist()]) # This is just to convert from np.int64 to string
        atom_indexes[1].extend([str(x) for x in u2_sel.indices.tolist()])

    # Calculate percentage of matched residues.
    perc_match = len(residues_indexes[0]) / len(mapping)
    if perc_match == 0:
        return None
    log(f"[*] Final matching percentage: {perc_match}", is_log)
    
    return {
        "resids": residues_indexes,
        "atomids": atom_indexes,
        "perc_match": perc_match
    }


def get_sequence_and_resids(pdb_path, chain_id=None):
    """
    Extracts sequence and residue IDs from a PDB structure.
    Args:
        pdb_path (str): Path to the PDB file.
        chain_id (str): Chain ID to extract. If None, the first chain is used.
    Returns:
        tuple: A tuple containing the sequence (str) and a list of residue IDs (list).
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pdb", pdb_path)
    
    # If no chain specified, take the first one
    if chain_id is None:
        chain_id = list(structure[0].get_chains())[0].id

    chain = structure[0][chain_id]
    
    # Map protonated histidines to standard HIS
    hist_variants = {'HSD': 'HIS', 'HSE': 'HIS', 'HSP': 'HIS'}
    
    sequence_one_letter = ""
    resids = []

    for residue in chain:
        # Skip heteroatoms and water
        if residue.id[0] != ' ':
            continue
            
        resname = residue.get_resname()
        
        # Map histidine variants to HIS
        if resname in hist_variants:
            resname = hist_variants[resname]
        
        try:
            # Convert three-letter code to one-letter code
            one_letter = three_to_one[resname]
            sequence_one_letter += one_letter
            resids.append(residue.get_id()[1])
        except KeyError:
            # Skip non-standard residues
            print("[WARNING] Nonstandard residue found:", resname)
            continue

    return sequence_one_letter, resids


def map_residues(pdb1_path, pdb2_path, chain1=None, chain2=None):
    """
    Aligns two PDB sequences and maps residue IDs.
    Args:
        pdb1_path (str): Path to the first PDB file.
        pdb2_path (str): Path to the second PDB file.
        chain1 (str): Chain ID for the first structure. If None, the first chain is used.
        chain2 (str): Chain ID for the second structure. If None, the first chain is used.
    Returns:
        list: A list of tuples mapping residue IDs from pdb1 to pdb2.
    """
    seq1, resids1 = get_sequence_and_resids(pdb1_path, chain1)
    seq2, resids2 = get_sequence_and_resids(pdb2_path, chain2)

    # Align sequences
    alignments = pairwise2.align.globalxx(seq1, seq2)
    aln1, aln2, score, start, end = alignments[0]

    i1, i2 = 0, 0
    mapping = []

    for a1, a2 in zip(aln1, aln2):
        if a1 != "-" and a2 != "-":
            mapping.append((resids1[i1], resids2[i2]))
        if a1 != "-":
            i1 += 1
        if a2 != "-":
            i2 += 1

    return mapping