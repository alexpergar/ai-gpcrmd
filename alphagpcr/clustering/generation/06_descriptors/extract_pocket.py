
import sys

from pocket_funs import extract_pocket_ISO


isomap_pdb = sys.argv[1]
ligand_pdb = sys.argv[2]


if __name__ == "__main__":
    extract_pocket_ISO(isomap_pdb, ligand_pdb, ligand_resname='DUM')
