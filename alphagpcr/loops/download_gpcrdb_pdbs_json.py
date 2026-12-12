"""
Download PDB entries from GPCRdb for all receptors in the GPCR list.
The PDB entries are saved as JSON files in the specified output directory.
"""


import requests
import json

from alphagpcr.common.utils import load_root_config
from alphagpcr.common.model import get_all_models


def request_pdbs_for_receptor(uniprotid_name, outfile):
    """
    Request and write a JSON with PDB entries for a given Uniprot name.
    Args:
        uniprotid_name (str): The Uniprot name of the receptor.
        outfile (str): Path to the output JSON file.
    """

    response = requests.get(
       f"https://gpcrdb.org/services/structure/protein/{uniprotid_name}").json()

    if response == []:
        print(f'[WARNING] No PDBs found for {uniprotid_name}.')
        with open(outfile, 'w') as fh:
            json.dump([], fh, indent=4)
        return

    with open(outfile, 'w') as fh:
        json.dump(response, fh, indent=4)


def main():

    cfg = load_root_config()

    for receptor in get_all_receptors():
        print(f'Processing pdbs of model {receptor.get_uniprot_name()}...')

        uniprot_id = receptor.get_uniprot_id()
        uniprot_name = receptor.get_uniprot_name()
        request_pdbs_for_receptor(
            uniprot_name,
            f"{cfg['paths']['gpcrdb_structures_list']}/{uniprot_id}.json")

if __name__ == "__main__":
    main()
    

