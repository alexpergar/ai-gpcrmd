"""
Module for checking the coverage of resolved GPCR structures in UniProt and
GPCRdb. Generally, GPCRdb is the more comprehensive source for GPCR structures,
as sometimes UniProt structure entries consist on non-GPCR parts of the protein.
"""


import requests
import json
from os.path import join as pjoin

import pandas as pd

from alphagpcr.common.writer import write_results
from alphagpcr.common.logger import setup_logger
from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.common.model import get_all_models


def request_crystal_exist_uniprot(uniprot_name: str) -> bool:
    """
    Requests whether a crystal structure exists for a given UniProt name.
    Args:
        uniprot_name (str): The UniProt name of the receptor.
    Returns:
        bool: True if a crystal structure exists, False otherwise.
    """
    response = requests.get(
        "https://www.uniprot.org/uniprot/" + uniprot_name + ".json")
    json_text = json.dumps(response.json())

    if 'PDB' in json_text:
        return True
    else:
        return False


def request_crystal_exist_gpcrdb(uniprot_name: str) -> bool:
    """
    Requests whether a crystal structure exists for a receptor in GPCRdb.
    Args:
        uniprot_name (str): The GPCRdb name of the receptor.
    Returns:
        bool: True if a crystal structure exists, False otherwise.
    """
    response = requests.get(
        "https://gpcrdb.org/services/structure/protein/" + uniprot_name)

    if response.json() == []:
        return False
    else:
        return True


def main():

    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["coverage"])
    logger = setup_logger(cfg["analysis"]["paths"]["outdir"])
    logger.info("Starting coverage analysis.")

    results = {
        "uniprot_id": [],
        "uniprot_name": [],
        "class": [],
        "subclass1": [],
        "subclass2": [],
        "subclass3": [],
        "resolved_in_uniprot": [],
        "resolved_in_gpcrdb": []
    }

    for model in get_all_models():
        logger.info(f"Checking coverage for model {model.get_uniprot_id()}.")
        results["uniprot_id"].append(model.get_uniprot_id())
        results["uniprot_name"].append(model.get_uniprot_name())
        results["class"].append(model.get_class())
        results["subclass1"].append(model.get_subclass1())
        results["subclass2"].append(model.get_subclass2())
        results["subclass3"].append(model.get_subclass3())
        results["resolved_in_uniprot"].append(
            request_crystal_exist_uniprot(model.get_uniprot_name()))
        results["resolved_in_gpcrdb"].append(
            request_crystal_exist_gpcrdb(model.get_gpcrdb_name()))


    outfile = cfg["analysis"]["paths"]["outfile"]
    write_results(outfile, results)
    logger.info(f"Coverage results written to {outfile}.")


if __name__ == "__main__":
    main()