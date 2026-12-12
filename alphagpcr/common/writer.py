"""
Module for writing results to files.
"""


import pandas as pd


def write_results(outfile, dataframe):
    """
    Write the results to a CSV file.
    
    Args:
        outfile (str): The path to the output CSV file.
        results (dict): The results to write, organized as a dictionary of lists.
    """
    with open(outfile, "w") as fh:
        df = pd.DataFrame(dataframe)
        df.to_csv(fh, index=False)