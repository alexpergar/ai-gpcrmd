"""
Script to align the MD simulations to a given PDB structure on the TM residues
and save the aligned trajectories (one XTC per state and replicate) and the
aligned structure.

It was used specifically for the GPR32 receptor novel structure.
"""


# Warnings handling (deprecation mainly).
import warnings
from Bio import BiopythonDeprecationWarning
warnings.filterwarnings('ignore', category=BiopythonDeprecationWarning)


import os
from os.path import join as pjoin

import MDAnalysis as mda
import pandas as pd

from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.gpr32.mda_match import find_matching_residues
from alphagpcr.gpr32.common import *


def main():
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["gpr32"])
    acfg = cfg["analysis"]

    # Paths.
    SIMSDIR = acfg["paths"]["sims_dir"]
    OUTDIR = acfg["paths"]["outdir_align_tm"]

    # Arguments.
    uniprotid = acfg["uniprotid"] # GPR32
    pdb_path = acfg["paths"]["pdb"]
    pdb_chain = acfg["pdb_chain"]
    output_sele = acfg["align_tm"]["output_sele"]
    stride = acfg["stride"]

    # Main.
    uniprot_name = uniprot_id2uniprot_name(uniprotid)
    receptor_residues = request_residues_numbering(uniprot_name)
    align_resids = receptor_residues["tm"]
    pdb_u = mda.Universe(pdb_path)

    for state in ["active", "inactive"]:
        # Load the simulations.
        simulations = load_simulation_replicates(SIMSDIR, uniprotid, state, stride=stride)
        sim_pdb_path = pjoin(SIMSDIR, uniprotid, state, 'structure.pdb')
        sim_psf_path = pjoin(SIMSDIR, uniprotid, state, 'structure.psf')

        # Find matching pocket residues between the simulation and target PDBs.
        align_matched = find_matching_residues(
            pdb1_path=pdb_path,
            pdb2_path=sim_pdb_path,
            chain1=pdb_chain,
            chain2="P",
            sel_resids=align_resids,
            sidechain_or_ca="ca",
            is_log=True)
        print(f"{state} pocket residues matching - % matched: {align_matched['perc_match']*100:.2f}%")
        align_atoms_pdb = align_matched["atomids"][0]
        align_atoms_sim = align_matched["atomids"][1]

        # Align each simulation replicate to the target PDB residues.
        for rep in ["x1", "x2", "x3"]:
            print(f"Aligning {state} replicate {rep}...")
            simulation = simulations[f'{state}_{rep}']

            model_alignment = align_sim_to_pocket(simulation, pdb_u,
                sele_mob_str="index " + " ".join(align_atoms_sim),
                sele_ref_str="index " + " ".join(align_atoms_pdb)
            )

            # Save aligned trajectory
            # outfile_path = pjoin(OUTDIR, f"{state}_{rep}_tm_aligned.dcd")
            outfile_path = pjoin(OUTDIR, f"{state}_{rep}_tm_aligned.xtc")
            pdb_outfile_path = pjoin(OUTDIR, f"{state}_tm_aligned.pdb") # Should be the same for all replicates
            # simulation.select_atoms("protein").write(outfile_path, frames="all")
            simulation.select_atoms(output_sele).write(outfile_path, frames='all')#, frames=simulation.trajectory[::5])
            simulation.select_atoms(output_sele).write(pdb_outfile_path)


if __name__ == "__main__":
    main()
