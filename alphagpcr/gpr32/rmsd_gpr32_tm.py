"""
Script to find the most similar frame in MD simulations to a given PDB
structure, based on RMSD calculations over the TM backbone.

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
    OUTDIR = acfg["paths"]["outdir_tm"]

    # Arguments.
    uniprotid = acfg["uniprotid"] # GPR32
    pdb_path = acfg["paths"]["pdb"]
    pdb_chain = acfg["pdb_chain"]
    stride = acfg["stride"]

    # Main.
    uniprot_name = uniprot_id2uniprot_name(uniprotid)
    receptor_residues = request_residues_numbering(uniprot_name)
    align_resids = receptor_residues["tm"]
    pdb_u = mda.Universe(pdb_path)

    # Create aligned frames PDB folder
    aligned_frames_dir = pjoin(OUTDIR, "aligned_frames")
    if not os.path.exists(aligned_frames_dir):
        os.makedirs(aligned_frames_dir)

    results = {
        "aligned_to": [],
        "selection": [],
        "state": [],
        "replicate": [],
        "frame": [],
        "rmsd": [],
    }

    for state in ["active", "inactive"]:
        # Load the simulations.
        simulations = load_simulation_replicates(SIMSDIR, uniprotid, state, stride=stride)
        sim_pdb_path = pjoin(SIMSDIR, uniprotid, state, 'structure.pdb')
        sim_psf_path = pjoin(SIMSDIR, uniprotid, state, 'structure.psf')

        # Find matching TM residues between the simulation and target PDBs.
        tm_matched = find_matching_residues(
            pdb1_path=pdb_path,
            pdb2_path=sim_pdb_path,
            chain1=pdb_chain,
            chain2="P",
            sel_resids=align_resids,
            is_sidechain=False)
        print(f"{state} TM residues matching - % matched: {tm_matched['perc_match']*100:.2f}%")
        tm_atoms_pdb = tm_matched["atomids"][0]
        tm_atoms_sim = tm_matched["atomids"][1]

        # Calculate RMSD of the model.
        model_u = mda.Universe(sim_pdb_path)
        model_alignment = align_sim_to_pocket(model_u, pdb_u,
            sel_mob="index " + " ".join(tm_atoms_sim),
            sel_ref="index " + " ".join(tm_atoms_pdb)
        )
        add_row_to_dict(results, "tm_backbone", "tm_backbone", state, "model", 0, model_alignment[0][1])
        outfile_path = pjoin(aligned_frames_dir, f"{state}_model_tm.pdb")
        model_u.select_atoms("protein").write(outfile_path)

        # Align each simulation replicate to the target PDB residues.
        for rep in ["x1", "x2", "x3"]:
            simulation = simulations[f'{state}_{rep}']
        
            # Align to TM backbone...
            alignment = align_sim_to_pocket(simulation, pdb_u,
                sel_mob="index " + " ".join(tm_atoms_sim),
                sel_ref="index " + " ".join(tm_atoms_pdb)
            )

            # ...and extract TM RMSD per frame.
            for frame, rmsd in alignment:
                add_row_to_dict(results, "tm_backbone", "tm_backbone", state, rep, frame, rmsd)

            # Save the lowest RMSD frame structure.
            sim_lowest_rmsd_frame = min(alignment, key=lambda x: x[1])[0]
            simulation.trajectory[sim_lowest_rmsd_frame]
            outfile_path = pjoin(aligned_frames_dir, f"{state}_{rep}_tm_f{sim_lowest_rmsd_frame}.pdb")
            simulation.select_atoms("protein").write(outfile_path)


    results_df = pd.DataFrame(results)
    results_df.to_csv(pjoin(OUTDIR, "gpr32_tm_rmsd.csv"), index=False)


if __name__ == "__main__":
    main()
