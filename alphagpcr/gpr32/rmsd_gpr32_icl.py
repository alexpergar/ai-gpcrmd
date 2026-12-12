"""
Script to find the most similar frame in MD simulations to a given PDB
structure, based on RMSD calculations over the ICL backbone.

It was used specifically for the GPR32 receptor novel structure.
"""


# Warnings handling (deprecation mainly).
import warnings
from Bio import BiopythonDeprecationWarning
warnings.filterwarnings('ignore', category=BiopythonDeprecationWarning)


import os
from os.path import join as pjoin

import MDAnalysis as mda
from MDAnalysis.analysis.rms import rmsd as mda_rmsd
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
    OUTDIR = acfg["paths"]["outdir_icl"]

    # Arguments.
    uniprotid = acfg["uniprotid"] # GPR32
    pdb_path = acfg["paths"]["pdb"]
    pdb_chain = acfg["pdb_chain"]
    sidechain_or_ca = acfg["icl"]["sidechain_or_ca"]
    stride = acfg["stride"]

    # Main.
    uniprot_name = uniprot_id2uniprot_name(uniprotid)
    receptor_residues = request_residues_numbering(uniprot_name)
    align_resids = receptor_residues["tm"]
    icl_residues = receptor_residues["icl"] # According to GPCRdb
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
            sidechain_or_ca=sidechain_or_ca,
            is_log=True)
        print(f"{state} TM residues matching - % matched: {tm_matched['perc_match']*100:.2f}%")
        tm_atoms_pdb = tm_matched["atomids"][0]
        tm_atoms_sim = tm_matched["atomids"][1]

        # Find matching ICL residues between the simulation and target PDBs.
        icl_matched = find_matching_residues(
            pdb1_path=pdb_path,
            pdb2_path=sim_pdb_path,
            chain1=pdb_chain,
            chain2="P",
            sel_resids=icl_residues,
            sidechain_or_ca=sidechain_or_ca,
            is_log=True)
        icl_atoms_pdb = icl_matched["atomids"][0]
        icl_atoms_sim = icl_matched["atomids"][1]
        # Calculate RMSD of the model.
        # We first align the model to TM backbone...
        model_u = mda.Universe(sim_pdb_path)
        align_sim_to_pocket(model_u, pdb_u,
            sele_mob_str="index " + " ".join(tm_atoms_sim),
            sele_ref_str="index " + " ".join(tm_atoms_pdb)
        )
        # ...and then calculate ICL RMSD.
        model_icl_atoms = model_u.select_atoms("index " + " ".join(icl_atoms_sim))
        pdb_icl_atoms = pdb_u.select_atoms("index " + " ".join(icl_atoms_pdb))
        icl_rmsd = mda_rmsd(model_icl_atoms.positions,
                            pdb_icl_atoms.positions,
                            superposition=False)

        # Save the aligned model structure.
        outfile_path = pjoin(aligned_frames_dir, f"{state}_model_pocket.pdb")
        model_u.select_atoms("protein").write(outfile_path)
        add_row_to_dict(results, "tm_backbone", "icl_backbone", state, "model", 0, icl_rmsd)

        # Align each simulation replicate to the target PDB residues.
        for rep in ["x1", "x2", "x3"]:
            simulation = simulations[f'{state}_{rep}']
        
            # Align to TM backbone...
            align_sim_to_pocket(simulation, pdb_u,
                sele_mob_str="index " + " ".join(tm_atoms_sim),
                sele_ref_str="index " + " ".join(tm_atoms_pdb)
            )

            # ...and calculate ICL RMSD per frame.
            sim_icl_atoms = simulation.select_atoms("index " + " ".join(icl_atoms_sim))
            pdb_icl_atoms = pdb_u.select_atoms("index " + " ".join(icl_atoms_pdb))
            frame_rmsd = []
            for i, ts in enumerate(simulation.trajectory):
                icl_rmsd = mda_rmsd(sim_icl_atoms.positions,
                                    pdb_icl_atoms.positions,
                                    superposition=False)
                frame_rmsd.append((i, icl_rmsd))
                add_row_to_dict(results, "tm_backbone", "icl_backbone", state, rep, i, icl_rmsd)

            # Save the lowest RMSD frame structure.
            sim_lowest_rmsd_frame = min(frame_rmsd, key=lambda x: x[1])[0]
            simulation.trajectory[sim_lowest_rmsd_frame]
            outfile_path = pjoin(aligned_frames_dir, f"{state}_{rep}_icl_f{sim_lowest_rmsd_frame}.pdb")
            simulation.select_atoms("protein").write(outfile_path)

    # Save results to CSV.
    results_df = pd.DataFrame(results)
    results_df.to_csv(pjoin(OUTDIR, "gpr32_icl_rmsd.csv"), index=False)

    # Show top results.
    results_df = results_df.sort_values(by="rmsd", ascending=True)
    print(results_df.head(5))


if __name__ == "__main__":
    main()
