"""
This script extracts frames from a molecular dynamics trajectory
based on a specified selection and stride, saving each selected frame
as a separate PDB file.

Topology, trajectory, selection, stride and output directory are read from
the config.yaml of this module. To run, select every replicate and run it
each time:

python -m alphagpcr.gpr32.extract_frames x1
"""


import os
import sys

import MDAnalysis as mda
from MDAnalysis.coordinates.PDB import PDBWriter

from alphagpcr.common.utils import load_root_config, load_analysis_config


def main():
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["gpr32"])
    acfg = cfg["analysis"]

    # === USER INPUT ===
    replicate = sys.argv[1]       # e.g., x1, x2, x3
    state = acfg["extract_frames"]["state"]
    aligned_sims_dir = acfg["paths"]["aligned_sims_dir"]
    top_file = os.path.join(aligned_sims_dir, acfg["extract_frames"]["topology"])
    traj_file = os.path.join(aligned_sims_dir, f"{state}_{replicate}_tm_aligned.xtc")
    selection = acfg["extract_frames"]["selection"]  # MDAnalysis selection syntax
    stride = acfg["extract_frames"]["stride"]        # e.g., 10 to save every 10th frame
    outdir = acfg["paths"]["outdir_frames"]          # output directory
    output_prefix = replicate     # output will be x_f0001.pdb, x_f0002.pdb, ...
    os.makedirs(outdir, exist_ok=True)

    # === LOAD UNIVERSE ===
    u = mda.Universe(top_file, traj_file, in_memory=True, in_memory_step=stride)
    print(len(u.trajectory))

    # Select residues (done once, re-evaluated each frame automatically)
    sel = u.select_atoms(selection)

    # === LOOP THROUGH FRAMES AND SAVE ===
    for i, ts in enumerate(u.trajectory):
        frame_id = i + 1
        outname = f"{outdir}/{output_prefix}_f{frame_id:04d}.pdb"
        with PDBWriter(outname) as pdb:
            pdb.write(sel)
        print(f"Saved: {outname}")

    print("Done!")


if __name__ == "__main__":
    main()
