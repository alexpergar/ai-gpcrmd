# process_pdb.py

import sys
import logging
import mdtraj as md
import os

LOGFMT = "%(asctime)s %(filename)-20s %(levelname)-8s %(message)s"
logging.basicConfig(level=logging.INFO, format=LOGFMT)

def pdb_to_filtered_trajectory(pdb_file, output_dir):
    base_name = os.path.splitext(os.path.basename(pdb_file))[0]
    xtc_file = os.path.join(output_dir, f"{base_name}.xtc")
    filtered_xtc_file = os.path.join(output_dir, "filtered.xtc")
    filtered_pdb_file = os.path.join(output_dir, "filtered.pdb")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    

    logging.info(f"Loading PDB file: {pdb_file}")
    structure = md.load(pdb_file, standard_names=False)
    logging.info(f"Saving single-frame trajectory to: {xtc_file}")
    structure.save_xtc(xtc_file)
  
    logging.info(f"Loading trajectory from XTC file: {xtc_file} with topology from PDB file")
    trajectory = md.load(xtc_file, top=pdb_file)
    
    logging.info("Filtering trajectory to include only protein atoms")
    atom_indices = trajectory.topology.select("protein")
    trajectory = trajectory.atom_slice(atom_indices)
    
    logging.info("Aligning filtered trajectory to frame 0")
    trajectory.superpose(trajectory, frame=0)

    logging.info(f"Saving filtered trajectory to: {filtered_xtc_file}")
    trajectory.save_xtc(filtered_xtc_file)
    
    logging.info(f"Saving first frame of filtered trajectory to: {filtered_pdb_file}")
    trajectory[0].save_pdb(filtered_pdb_file)
    
    logging.info("Processing completed successfully.")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: process_pdb.py pdb_file output_dir")
        sys.exit(1)
    
    _, pdb_file, output_dir = sys.argv
    pdb_to_filtered_trajectory(pdb_file, output_dir)