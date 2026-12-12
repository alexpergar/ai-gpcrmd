# Computes the pocket descriptors of the pocket around the universal ligand for
# a single closest-frame PDB (output of 05_extract_cluster_frames.py).
#
# Paths, software and parameters are read from the config.yaml of the
# clustering generation module (see get_config_value.py).
#
# Usage:
# find results/clustering/generation/05_closest_pdbs -name "*closest*.pdb" -exec alphagpcr/clustering/generation/06_descriptors/single.sh {} \;

target_pdb=$1 #format: closest_a6ngy5_c0_active_x1_34.pdb

# Get the uniprotid and the cluster.
uniprotid=$(echo "$(basename $target_pdb)" | cut -d'_' -f2)
cluster=$(echo "$(basename $target_pdb)" | cut -d'_' -f3)

# Constant paths (from the config).
SCRIPTS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cfg() { python $SCRIPTS_DIR/get_config_value.py "$1"; }

TMP_DIR=$(cfg paths.tmp)
CHIMERA=$(cfg software.chimera)
MDPOCKET=$(cfg analysis.software.mdpocket)
RESULTS_DIR="$(cfg analysis.paths.outdir_descriptors)/$uniprotid/$cluster"
UNIV_LIG_WRECEPTOR=$(cfg analysis.paths.universal_ligand_with_reference)
ISOVALUE=$(cfg analysis.descriptors.isovalue)
MAX_ALPHA_SIZE=$(cfg analysis.descriptors.max_alpha_size)

# Align the PDB to the universal ligand with reference receptor. Save the PDB with univ ligand.
mkdir -p $RESULTS_DIR/00_original
cd $RESULTS_DIR/00_original

tm_residues_ref=$(cfg analysis.descriptors.tm_residues_ref) # A2a TM residues selection
tm_residues_target=$(python $SCRIPTS_DIR/get_tm_resids.py $uniprotid)
chimera_script=$TMP_DIR/align_tmp_${RANDOM}.chimera
cat > $chimera_script <<EOF
matchmaker #1:$tm_residues_target #0:$tm_residues_ref
delete #0 & ~:DUM
combine #0,1 modelId 3
write format pdb #3 $RESULTS_DIR/00_original/gpcr_wunivlig.pdb
EOF

output=$($CHIMERA --nogui $UNIV_LIG_WRECEPTOR $target_pdb cmd:$chimera_script)
echo $output
#rm $chimera_script
rmsd_pruned=$(echo "$output" | grep "RMSD between" | awk -F'is ' '{print $2}' | awk -F' ' '{print $1}')
rmsd_all=$(echo "$output" | grep "RMSD between" | awk -F': ' '{print $2}' | awk -F')' '{print $1}')
#mv $TMP_DIR/gpcr_wunivlig.pdb $RESULTS_DIR/00_original

# Process the PDB to obtain the trajectory.
mkdir -p $RESULTS_DIR/01_processed_pdb
cd $RESULTS_DIR/01_processed_pdb
python $SCRIPTS_DIR/process_PDB.py $RESULTS_DIR/00_original/gpcr_wunivlig.pdb $RESULTS_DIR/01_processed_pdb/

# Run MDpocket to obtain the pocket densities.
mkdir -p $RESULTS_DIR/02_mdpocket_out
cd $RESULTS_DIR
$MDPOCKET --trajectory_file 01_processed_pdb/filtered.xtc --trajectory_format xtc -f 01_processed_pdb/filtered.pdb --max_alpha_size $MAX_ALPHA_SIZE
mv mdpout* 02_mdpocket_out
mv time.txt 02_mdpocket_out

# Extract the grid points as a PDB from the density file.
mkdir -p $RESULTS_DIR/03_grid_points
cd $RESULTS_DIR/03_grid_points
python $SCRIPTS_DIR/extractISOPdb.py $RESULTS_DIR/02_mdpocket_out/mdpout_dens_grid.dx grid_points.pdb $ISOVALUE

# Extract the pocket around the universal ligand.
mkdir -p $RESULTS_DIR/04_pocket_extraction
cd $RESULTS_DIR/04_pocket_extraction
python $SCRIPTS_DIR/extract_pocket.py $RESULTS_DIR/03_grid_points/grid_points.pdb $RESULTS_DIR/00_original/gpcr_wunivlig.pdb

# Get the descriptors from the resulting pocket.
mkdir -p $RESULTS_DIR/05_descriptors
cd $RESULTS_DIR
$MDPOCKET --trajectory_file 01_processed_pdb/filtered.xtc --trajectory_format xtc -f 01_processed_pdb/filtered.pdb --selected_pocket 04_pocket_extraction/pocket_co_4.0A.pdb
mv mdpout* 05_descriptors

echo "${uniprotid};${cluster};${rmsd_pruned};${rmsd_all}" >> $RESULTS_DIR/../../rmsd_to_ref.csv
