# Load the files
mol new {0}
mol addfile {1} step 10 waitfor all

set num_frames [molinfo top get numframes]
set prot_ca_protein        [atomselect top "protein and name CA"]

# Write RMSF to file
set rmsf      [measure rmsf $prot_ca_protein first 0 last [expr {{$num_frames-1}}] step 1]
set rmsf_file [open {2} w]
puts $rmsf_file "resid;rmsf"
for {{set i 0}} {{$i < [$prot_ca_protein num]}} {{incr i}} {{
    puts $rmsf_file "[lindex [$prot_ca_protein get resid] $i];[lindex $rmsf $i]" 
}}
close $rmsf_file

quit