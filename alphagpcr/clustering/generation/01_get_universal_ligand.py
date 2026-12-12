"""
For every uniprotID simulated, it takes all the PDBs that include a ligand in
the orthosteric site and aligns them with Chimera to reference structure, in our
case the PDB 6GDG of the A2A receptor. Then, it saves the aligned PDB but only
the ligand. Later we can fuse all the PDBs together with any software like 
Chimera.
"""


import os
import requests
import json
import uuid

from alphagpcr.common.utils import load_root_config, load_analysis_config
from alphagpcr.clustering.generation.request_and_cache import cache_request_wrap


cfg = load_root_config()
cfg = load_analysis_config(cfg, cfg["configs"]["clustering_generation"])
acfg = cfg["analysis"]

CHIMERA = cfg["software"]["chimera"]
PDBS_DIR = cfg["paths"]["pdbs"]
TMP_DIR = cfg["paths"]["tmp"]
REF_GPCR = acfg["paths"]["reference_gpcr"]
GPCRDB_PDB_JSON = acfg["paths"]["gpcrdb_pdb_json"]
OUTDIR = acfg["paths"]["outdir_ligand"]


def get_every_uniprotid():
    """
    Returns the 402 UniProt IDs that we have simulated.
    """
    return ["O00590", "P07550", "P08172", "P08173", "P08588", "P08908", "P08912", "P08913", "P0DMS8", "P11229", "P13945", "P18089",
            "P18825", "P20309", "P21730", "P25100", "P25106", "P28221", "P28222", "P28223", "P28335", "P28566", "P29274", "P29275",
            "P30411", "P30542", "P30556", "P30939", "P32238", "P32246", "P32247", "P34969", "P35348", "P35368", "P35414", "P41595",
            "P41597", "P46663", "P47898", "P50052", "P50406", "P51677", "P51679", "P51681", "Q01718", "Q13639", "Q16570", "Q16581",
            "Q9NPB9", "Q9P296", "O00421", "O00574", "O14842", "O14843", "O15552", "O43603", "O60755", "O60883", "P14416", "P21462",
            "P21554", "P21728", "P21917", "P21918", "P23945", "P24530", "P25024", "P25025", "P25089", "P25090", "P25101", "P30968",
            "P32239", "P32248", "P32302", "P34972", "P35462", "P46091", "P46092", "P47211", "P49238", "P49682", "P51684", "P51685",
            "P51686", "P61073", "Q5NUL3", "Q6DWJ6", "Q7Z601", "Q7Z602", "Q8IZ08", "Q8TDV2", "Q8TDV5", "Q92847", "Q96CH1", "Q96P66", 
            "Q99788", "Q9NS75", "Q9UNW8", "Q9Y271", "O00155", "O00270", "O14626", "O15218", "O15354", "O15529", "O43194", "O75388",
            "O95800", "P32249", "P46089", "P46093", "P46095", "P47775", "P49685", "P60893", "Q13304", "Q14330", "Q14439", "Q15760",
            "Q16538", "Q49SQ1", "Q6NV75", "Q86SP6", "Q8N6U8", "Q8NDV2", "Q8NGU9", "Q8TDT2", "Q8TDU6", "Q8TDV0", "Q96P67", "Q96P69",
            "Q99527", "Q99678", "Q99679", "Q99680", "Q9BXC1", "Q9BZJ6", "Q9BZJ7", "Q9BZJ8", "Q9HC97", "Q9NQS5", "Q9NS66", "Q9NS67",
            "Q9NYM4", "Q9UJ42", "Q9UPC5", "Q9Y2T5", "Q9Y2T6", "Q9Y5Y3", "O43193", "O75473", "P04201", "P21452", "P22888", "P25021",
            "P25103", "P28336", "P29371", "P30550", "P32245", "P33032", "P35367", "P35410", "P41968", "P43657", "P48039", "P48145",
            "P49019", "P49286", "Q01726", "Q13585", "Q15722", "Q86SM5", "Q86SM8", "Q8TDS4", "Q8TDS7", "Q92633", "Q969F8", "Q969V1",
            "Q96AM1", "Q96LA9", "Q96LB0", "Q96LB1", "Q96LB2", "Q99677", "Q99705", "Q9BXB1", "Q9BXC0", "Q9BY21", "Q9GZN0", "Q9GZQ4",
            "Q9H1C0", "Q9H3N8", "Q9HB89", "Q9HBW0", "Q9HBX8", "Q9NPC1", "Q9UBY5", "Q9Y5N1", "A6NGY5", "O43613", "O95665", "P03999",
            "P41143", "P41145", "P41146", "P47890", "P48146", "P49146", "P50391", "Q15743", "Q15761", "Q6U736", "Q6W5P4", "Q8NGF3", 
            "Q8NGJ5", "Q8NGJ6", "Q8NGJ7", "Q8NGJ8", "Q8NGJ9", "Q8NGK0", "Q8NGK1", "Q8NH01", "Q8NH59", "Q8NH61", "Q8NH64", "Q8TCB6",
            "Q99463", "Q9GZQ6", "Q9H1Y3", "Q9H255", "Q9H2C8", "Q9H339", "Q8TE23", "Q96K78", "Q9BY15", "Q9HBW9", "Q9UBS5", "Q9Y653",
            "Q9H340", "Q9H341", "Q9H342", "Q9H343", "Q9H344", "Q9P1Q5", "Q9UHM6", "Q9Y5P0", "Q9Y5P1", "Q9Y5X5", "O00254", "O00398",
            "O43614", "O95136", "O95977", "P21453", "P21731", "P25105", "P25116", "P30559", "P30872", "P30874", "P31391", "P32745",
            "P34995", "P35346", "P35408", "P41231", "P43088", "P43115", "P43116", "P43119", "P47900", "P49683", "P51582", "P55085",
            "Q13258", "Q15077", "Q15391", "Q86VZ1", "Q8IYL9", "Q8NFJ6", "Q8TCW9", "Q8TDS5", "Q8TDU9", "Q8WXD0", "Q96G91", "Q96P65",
            "Q96P68", "Q96RI0", "Q96RJ0", "Q99500", "Q9BPV8", "Q9BXA5", "Q9H228", "Q9H244", "Q9HBX9", "Q9NSD7", "Q9P1P5", "Q9Y5Y4",
            "O00144", "O14804", "O60353", "O75084", "O95838", "P16473", "P30518", "P30988", "P32241", "P34981", "P34998", "P37288",
            "P41586", "P41587", "P43220", "P46094", "P47871", "P47872", "P47901", "P48546", "P49190", "P51810", "Q02643", "Q03431",
            "Q13467", "Q14332", "Q16602", "Q5UAW9", "Q5VW38", "Q86W33", "Q8NFJ5", "Q8NFN8", "Q969N4", "Q96N19", "Q96RI8", "Q96RI9",
            "Q99835", "Q9H461", "Q9NPG1", "Q9NQ84", "Q9NYV8", "Q9NYV9", "Q9NYW0", "Q9NZD1", "Q9NZH0", "Q9P1P4", "Q9UKP6", "Q9ULV1",
            "Q9ULW2", "Q9UP38", "P59533", "P59534", "P59535", "P59536", "P59537", "P59538", "P59539", "P59540", "P59541", "P59542",
            "P59543", "P59544", "P59551", "Q7RTR8", "Q9NYV7", "Q9NYW1", "Q9NYW2", "Q9NYW3", "Q9NYW4", "Q9NYW5", "Q9NYW6", "Q9NYW7",
            "O00222", "O15303", "O75899", "P41180", "P41594", "Q13255", "Q13324", "Q14416", "Q14831", "Q14832", "Q14833", "Q5T601",
            "Q5T6X5", "Q5T848", "Q6QNK2", "Q7RTX0", "Q7RTX1", "Q86SQ3", "Q86SQ6", "Q86Y34", "Q8IZF3", "Q8IZF4", "Q8IZF7", "Q8IZP9" ]


def uniprot_id2uniprot_name(uniprotid):
    """
    Get the Uniprot name (e.g. cb2_human) from a Uniprot ID (e.g. P12345).
    """
    response = requests.get(
        "https://www.uniprot.org/uniprot/" + uniprotid + ".xml")
    for line in response.text.split("\n"):
        line = line.strip()
        if line.startswith("<name>"):
            uniprot_name = line.split("<name>")[1].split("</name>")[0].lower()
            return uniprot_name


uniprot_id2uniprot_name = cache_request_wrap(
    uniprot_id2uniprot_name,
    str(acfg["paths"]["cache_dir"] / 'uniprotid2uniprotname.json'))


def get_pdb_codes_from_gpcrdb(uniprotid_name):
    """
    Get the associated PDBs to a Uniprot name from GPCRdb.
    """

    response = requests.get(
       f"https://gpcrdb.org/services/structure/protein/{uniprotid_name}").json()
    if response == []:
        return None
    if isinstance(response, dict):
        response = [response]

    pdbs_info = [ [ 
                    entry['pdb_code'],
                    entry['state'].lower(),
                    entry['preferred_chain']
                  ]
                  for entry in response ]
    return pdbs_info


get_pdb_codes_from_gpcrdb = cache_request_wrap(
    get_pdb_codes_from_gpcrdb,
    str(acfg["paths"]["cache_dir"] / 'cache_uniprotid2pdb.json'))


def download_pdb(pdb_code, output_folder):
    """
    Download (if necessary) a PDB from the PDB web page.
    """
    pdb_code = pdb_code.lower()
    file_path = os.path.join(output_folder, f'{pdb_code}.pdb')
    if os.path.isfile(file_path):
        return file_path

    response = requests.get(
       f"https://files.rcsb.org/download/{pdb_code}.pdb")
    if response.status_code == 200:
        with open(file_path, 'wb') as f:
            f.write(response.content)
        return file_path


def get_gpcr_family(uniprot_name):
    """
    Get the GPCR family for a given Uniprot name.
    """
    file = acfg["paths"]["classes_json"]
    with open(file, "r") as fh:
        json_data = json.load(fh)
        gpcr_class = json_data[uniprot_name]
    return gpcr_class


def align_with_chimera(ref_file, target_file, ligands_resname, output_file):
    """
    Align the target file with the reference file using Chimera.
    """
    # Writing and executing the Chimera align script.
    ligands_selection = ' & '.join([f'~::{res}' for res in ligands_resname])
    chimera_script = (f'open {ref_file}; open {target_file};'
                      f'mm #1 #0;'
                      f'del protein & #1;'
                      f'select {ligands_selection};'
                      f'del selected & #1;'
                      f'write relative #0 #1 {output_file}')
    tmp_script = os.path.join(TMP_DIR, f'tmp_chimera_script_{str(uuid.uuid4())}')
    with open(tmp_script, "w") as fh:
        print(chimera_script, file=fh)

    # Run script
    os.system(f'{CHIMERA} --silent --nogui cmd:{tmp_script}')
    os.remove(tmp_script)

    return output_file


def get_pdb_ligands(pdb_code):
    """
    Get the ligands present in the PDB from GPCRdb.
    """
    with open(GPCRDB_PDB_JSON, 'r') as fh:
        pdbs_list = json.load(fh)

    ligands_resname = []
    for pdb in pdbs_list:
        if pdb['pdb_code'] == pdb_code:
            for ligand in pdb['ligands']:
                if ligand['function'] in ['Inverse agonist', 'Agonist', 'Antagonist']:
                    try:
                        ligands_resname.append(ligand['PDB'])
                    except KeyError:
                        continue
            return ligands_resname
    print(f'[WARNING] PDB not found: {pdb_code}')
    return ligands_resname


def main():
    os.makedirs(os.path.join(OUTDIR, 'aligned_pdbs'), exist_ok=True)
    os.makedirs(acfg["paths"]["cache_dir"], exist_ok=True)
    for uniprotid in get_every_uniprotid():
        uniprot_name = uniprot_id2uniprot_name(uniprotid)
        gpcr_family = get_gpcr_family(uniprot_name)
        if gpcr_family != 'A':
            continue
        pdb_codes = get_pdb_codes_from_gpcrdb(uniprot_name)
        if not pdb_codes:
            continue

        for pdb_codes in pdb_codes:
            pdb_code, state, chain = pdb_codes

            aligned_output = os.path.join(OUTDIR, 'aligned_pdbs', f'{pdb_code}_aligned.pdb')
            # Skip if already aligned
            if os.path.isfile(aligned_output):
                continue

            pdb_file = download_pdb(pdb_code, PDBS_DIR)
            print(f'{uniprotid} - {pdb_code} - {state} - {chain} - {pdb_file}')

            ligands_resname = get_pdb_ligands(pdb_code)
            if ligands_resname == []:
                continue

            align_with_chimera(REF_GPCR, pdb_file, ligands_resname, aligned_output)


if __name__ == "__main__":
    main()
