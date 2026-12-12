"""
Prints a value of the clustering generation configuration, so it can be used
from shell scripts (see single.sh).

The key is a dotted path in the merged configuration, for example:
    python get_config_value.py software.chimera
    python get_config_value.py analysis.paths.outdir_descriptors
    python get_config_value.py analysis.descriptors.isovalue
"""


import sys

from alphagpcr.common.utils import load_root_config, load_analysis_config


def main():
    cfg = load_root_config()
    cfg = load_analysis_config(cfg, cfg["configs"]["clustering_generation"])

    value = cfg
    for part in sys.argv[1].split("."):
        value = value[part]
    print(value)


if __name__ == "__main__":
    main()
