import argparse
import os
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export OpenFOAM cell-center wind data to CSV files for GADEN."
    )
    parser.add_argument("foam_file", help="Path to the .foam case file")
    parser.add_argument(
        "output_prefix",
        help="Full output prefix, without the _i.csv suffix. Example: /path/to/wind_at_cell_centers",
    )
    parser.add_argument(
        "-d",
        "--decomposed",
        action="store_true",
        help="Open the case as a decomposed case",
    )
    return parser.parse_args()


args = parse_args()
foam_path = args.foam_file
output_prefix = Path(args.output_prefix)

# This script is intentionally named `paraview.py`, which would shadow the
# ParaView Python package on import. Remove this script directory from sys.path
# before importing `paraview.simple`.
script_dir = Path(__file__).resolve().parent
cleaned_sys_path = []
for entry in sys.path:
    resolved_entry = Path(entry or os.getcwd()).resolve()
    if resolved_entry != script_dir:
        cleaned_sys_path.append(entry)
sys.path = cleaned_sys_path

from paraview.simple import *

# create a new 'OpenFOAMReader'
foamReader = OpenFOAMReader(FileName=foam_path)

if args.decomposed:
    foamReader.CaseType = "Decomposed Case"

foamReader.UpdatePipeline()
foamReader.UpdatePipelineInformation()

# Export only the internal mesh and velocity field.
foamReader.MeshRegions = ["internalMesh"]
foamReader.CellArrays = ["U"]
foamReader.UpdatePipeline()

# create a new 'Cell Centers'
cellCenters1 = CellCenters(Input=foamReader)

# Keep cell centers as points so the CSV includes Points:0/1/2.
cellCenters1.VertexCells = 1
cellCenters1.UpdatePipeline()

os.makedirs(output_prefix.parent, exist_ok=True)

SaveData(
    str(output_prefix) + ".csv",
    proxy=cellCenters1,
    WriteAllTimeSteps=1,
)
