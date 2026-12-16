"""Import the Go2_Wind OBJ_parts export with the 500 mm gas probe spacing."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


ASSETS = Path(__file__).resolve().parents[1] / "src/go2_mujoco_description/payload/assets"
# Lateral coordinate of each mounting plate centre in the CAD assembly (m).
SEATS = {"Gas_Left": .0805, "Gas_Right": -.0805, "Wind_Sensor": 0.}


def read_colors(source):
    colors = {}
    for name in SEATS:
        for line in (source / f"{name}.mtl").read_text().splitlines():
            if line.startswith("newmtl "):
                material = line.split()[1]
            elif line.startswith("Kd "):
                colors[material] = list(map(float, line.split()[1:]))
    return colors


def convert(source, output, name, seat_y, colors):
    # MuJoCo only imports the first OBJ object. Keep all triangles in a single
    # mesh, encoding each face's diffuse material as a palette coordinate.
    texcoords = {color: i for i, color in enumerate(colors, start=1)}
    with (source / f"{name}.obj").open() as obj, (output / f"{name}.obj").open("w") as out:
        out.write(f"# {name} | mounting plate bottom centre | metres, X forward, Y left, Z up\n")
        for i in texcoords.values():
            out.write(f"vt {(i - .5) / len(colors):.9f} 0.5\n")
        for line in obj:
            if line.startswith(("v ", "vn ")):
                kind, x, y, z = line.split()
                forward, left, up = float(z), float(x), float(y)
                if kind == "v":
                    forward += .186031
                    left -= seat_y
                    up -= .4367802143
                out.write(f"{kind} {forward:.10f} {left:.10f} {up:.10f}\n")
            elif line.startswith("usemtl "):
                index = texcoords[line.split()[1]]
            elif line.startswith("f "):
                if line.count("//") != 3:
                    raise ValueError(f"Expected triangulated v//vn faces in {name}.obj")
                out.write(line.replace("//", f"/{index}/"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original OBJ_parts directory with OBJ and MTL files")
    source = parser.parse_args().source.resolve()
    if source == ASSETS:
        parser.error("Use the original CAD export as input, not the installed meshes")
    colors = read_colors(source)
    rgb = np.array(list(colors.values()))
    srgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)
    swatches = np.rint(255 * srgb[:, ::-1]).astype(np.uint8)
    palette = np.tile(np.repeat(swatches, 32, axis=0), (32, 1, 1))
    # Process the entire export before replacing any working assets.
    with TemporaryDirectory(dir=ASSETS) as staging:
        output = Path(staging)
        for name, seat_y in SEATS.items():
            convert(source, output, name, seat_y, colors)
        if not cv2.imwrite(str(output / "sensor_palette.png"), palette):
            raise OSError("Could not write sensor_palette.png")
        for asset in output.iterdir():
            asset.replace(ASSETS / asset.name)


if __name__ == "__main__":
    main()
