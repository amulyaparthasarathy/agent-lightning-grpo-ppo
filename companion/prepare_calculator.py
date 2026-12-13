"""Build the public calculator panels from the original Calc-X release ZIP."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

# Original archive member hashes from the December Modal input manifest.
MEMBERS = {
    "train.parquet": "d3cfeb2b869e76500f5734c4a7d3ded97ac14299a6636d30d0d461574bf10c16",
    "test.parquet": "7bad3039690001c01d73c79a585e07ea3ef98c1698e667540e9a419eb81caf86",
}


def prepare(archive, out):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        for name, checksum in MEMBERS.items():
            (item,) = [entry for entry in z.infolist() if Path(entry.filename).name == name]
            if item.file_size > 2 * 1024**3:
                raise ValueError("Unexpected release member size")
            with z.open(item) as src, (out / name).open("xb") as dest:
                shutil.copyfileobj(src, dest)
            with (out / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
                    raise ValueError(f"Release member differs: {name}")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "experiment.prepare_data",
            "--train-parquet",
            str(out / "train.parquet"),
            "--eval-parquet",
            str(out / "test.parquet"),
            "--out",
            str(out / "data"),
            "--seed",
            "329",
        ],
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    prepare(a.archive, a.out)
