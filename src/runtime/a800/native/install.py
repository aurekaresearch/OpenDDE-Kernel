"""Install the built directory into a new location. No compilation or network access."""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import shutil
import tempfile

from runtime.cli import verify
from runtime.request import require


def install(source: Path, dest: Path, expected=None):
    source=source.resolve(strict=True)
    dest=dest.resolve()
    require(not dest.exists() and not dest.is_relative_to(source),"use a new, separate directory")
    identity=verify(source)
    require(not expected or identity==expected,"unexpected runtime manifest")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        stage=Path(scratch)/"runtime"
        stage.mkdir()
        import json
        spec=json.loads((source/"manifest.json").read_bytes())
        files=list(spec["launcher"])+list(spec["binaries"])+["assets/"+x for x in spec["assets"]]+["manifest.json"]
        for name in files:
            (stage/name).parent.mkdir(exist_ok=True)
            shutil.copy2(source/name,stage/name)
        require(verify(stage)==identity,"installation identity changed")
        os.rename(stage,dest)
    print(identity)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--manifest-sha256")
    args=p.parse_args()
    install(Path(__file__).resolve().parent,args.dest,args.manifest_sha256)
