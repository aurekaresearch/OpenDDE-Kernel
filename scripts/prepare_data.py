"""Download the common OpenDDE assets; never download or replace model weights."""
import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

BASE_URL = "https://huggingface.co/aurekaresearch/OpenDDE/resolve/eddd563ce96571f784012edd8f045181c8f8627d/common"
FILES = ("components.cif", "components.cif.rdkit_mol.pkl",
         "release_date_cache.json", "obsolete_to_successor.json")
EXPECTED_SHA256 = {
    "components.cif": "bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5",
    "components.cif.rdkit_mol.pkl": "d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35",
    "release_date_cache.json": "8b1ef12ddc01a0d5eb2d388c77ded91aa906eebce7440726c57b6f8d1a3ec142",
    "obsolete_to_successor.json": "2bc08348d0efba438c109bb27be6fa25b611d371c60b8a8da3de387a4a0698ad",
}


def verify_asset(path, expected):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    if digest.hexdigest()!=expected:
        raise OSError('Asset checksum mismatch: '+str(path)+
                      '. Existing files are not replaced; use a new --root or inspect the file.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path(os.environ.get("OPENDDE_ROOT_DIR", str(Path.home()/".cache/opendde"))))
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    common = root / "common"
    common.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        target = common / filename
        if target.is_file() and target.stat().st_size:
            verify_asset(target, EXPECTED_SHA256[filename])
            print("Using existing " + str(target), flush=True)
            continue
        temporary = target.with_name(target.name + ".part")
        print("Downloading " + filename + " (common assets can be large)...", flush=True)
        with urllib.request.urlopen(BASE_URL + "/" + filename, timeout=120) as response:
            expected = response.headers.get("Content-Length")
            count = 0
            with temporary.open("wb") as stream:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    stream.write(block)
                    count += len(block)
            if not count or (expected is not None and count != int(expected)):
                raise OSError("Incomplete asset download: " + filename + ". Rerun to retry.")
        verify_asset(temporary, EXPECTED_SHA256[filename])
        temporary.replace(target)
    print("Common assets ready. Set:\n  export OPENDDE_ROOT_DIR=" + str(root))
    print("Supply your compatible v2 checkpoint with --load_checkpoint_path. Model weights and search databases were not downloaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
