"""Private, single-job initialization for the strict OpenDDE 2.0 consumer."""

import hashlib
import io
import pickle
import threading
from contextlib import ExitStack, contextmanager
from collections.abc import Mapping
from pathlib import Path



def pinned(module, digest):
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == digest


@contextmanager
def linear_init(strict):
    from .adapter import replace
    import torch
    from opendde.model.modules import primitives
    from opendde.model.triangular import layers
    from runner import inference

    classes = (primitives.Linear, layers.OpenfoldLinear)
    reset = torch.nn.Linear.reset_parameters
    owner = threading.current_thread()
    if not (
        strict
        and owner is threading.main_thread()
        and pinned(
            inference,
            "5f61b47ac2da035607bcdc0aba415aab3d45e15a154b26edf9f7f6f17f017492",
        )
        and pinned(
            layers, "c95ca89a3afdebd4ff85d14dc440c23ecc3803bb57810149d59444a012b68899"
        )
        and pinned(
            primitives,
            "0b8da2e65f78389f57cd818a7deb5474fe64816822434d929a01798cb179bd63",
        )
        and all(
            "reset_parameters" not in vars(cls) and cls.reset_parameters is reset
            for cls in classes
        )
    ):
        yield
        return
    count = 0

    def init(layer):
        nonlocal count
        if (
            type(layer) in classes
            and layers._SKIP_TRUNC_NORMAL_INIT is True
            and threading.current_thread() is owner
        ):
            count += 1
            return
        return reset(layer)

    with ExitStack() as scope:
        for cls in classes:
            scope.enter_context(replace(cls, "reset_parameters", init))
        yield
    print(f"portable strict load skipped {count} redundant initializations", flush=True)


# Byte spans and digests of standard residue blocks in the public CCD release.
# No coordinates, features or jobs are stored here.
SPANS = {
    "ALA": [
        179918223,
        6071,
        "6d32b34d4f7b3ddf0cd3dff3f98ddaf7649bc5303ff9a8bd95ba62283f47a1ca",
    ],
    "ARG": [
        182045843,
        7937,
        "191c437cfa501e0a87d275ca3d39974a1a9c8dc704df61bfc442a4c314e196ac",
    ],
    "ASN": [
        182409480,
        6806,
        "81491bbdb49f96e2945192c07510324d206298d3479029b76defba2ed6ab2dc7",
    ],
    "ASP": [
        182424649,
        6574,
        "82c4a2d0b5eda0a32c36f106f0bb00edbc5bc51172db414fdc494025b7b8c858",
    ],
    "CYS": [
        209759467,
        6155,
        "b28c79381f9f41fe57a9e97468fc8101d5fd1064272a22da1eed6d05d27a24cc",
    ],
    "GLN": [
        255030539,
        7124,
        "b542ea5c013fbe0c7acee8e3f42d5dc4e392bd16c0aa545edbf6cb3c335ca30f",
    ],
    "GLU": [
        255084100,
        7120,
        "99fa19054d31b07e7101b33ad9cc847cc6a209da60de279aed5e6a9236bb6da4",
    ],
    "GLY": [
        255108410,
        5615,
        "c49458946b0ebc057db6ad0a4e1557a1caaed4c80a203accd458efddccbf92ff",
    ],
    "HIS": [
        266533529,
        6467,
        "89355e09d9c622dd514738e559d7a75ab0a1659df9a179978e88e1a44704a46f",
    ],
    "ILE": [
        279192297,
        6487,
        "8166adcc6acb4661f4a167b0a4295879612dfad3f1a6b6f1b7bd0589c5bded93",
    ],
    "LEU": [
        313921841,
        7251,
        "fc56e022bc8baa25dc6e543b2c46664e365779aa1dda9831576fdf10b30ab84b",
    ],
    "LYS": [
        320970169,
        7549,
        "318a0f6fa8f98682b35e1793517d5b683b9045c1e6174bc564b7d43e07e4c07c",
    ],
    "MET": [
        326368714,
        6961,
        "a89adea8738d069b0a7bb0c3efc26b362dcc624ef9abd3b3f4bfaedd785f3afd",
    ],
    "PHE": [
        364164252,
        7335,
        "002c626d24aec78fd622459d4f4470c682c7c3f9f97d32414fec4313d780496e",
    ],
    "PRO": [
        367796719,
        6591,
        "08674e4d60bc40ad5702b8de6e5e4abb66c2bbb603832c021c31194f4b4e593c",
    ],
    "SER": [
        400410812,
        6234,
        "46db0296a07732854d2c3ca67ed0f74f4c82ddc5698d0e59f433039a5d7c88a0",
    ],
    "THR": [
        413812168,
        5884,
        "feb75dfac5bfcc7045de7a75a31575f3bf3e5b411716a06e92712924759dd554",
    ],
    "TRP": [
        417207085,
        7190,
        "4cea7e281ee404f3e72fc20d3ba98064373cdd9309a7f5c75479a04c4b6e36d6",
    ],
    "TYR": [
        419626891,
        7493,
        "fa0ef32f9d623e087a527b0a146c0494a5a656037c6448d956072dd2406fa554",
    ],
    "VAL": [
        436251649,
        6068,
        "9c3c807970c817b1e1a4b43164db91a5bf1e7bf438b3269c5649f6ce84d4c0ed",
    ],
}


class Deferred:
    __slots__ = ("args", "state")

    def __init__(self, *args):
        self.args = args

    def __setstate__(self, state):
        self.state = state


class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("rdkit.Chem.rdchem", "Mol"):
            return Deferred
        if (module, name) not in {
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
        }:
            raise pickle.UnpicklingError("unexpected CCD type")
        return super().find_class(module, name)


def standard(ccd):
    cif, mol = map(Path, ccd.get_ccd_cache_paths())
    if not (
        cif.is_file()
        and mol.is_file()
        and cif.stat().st_size == 490777362
        and mol.stat().st_size == 142498117
    ):
        return None
    chunks = []
    with cif.open("rb") as f:
        for key, (offset, size, digest) in SPANS.items():
            f.seek(offset)
            block = f.read(size)
            if (
                not block.startswith(f"data_{key}\n".encode())
                or hashlib.sha256(block).hexdigest() != digest
            ):
                return None
            chunks.append(block)
    raw = mol.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35"
    ):
        return None
    records = Reader(io.BytesIO(raw)).load()
    if len(records) != 48965:
        raise ValueError("unexpected molecule count")
    keep = {}
    for k in SPANS:
        item = records[k]
        molecule = ccd.Chem.Mol(*item.args)
        molecule.__setstate__(item.state)
        keep[k] = molecule
    blocks = ccd.pdbx.CIFFile.read(io.StringIO(b"".join(chunks).decode("ascii")))
    if set(blocks) != set(keep):
        raise ValueError("unexpected standard CCD keys")
    return keep, blocks


class _LazyMap(Mapping):
    def __iter__(self):
        return iter(self.records)

    def __len__(self):
        return len(self.records)

    def __contains__(self, code):
        return code in self.records


class _Blocks(_LazyMap):
    """Parse CIF blocks on first access and retain the full set of keys."""

    def __init__(self, raw, reader):
        self.records = {}
        self.raw = raw
        self.reader = reader
        start = 0
        while start < len(raw):
            end = raw.find(b"\ndata_", start) + 1 or len(raw)
            code = raw[start + 5:raw.index(b"\n", start)].decode("ascii")
            self.records[code] = (start, end)
            start = end

    def __getitem__(self, code):
        block = self.records[code]
        if isinstance(block, tuple):
            start, end = block
            text = self.raw[start:end].decode("utf-8")
            block = self.reader(io.StringIO(text))[code]
            self.records[code] = block
        return block


class _Molecules(_LazyMap):
    def __init__(self, records, constructor):
        self.records = records
        self.constructor = constructor

    def __getitem__(self, code):
        item = self.records[code]
        if isinstance(item, Deferred):
            mol = self.constructor(*item.args)
            mol.__setstate__(item.state)
            self.records[code] = mol
            return mol
        return item


def read_assets(cif, mol):
    """Read only the two immutable, digest-checked public assets."""
    if not (cif.is_file() and mol.is_file() and cif.stat().st_size == 490777362
            and mol.stat().st_size == 142498117):
        return None
    raw = cif.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5":
        return None
    data = mol.read_bytes()
    if hashlib.sha256(data).hexdigest() != "d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35":
        return None
    # Indexing the CIF requires no imports or chemistry state. Keep the
    # reader unbound until stock has selected the same authenticated paths.
    return _Blocks(raw, None), data


def prefetch_assets(root):
    if not root:
        return {}
    common = Path(root) / "common"
    paths = common / "components.cif", common / "components.cif.rdkit_mol.pkl"
    try:
        return {paths: read_assets(*paths)}
    except OSError:
        return {}


def molecular_catalog(ccd, pending=None):
    """Use the authenticated bytes only if stock selected the same paths."""
    paths = tuple(map(Path, ccd.get_ccd_cache_paths()))
    if pending and paths in pending:
        assets = pending.pop(paths)
    else:
        assets = read_assets(*paths)
    if assets is None:
        return None
    blocks, data = assets
    blocks.reader = ccd.pdbx.CIFFile.read
    records = Reader(io.BytesIO(data)).load()
    if len(blocks) != 48965 or len(records) != 48965:
        return None
    return _Molecules(records, ccd.Chem.Mol), blocks


def chemistry():
    return catalog_scope(standard)


@contextmanager
def catalog_scope(loader):
    from .adapter import replace
    from opendde.data import utils
    from opendde.data.core import ccd

    load = ccd.biotite_load_ccd_cif
    if (
        not pinned(
            ccd, "776dd3b331af03d9fcbc7e89a3b3395f567cdf7ebb7e29cdd8eaf3bc836003dc"
        )
        or utils.biotite_load_ccd_cif is not load
        or ccd._ccd_rdkit_mols
        or load.cache_info().currsize
    ):
        yield
        return
    items = loader(ccd)
    if not items:
        yield
        return
    molecules, blocks = items

    def read():
        return blocks

    with ExitStack() as scope:
        scope.enter_context(replace(ccd, "_ccd_rdkit_mols", molecules))
        scope.enter_context(replace(ccd, "biotite_load_ccd_cif", read))
        scope.enter_context(replace(utils, "biotite_load_ccd_cif", read))
        for attr in (
            "get_component_atom_array",
            "get_one_letter_code",
            "get_mol_type",
            "get_ccd_ref_info",
        ):
            scope.callback(getattr(ccd, attr).cache_clear)
        print("portable CCD catalog", len(molecules), flush=True)
        yield
