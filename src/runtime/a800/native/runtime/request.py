"""OpenDDE v2 single-job adapter. No model imports or CUDA initialization."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
import re


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_opendde() -> str:
    """Validate the consumer only on paths that use the OpenDDE Python package."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version("opendde")
    except PackageNotFoundError as exc:
        raise ValueError("Install opendde>=2.0.0,<3 to use this prediction path") from exc

    from packaging.specifiers import SpecifierSet
    from packaging.version import InvalidVersion, Version

    try:
        compatible = SpecifierSet(">=2.0.0,<3").contains(Version(installed), prereleases=False)
    except InvalidVersion:
        compatible = False
    require(compatible, f"OpenDDE >=2.0.0,<3 required, found {installed}")
    return installed


def unique(items):
    obj = dict(items)
    require(len(items) == len(obj), "duplicate JSON key")
    return obj


def resolve(root, value):
    require(isinstance(value, str) and value, "MSA path required")
    path = Path(value.removeprefix("/sharedata/"))
    require(".." not in path.parts, "parent traversal")
    resolved = (root / path).resolve(strict=True)
    require(resolved.is_relative_to(root) and resolved.is_file(), "file outside input root")
    return resolved


def msa_digest(path, sequence):
    # Validate the query on the same descriptor as the digest. Do not
    # reinterpret insertions, gaps or labels in later homologous rows.
    expected = sequence.encode("ascii")
    with path.open("rb") as stream:
        header = False
        consumed = 0
        for raw in stream:
            line = raw.strip()
            if not line or line.startswith(b"#"):
                continue
            if line.startswith(b">"):
                if header:
                    break
                header = True
                continue
            require(header and expected.startswith(line, consumed), "A3M query mismatch")
            consumed += len(line)
        require(header and consumed == len(expected), "missing or incomplete A3M query")
        stream.seek(0)
        h = hashlib.sha256()
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def seeds_for(job, override):
    values = override.split(",") if override is not None else job.get("modelSeeds", [101, 102])
    require(isinstance(values, list) and len(values) == 2,
            "expected two seeds; to select a pair pass --seeds 101,102")
    require(all(re.fullmatch("[0-9]{1,10}", str(v)) for v in values), "invalid seed")
    pair = tuple(int(v) for v in values)
    require(max(pair) < 2**32 and pair[0] != pair[1], "need two distinct uint32 seeds")
    return pair


@dataclasses.dataclass(frozen=True)
class Request:
    root: Path
    job: Path
    name: str
    seeds: tuple
    hashes: tuple
    stock: dict
    n: int

    @property
    def seed_text(self):
        return ",".join(map(str, self.seeds))

    @classmethod
    def read(cls, job, root=None, seeds=None):
        job = job.resolve(strict=True)
        root = root.resolve(strict=True) if root else job.parent
        require(job.is_relative_to(root) and job.is_file() and job.stat().st_size <= 1 << 20,
                "expected a JSON job under the input root (at most 1 MiB)")
        raw = job.read_bytes()
        docs = json.loads(raw, object_pairs_hook=unique)
        require(isinstance(docs,list) and len(docs)==1 and isinstance(docs[0],dict), "one job per JSON")
        spec = docs[0]
        name = spec.get("name")
        require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name),
                "use a safe job name with letters, digits, underscore or hyphen")
        require(not spec.keys()-{"name","assembly_id","modelSeeds","sequences"}, "unknown job fields")
        seeds = seeds_for(spec, seeds)
        chains = spec.get("sequences")
        require(isinstance(chains,list) and chains, "missing sequences")
        paired, unpaired = [], []
        total = 0
        for item in chains:
            require(isinstance(item,dict) and set(item)=={"proteinChain"}, "expect protein chains")
            protein = item["proteinChain"]
            require(isinstance(protein,dict) and not protein.keys()-{
                "id","sequence","count","pairedMsaPath","unpairedMsaPath","templatesPath","modifications"},
                "unsupported protein inputs")
            # Fixed no-template protocol. Do not read an unused template asset.
            if "templatesPath" in protein:
                require(isinstance(protein.pop("templatesPath"),str),"invalid template path metadata")
            if "modifications" in protein:
                require(isinstance(protein["modifications"],list),"invalid modifications")
            seq, count = protein.get("sequence"), protein.get("count")
            require(isinstance(seq,str) and re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+",seq),
                    "expect a standard protein sequence")
            require(type(count) is int and count >= 1, "invalid copy count")
            total += len(seq)*count
            for key, hashes in (("pairedMsaPath",paired), ("unpairedMsaPath",unpaired)):
                path = resolve(root, protein.get(key))
                hashes.append(msa_digest(path, seq))
                protein[key] = str(path)
        return cls(root,job,name,seeds,(hashlib.sha256(raw).hexdigest(),
                   ":".join(paired),":".join(unpaired)),spec,total)

    def command(self, runtime, checkpoint, uuid, predictions, mode):
        return list(map(str, [runtime/"entry",checkpoint,self.root,self.job.relative_to(self.root),
                    *self.hashes,runtime/"assets/residues.bin",mode,runtime/"assets",
                    uuid,predictions,self.name,self.seed_text]))

    def outputs(self):
        return {f"{self.name}/seed_{seed}/predictions/{self.name}{suffix}_sample_{slot}.{ext}"
                for seed in self.seeds for slot in range(5)
                for suffix,ext in (("","cif"),("_summary_confidence","json"),("_full_data","json"))}
