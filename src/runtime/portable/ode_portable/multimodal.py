"""Full-modality (protein, RNA, DNA, ligand, PTM) hybrid native inference runtime.

Eligible single jobs run from input through output in C++. Other jobs use stock OpenDDE 2.x InferenceFeaturizer for chemistry/CCD/RDKit/nucleic-acid
feature construction, execute the compiled C++/CUDA native engine extensions
(mm_small.so, mm_medium.so, mm_large.so via Python-ABI-independent TORCH_LIBRARY)
inside an isolated single-GPU child process with resident weights, and return
raw prediction tensors to stock OpenDDE 2.x finish_predictions + DataDumper.
"""
from __future__ import annotations

import dataclasses
from contextlib import contextmanager
import gc
import hashlib
import json
import math
import os
import platform
import re
import shlex
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from a800.native.runtime import device as cuda_device
from a800.native.runtime.cli import CHECKPOINT
from a800.native.runtime.request import msa_digest, require, require_opendde, sha, unique

MM_EXTENSIONS = ("mm_small.so", "mm_medium.so", "mm_large.so")

ALLOWED_JOB_KEYS = frozenset({
    "name", "assembly_id", "modelSeeds", "sequences", "covalent_bonds",
})
ALLOWED_ENTITY_KEYS = frozenset({
    "proteinChain", "rnaSequence", "dnaSequence", "ligand", "ion",
})
ALLOWED_PROTEIN_KEYS = frozenset({
    "id", "sequence", "count", "pairedMsaPath", "unpairedMsaPath",
    "templatesPath", "modifications",
})

EXPECTED_NATIVE_KEYS = frozenset({
    "token_index", "residue_index", "asym_id", "entity_id", "sym_id", "has_frame",
    "frame_atom_index", "restype", "token_bonds", "bond_mask",
    "ref_pos", "ref_element", "ref_atom_name_chars",
    "ref_space_uid", "ref_mask", "ref_charge", "atom_to_token_idx", "atom_to_tokatom_idx",
    "is_protein", "is_ligand", "is_dna", "is_rna", "modified_res_mask",
    "mol_id", "entity_mol_id", "mol_atom_index",
    "pae_rep_atom_mask", "plddt_m_rep_atom_mask", "distogram_rep_atom_mask",
    "resolution",
    "structural_token_index", "residue_token_group_id", "parent_residue_idx",
    "subtoken_role", "subtoken_role_id", "twin_token_idx", "structural_has_frame",
    "prev_parent_residue_idx", "next_parent_residue_idx", "structural_is_polymer",
    "structural_polymer_type", "structural_seq_pos",
    "atom_to_structural_token_idx", "atom_to_structural_tokatom_idx",
    "structural_distogram_rep_atom_mask", "structural_pae_rep_atom_mask",
    "structural_frame_atom_index",
    "msa", "msa_mask", "deletion_matrix", "deletion_value", "has_deletion",
    "profile", "deletion_mean",
    "prot_unpaired_num_alignments", "prot_unpair_num_alignments",
    "prot_paired_num_alignments", "prot_pair_num_alignments",
    "rna_unpaired_num_alignments", "rna_unpair_num_alignments",
    "rna_paired_num_alignments", "rna_pair_num_alignments",
    "template_restype", "template_aatype", "template_visibility_id", "template_token_mask",
    "template_all_atom_mask", "template_all_atom_positions",
    "template_atom_mask", "template_atom_positions",
    "template_pseudo_beta_mask", "template_backbone_frame_mask",
    "template_distogram", "template_unit_vector",
    "inference_seed",
    "d_lm", "v_lm", "pad_info.mask_trunked",
})

# Heavy quadratic / MSA / template / one-hot tensors never read by finish_predictions.
_POSTPROCESS_SKIP_KEYS = frozenset({
    "bond_mask", "token_bonds",
    "msa", "msa_mask", "deletion_matrix", "deletion_value", "has_deletion",
    "d_lm", "v_lm", "pad_info",
    "template_restype", "template_aatype", "template_visibility_id", "template_token_mask",
    "template_all_atom_mask", "template_all_atom_positions",
    "template_atom_mask", "template_atom_positions",
    "template_pseudo_beta_mask", "template_backbone_frame_mask",
    "template_distogram", "template_unit_vector",
    "ref_element", "ref_atom_name_chars",
})


@dataclasses.dataclass(frozen=True)
class MultimodalRequest:
    root: Path
    job: Path
    jobs: list[dict[str, Any]]
    job_seeds: tuple[tuple[int, ...], ...]
    seeds: tuple[int, ...] | None
    job_sha256: str
    input_hashes: dict[str, str]

    @property
    def planned_jobs(self) -> list[dict[str, Any]]:
        return [
            {"name": spec["name"], "seeds": list(seeds)}
            for spec, seeds in zip(self.jobs, self.job_seeds)
        ]


def parse_seeds(spec: dict[str, Any], override: str | None) -> tuple[int, ...]:
    raw = override.split(",") if override is not None else spec.get("modelSeeds", [101, 102])
    require(isinstance(raw, list) and len(raw) >= 1, "expected at least one seed")
    require(all(re.fullmatch(r"[0-9]{1,10}", str(v).strip()) for v in raw), "invalid seed")
    seeds = tuple(int(str(v).strip()) for v in raw)
    require(max(seeds) < 2**32 and len(seeds) == len(set(seeds)), "need distinct uint32 seeds")
    return seeds


def _validate_safe_name(name: Any) -> str:
    require(
        isinstance(name, str)
        and bool(re.fullmatch(r"[A-Za-z0-9._-]{1,128}", name))
        and name not in (".", "..")
        and ".." not in name,
        f"unsafe or invalid job name: {name!r}",
    )
    return name


def _check_inline_query(alignment: str, sequence: str) -> None:
    rows = [line.strip() for line in alignment.splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    require(bool(rows) and rows[0].startswith(">"), "missing RNA A3M header")
    end = next((i for i in range(1, len(rows)) if rows[i].startswith(">")), len(rows))
    require("".join(rows[1:end]) == sequence, "RNA A3M query mismatch")


def _has_rna_msa(job: dict[str, Any]) -> bool:
    return any(body.get("unpairedMsaPath") or body.get("unpairedMsa")
               for item in job["sequences"] if (body := item.get("rnaSequence")))


def _resolve_asset_path(raw_path: str, base_root: Path) -> Path:
    require(isinstance(raw_path, str) and bool(raw_path.strip()), "invalid asset path")
    p = Path(raw_path)
    require(".." not in p.parts, f"parent traversal not allowed: {raw_path!r}")
    # Mirror standalone Request.read `/sharedata/` mapping under base_root first
    # so standalone and multimodal select the identical file when both exist.
    mapped = Path(raw_path.removeprefix("/sharedata/"))
    if not mapped.is_absolute():
        cand = base_root / mapped
        if cand.exists():
            resolved = cand.resolve(strict=True)
            require(resolved.is_relative_to(base_root) and resolved.is_file(),
                    f"asset outside input root: {raw_path!r}")
            return resolved
    if p.is_absolute():
        resolved = p.resolve(strict=True)
        require(resolved.is_file(), f"expected regular file: {raw_path!r}")
        return resolved
    return (base_root / p).resolve(strict=True)


def _is_standalone_job(spec: dict[str, Any], seeds: tuple[int, ...], was_single_dict: bool) -> bool:
    if was_single_dict or len(seeds) != 2:
        return False
    name = spec.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name):
        return False
    if set(spec.keys()) - {"name", "assembly_id", "modelSeeds", "sequences"}:
        return False
    seqs = spec.get("sequences")
    if not isinstance(seqs, list) or not seqs:
        return False
    for item in seqs:
        if not isinstance(item, dict) or set(item.keys()) != {"proteinChain"}:
            return False
        prot = item["proteinChain"]
        if not isinstance(prot, dict):
            return False
        # Standalone C++ inspect.inc rejects the "modifications" key even when empty.
        if "modifications" in prot:
            return False
        if set(prot.keys()) - ALLOWED_PROTEIN_KEYS:
            return False
        seq = prot.get("sequence")
        count = prot.get("count")
        if not (isinstance(seq, str) and len(seq) >= 1 and re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", seq)):
            return False
        if type(count) is not int or count < 1:
            return False
        if not (isinstance(prot.get("pairedMsaPath"), str) and prot["pairedMsaPath"] and
                isinstance(prot.get("unpairedMsaPath"), str) and prot["unpairedMsaPath"]):
            return False
    return True


def classify_input(
    job_path: Path,
    root: Path | None = None,
    seeds_override: str | None = None,
) -> tuple[str, MultimodalRequest | None]:
    """Parse JSON strictly once and classify explicitly as 'standalone' or 'multimodal'.

    Duplicate JSON keys, duplicate job names, unsupported constraint/guidance fields,
    parent-directory traversal, and mismatched A3M queries are ALWAYS rejected and
    never silently bypassed across backends.
    """
    job = job_path.resolve(strict=True)
    base_root = root.resolve(strict=True) if root else job.parent
    require(job.is_file() and job.stat().st_size <= (4 << 20), "expected JSON input <= 4 MiB")
    raw = job.read_bytes()
    parsed = json.loads(raw, object_pairs_hook=unique)
    was_single_dict = isinstance(parsed, dict)
    docs = [parsed] if was_single_dict else parsed
    require(
        isinstance(docs, list) and len(docs) >= 1 and all(isinstance(d, dict) for d in docs),
        "expected non-empty JSON job list",
    )

    seen_names: set[str] = set()
    all_seeds: list[tuple[int, ...]] = []
    for spec in docs:
        name = _validate_safe_name(spec.get("name"))
        require(name not in seen_names, f"duplicate job name in input JSON: {name!r}")
        seen_names.add(name)
        extra_top = set(spec.keys()) - ALLOWED_JOB_KEYS
        require(not extra_top, f"unsupported job field(s) for native backend: {sorted(extra_top)}")
        seqs = spec.get("sequences")
        require(isinstance(seqs, list) and len(seqs) >= 1, "missing sequences")
        for item in seqs:
            require(isinstance(item, dict) and len(item) == 1, "each sequence entry must have one entity key")
            ekey = next(iter(item))
            require(ekey in ALLOWED_ENTITY_KEYS, f"unsupported sequence entity: {ekey!r}")
            body = item[ekey]
            require(isinstance(body, dict), f"invalid entity body for {ekey!r}")
            if ekey == "proteinChain":
                extra_p = set(body.keys()) - ALLOWED_PROTEIN_KEYS
                require(not extra_p, f"unsupported proteinChain field(s): {sorted(extra_p)}")
                seq = body.get("sequence")
                require(isinstance(seq, str) and len(seq) >= 1 and bool(re.fullmatch(r"[A-Za-z]+", seq)),
                        "invalid protein sequence")
                if "count" in body:
                    require(type(body["count"]) is int and body["count"] >= 1, "invalid protein count")
                if "modifications" in body:
                    require(isinstance(body["modifications"], list), "invalid protein modifications")
            elif ekey in ("rnaSequence", "dnaSequence"):
                seq = body.get("sequence")
                require(isinstance(seq, str) and len(seq) >= 1 and bool(re.fullmatch(r"[A-Za-z]+", seq)),
                        f"invalid {ekey} sequence")
                if "count" in body:
                    require(type(body["count"]) is int and body["count"] >= 1, f"invalid {ekey} count")
            elif ekey == "ligand":
                lig = body.get("ligand")
                require(isinstance(lig, str) and bool(lig.strip()), "invalid ligand value")
                if "count" in body:
                    require(type(body["count"]) is int and body["count"] >= 1, "invalid ligand count")
            elif ekey == "ion":
                ion_val = body.get("ion") if "ion" in body else body.get("ligand")
                require(isinstance(ion_val, str) and bool(ion_val.strip()), "invalid ion value")
                if "count" in body:
                    require(type(body["count"]) is int and body["count"] >= 1, "invalid ion count")
        all_seeds.append(parse_seeds(spec, seeds_override))

    if len(docs) == 1 and _is_standalone_job(docs[0], all_seeds[0], was_single_dict):
        return "standalone", None

    # Validate & normalize external MSA/ligand paths for multimodal jobs (including A3M query check).
    input_hashes: dict[str, str] = {}
    normalized_jobs: list[dict[str, Any]] = []
    for spec in docs:
        spec_copy = json.loads(json.dumps(spec))
        for item in spec_copy["sequences"]:
            ekey = next(iter(item))
            body = item[ekey]
            if ekey == "proteinChain":
                seq = body["sequence"]
                for mkey in ("pairedMsaPath", "unpairedMsaPath"):
                    val = body.get(mkey)
                    if val is None or val == "":
                        continue
                    resolved = _resolve_asset_path(val, base_root)
                    digest = msa_digest(resolved, seq)
                    body[mkey] = str(resolved)
                    input_hashes[str(resolved)] = digest
            elif ekey == "rnaSequence":
                # Stock reads only unpaired RNA alignments. Never silently discard
                # a supplied alignment, or let an inline value hide a file.
                require(not body.get("pairedMsaPath") and not body.get("pairedMsa"),
                        "paired RNA MSA is unsupported by OpenDDE 2.0")
                path = body.get("unpairedMsaPath")
                inline = body.get("unpairedMsa")
                if path is not None and path != "":
                    require(inline is None, "ambiguous RNA MSA sources")
                    resolved = _resolve_asset_path(path, base_root)
                    body["unpairedMsaPath"] = str(resolved)
                    input_hashes[str(resolved)] = msa_digest(resolved, body["sequence"])
                elif inline is not None:
                    require(isinstance(inline, str), "invalid inline RNA MSA")
                    if inline:
                        _check_inline_query(inline, body["sequence"])
            elif ekey == "ligand":
                lig = body["ligand"]
                if lig.startswith("FILE_"):
                    resolved = _resolve_asset_path(lig[5:], base_root)
                    body["ligand"] = "FILE_" + str(resolved)
                    input_hashes[str(resolved)] = sha(resolved)
        normalized_jobs.append(spec_copy)

    parsed_override = all_seeds[0] if seeds_override is not None else None
    mm_req = MultimodalRequest(
        root=base_root,
        job=job,
        jobs=normalized_jobs,
        job_seeds=tuple(all_seeds),
        seeds=parsed_override,
        job_sha256=hashlib.sha256(raw).hexdigest(),
        input_hashes=input_hashes,
    )
    return "multimodal", mm_req


def read_request(
    job_path: Path,
    root: Path | None = None,
    seeds_override: str | None = None,
) -> MultimodalRequest:
    """Parse and validate a JSON job file for multimodal execution."""
    kind, mm_req = classify_input(job_path, root, seeds_override)
    if mm_req is not None:
        return mm_req
    # Standalone-shaped job explicitly read as multimodal (e.g. unit tests)
    job = job_path.resolve(strict=True)
    base_root = root.resolve(strict=True) if root else job.parent
    raw = job.read_bytes()
    docs = json.loads(raw, object_pairs_hook=unique)
    seeds = parse_seeds(docs[0], seeds_override)
    return MultimodalRequest(
        root=base_root,
        job=job,
        jobs=docs,
        job_seeds=(seeds,),
        seeds=seeds if seeds_override is not None else None,
        job_sha256=hashlib.sha256(raw).hexdigest(),
        input_hashes={},
    )


def has_protein_modifications(stock_spec: dict[str, Any]) -> bool:
    for item in stock_spec.get("sequences") or ():
        prot = item.get("proteinChain") if isinstance(item, dict) else None
        if isinstance(prot, dict) and prot.get("modifications"):
            return True
    return False


def _elf_dynamic_needed(data: bytes) -> list[str]:
    shoff = struct.unpack_from("<Q", data, 40)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 58)
    if shentsize < 64 or not (0 < shstrndx < shnum) or shoff + shentsize * shnum > len(data):
        raise ValueError("corrupted ELF section table")
    hs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    st = hs[shstrndx]
    names = data[st[4]:st[4] + st[5]]
    deps: list[str] = []
    for h in hs:
        sec_name = names[h[0]:].split(b"\0", 1)[0].decode("ascii", errors="replace")
        if sec_name == ".dynamic":
            dynstr = hs[h[6]]
            strings = data[dynstr[4]:dynstr[4] + dynstr[5]]
            for off in range(h[4], h[4] + h[5], 16):
                tag, val = struct.unpack_from("<qQ", data, off)
                if tag == 1:
                    deps.append(strings[val:].split(b"\0", 1)[0].decode("ascii", errors="replace"))
    return deps


def available(base: Path, sm: int) -> Path | None:
    """Return validated native-<host>-sm<sm> directory if multimodal .so extensions are installed."""
    from .native_dispatch import choose

    host = platform.machine()
    em = {"aarch64": 183, "x86_64": 62}.get(host)
    if platform.system() != "Linux" or em is None or sm not in (80, 90, 100, 120):
        return None
    worker = choose(base, sm)
    if worker is None:
        return None
    base_dir = Path(base).resolve(strict=True)
    inventory = json.loads((base_dir / "inventory.json").read_bytes())
    root = worker.parent
    manifest = root / "manifest.json"
    spec = json.loads(manifest.read_bytes())
    assets = spec.get("assets")
    if not isinstance(assets, dict) or len(assets) != 73:
        raise ValueError(f"incomplete native assets table in {manifest}")
    assets_dir = root / "assets"
    if not assets_dir.is_dir() or assets_dir.is_symlink():
        raise ValueError(f"missing native assets directory: {assets_dir}")
    for key, digest in assets.items():
        ap = assets_dir / key
        if not ap.is_file() or ap.is_symlink() or ap.resolve(strict=True) != ap:
            raise ValueError(f"missing or symlinked native asset: {key}")
        rel = ap.relative_to(base_dir).as_posix()
        if inventory.get(rel) != digest:
            raise ValueError(f"native asset inventory mismatch: {rel}")
    mm_exts = spec.get("multimodal_extensions")
    if not isinstance(mm_exts, dict) or set(mm_exts.keys()) != set(MM_EXTENSIONS):
        return None
    for name in MM_EXTENSIONS:
        p = root / name
        if not p.is_file() or p.is_symlink() or p.resolve(strict=True) != p:
            raise ValueError(f"missing multimodal extension: {name}")
        data = p.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != mm_exts[name]:
            raise ValueError(f"multimodal extension hash mismatch: {name}")
        rel = p.relative_to(base_dir).as_posix()
        if inventory.get(rel) != digest:
            raise ValueError(f"multimodal extension inventory mismatch: {name}")
        if data[:6] != b"\x7fELF\x02\x01" or int.from_bytes(data[18:20], "little") != em:
            raise ValueError(f"multimodal extension ELF mismatch: {name}")
        deps = _elf_dynamic_needed(data)
        if any("libtorch_python" in d or "libpython" in d for d in deps):
            raise ValueError(f"multimodal extension unexpectedly binds CPython ABI: {name}")
    return root


def _candidate_family(n: int) -> str:
    if n <= 128:
        return "small"
    if n * n <= 524288:
        return "medium"
    return "large"


def _load_torch_library(native_dir: Path, family: str) -> None:
    import torch
    so_path = native_dir / f"mm_{family}.so"
    if not so_path.is_file():
        raise ImportError(f"missing multimodal extension {so_path}")
    torch.classes.load_library(str(so_path))


def _atom_windows(feat, torch):
    """Same 32-query, 128-key layout as adapter/shared/input.cpp::windows.

    Only coordinates and reference-space IDs participate. No assumptions
    about residue composition, chain count or the number of atoms per token.
    """
    pos, uid = feat.get("ref_pos"), feat.get("ref_space_uid")
    if (not torch.is_tensor(pos) or not torch.is_tensor(uid) or
            pos.device.type != "cpu" or uid.device.type != "cpu" or
            pos.dtype != torch.float32 or uid.dtype not in (torch.int32, torch.int64)
            or pos.ndim != 2 or pos.shape[1] != 3 or uid.shape != pos.shape[:1]
            or not len(pos)):
        from opendde.model.opendde import update_input_feature_dict
        update_input_feature_dict(feat)
        return

    count = len(pos)
    tail = -count % 32
    pad = torch.nn.functional.pad
    xyz = pad(pos, (0, 0, 48, 48 + tail))
    ids = pad(uid.int(), (48, 48 + tail))
    q = xyz[48:48 + count + tail].view(-1, 32, 1, 3)
    k = xyz.unfold(0, 128, 32).transpose(1, 2)
    feat["d_lm"] = q - k[:, None]
    query_ids = ids[48:48 + count + tail].view(-1, 32, 1)
    feat["v_lm"] = (query_ids == ids.unfold(0, 128, 32)[:, None]).unsqueeze(-1)
    valid = pad(torch.ones(count, dtype=torch.bool), (48, 48 + tail))
    queries = valid[48:48 + count + tail].view(-1, 32, 1)
    feat["pad_info"] = {"mask_trunked": queries & valid.unfold(0, 128, 32)[:, None]}


def _job_featurize(featurizer):
    """Share deterministic alignment assembly only within one verified input."""
    from types import FunctionType, MethodType, SimpleNamespace
    from copy import deepcopy
    from opendde.data.inference import featurizer as stock
    from opendde.data.msa import msa_featurizer as msa
    import inspect

    original = stock.InferenceFeaturizer.featurize
    if (type(featurizer) is not stock.InferenceFeaturizer or not featurizer.use_msa
            or "featurize" in vars(featurizer)
            or not isinstance(original, FunctionType) or original.__globals__ is not vars(stock)
            or original.__closure__ or "InferenceMSAFeaturizer" not in original.__code__.co_names
            or getattr(stock, "InferenceMSAFeaturizer", None) is not msa.InferenceMSAFeaturizer):
        return featurizer.featurize
    try:
        inspect.signature(original).bind(featurizer, None)
        inspect.signature(msa.InferenceMSAFeaturizer.make_msa_feature).bind(
            bioassembly=None, atom_array=None, msa_pair_as_unpair=False, use_rna_msa=False)
    except (AttributeError, TypeError, ValueError):
        return featurizer.featurize
    cached = None

    def assemble(*, bioassembly, atom_array, **options):
        nonlocal cached
        # These are all atom annotations consumed by the stock MSA assembler.
        signature = (json.dumps(bioassembly, sort_keys=True), options,
                     tuple((a.dtype.str, a.shape, a.tobytes()) for a in (
                         atom_array.asym_id_int, atom_array.chain_id,
                         atom_array.res_id, atom_array.centre_atom_mask)))
        if cached is not None and cached[0] == signature:
            result = cached[1]
            cached = None
            return result
        result = msa.InferenceMSAFeaturizer.make_msa_feature(
            bioassembly=bioassembly, atom_array=atom_array, **options)
        # Stock can mutate masked columns after assembly. Keep a private copy.
        if sum(getattr(x, "nbytes", 0) for x in result.values()) <= (128 << 20):
            cached = (signature, deepcopy(result))
        return result

    local = FunctionType(original.__code__, dict(vars(stock),
        InferenceMSAFeaturizer=SimpleNamespace(make_msa_feature=assemble)),
        original.__name__, original.__defaults__)
    local.__kwdefaults__ = original.__kwdefaults__
    return MethodType(local, featurizer)


def prepare_native_fields(raw_feat: dict[str, Any], seed: int):
    """Build exact 78-tensor contiguous CPU dict expected by mm_{small,medium,large}.NativeEngine."""
    import torch

    feat = dict(raw_feat)
    feat["inference_seed"] = torch.tensor(int(seed), dtype=torch.long)
    _atom_windows(feat, torch)

    # Reject any non-empty structured/nested features (e.g. constraint_feature, TFG) before native handoff.
    unsupported_structured: list[str] = []
    for k, v in feat.items():
        if k == "pad_info" or torch.is_tensor(v):
            continue
        if v is None:
            continue
        if isinstance(v, dict) and not any(sub is not None for sub in v.values()):
            continue
        unsupported_structured.append(k)
    require(
        not unsupported_structured,
        f"unsupported structured feature(s) in native multimodal backend: {sorted(unsupported_structured)}",
    )

    pad_info = feat.pop("pad_info")
    mask_trunked = pad_info["mask_trunked"]
    if mask_trunked.dim() == 3 and mask_trunked.shape[1] == 32 and mask_trunked.shape[2] == 128:
        mask_trunked = mask_trunked.transpose(0, 1).contiguous()
    feat["pad_info.mask_trunked"] = mask_trunked.to(torch.bool).contiguous()
    feat["d_lm"] = feat["d_lm"].to(torch.float32).contiguous()
    feat["v_lm"] = feat["v_lm"].to(torch.bool).contiguous()

    out: dict[str, torch.Tensor] = {}
    for k, v in feat.items():
        if torch.is_tensor(v):
            out[k] = v.detach().cpu().contiguous()

    missing = EXPECTED_NATIVE_KEYS - set(out.keys())
    extra = set(out.keys()) - EXPECTED_NATIVE_KEYS
    require(
        not missing and not extra,
        f"native feature schema mismatch: missing={sorted(missing)} extra={sorted(extra)}",
    )

    n = int(out["token_index"].numel())
    a = int(out["atom_to_token_idx"].numel())
    m = int(out["parent_residue_idx"].numel())
    require(n > 0 and a > 0 and m > 0, f"empty geometry: n={n} m={m} atoms={a}")
    chains = int(out["asym_id"].max().item()) + 1
    depth = int(out["msa"].shape[0])
    require(
        1 <= depth <= 16384,
        f"MSA depth {depth} outside supported native range [1, 16384]",
    )

    geom = {"n": n, "m": m, "atoms": a, "chains": chains, "depth": depth}
    return out, geom


def _slim_postprocess_features(raw_feat: dict[str, Any], device: Any) -> dict[str, Any]:
    """Transfer only lightweight 1-D/scalar features needed by OpenDDE.finish_predictions."""
    import torch
    slim: dict[str, Any] = {}
    for k, v in raw_feat.items():
        if k in _POSTPROCESS_SKIP_KEYS:
            continue
        if torch.is_tensor(v):
            slim[k] = v.to(device=device)
        else:
            slim[k] = v
    return slim


class HybridPredictor:
    def __init__(self, native_dir: Path, checkpoint: Path):
        self.native_dir = Path(native_dir).resolve(strict=True)
        self.checkpoint = str(Path(checkpoint).resolve(strict=True))
        self.images_dir = str((self.native_dir / "assets").resolve(strict=True))
        self._loaded_libs: set[str] = set()
        self.active_family: str | None = None
        self.engine: Any = None

    def _ensure_lib(self, family: str) -> None:
        if family not in self._loaded_libs:
            _load_torch_library(self.native_dir, family)
            self._loaded_libs.add(family)

    def check_family(self, geom: dict[str, int]) -> str:
        import torch
        cand = _candidate_family(geom["n"])
        self._ensure_lib(cand)
        ns = getattr(torch.ops, f"mm_{cand}")
        try:
            fam = str(ns.check_family(
                int(geom["n"]), int(geom["m"]), int(geom["atoms"]),
                int(geom["chains"]), int(geom["depth"]),
            ))
        except RuntimeError as exc:
            raise ValueError(
                f"unsupported native multimodal geometry "
                f"(n={geom['n']}, m={geom['m']}, atoms={geom['atoms']}, "
                f"chains={geom['chains']}, depth={geom['depth']}): {exc}"
            ) from exc
        return fam

    def _drop_engine(self) -> None:
        import torch
        if self.engine is not None:
            del self.engine
            self.engine = None
            self.active_family = None
            gc.collect()
            torch.cuda.empty_cache()

    def _get_engine(self, family: str):
        import torch
        if self.active_family == family and self.engine is not None:
            return self.engine
        self._drop_engine()
        self._ensure_lib(family)
        cls = getattr(torch.classes, f"mm_{family}").NativeEngine
        self.engine = cls(self.checkpoint, self.images_dir)
        self.active_family = family
        return self.engine

    def run_job(
        self,
        job: dict[str, Any],
        seeds: tuple[int, ...],
        out_dir: Path,
        cfg: Any,
        featurizer: Any,
        meta_model: Any,
        progress_cb: Any = None,
    ) -> dict[str, Any]:
        import torch
        from runner.inference import seed_everything
        from opendde.utils.torch_utils import cleanup_device_memory, disable_cudnn_benchmark
        from runner.dumper import DataDumper
        from . import confidence_io

        name = job["name"]
        # Match OpenDDE v2 default (need_atom_confidence=True) so all 15 files/seed
        # (5 CIF + 5 summary_confidence + 5 full_data) are written.
        dumper = DataDumper(base_dir=str(out_dir), need_atom_confidence=True, sorted_by_ranking_score=True)
        confidence_io.bind(dumper)
        device = torch.device("cuda:0")
        seed_times: dict[str, float] = {}
        engine_times: dict[str, float] = {}
        family_used = None
        geom_meta = None
        t0 = time.monotonic()

        featurize = _job_featurize(featurizer) if len(seeds) > 1 else featurizer.featurize
        with disable_cudnn_benchmark(device):
            for seed in seeds:
                if progress_cb is not None:
                    progress_cb({"event": "seed_start", "job": name, "seed": int(seed)})
                seed_everything(seed=seed, deterministic=cfg.deterministic)
                ts0 = time.monotonic()
                data = atom_array = raw_feat = fields_cpu = raw_preds = post_feat_gpu = pred_dict = None
                try:
                    data, atom_array = featurize(job)
                    raw_feat = data["input_feature_dict"]
                    fields_cpu, geom = prepare_native_fields(raw_feat, seed)
                    geom_meta = geom
                    fam = self.check_family(geom)
                    family_used = fam

                    eng = self._get_engine(fam)
                    te0 = time.monotonic()
                    try:
                        raw_preds = eng.run_seed(
                            fields_cpu,
                            int(seed),
                            int(geom["n"]),
                            int(geom["m"]),
                            int(geom["atoms"]),
                            int(geom["chains"]),
                            int(geom["depth"]),
                        )
                    except Exception:
                        self._drop_engine()
                        raise
                    torch.cuda.synchronize(device)
                    t_eng = time.monotonic() - te0

                    post_feat_gpu = _slim_postprocess_features(raw_feat, device)
                    with torch.no_grad():
                        pred_dict = meta_model.finish_predictions(
                            pred_dict=dict(raw_preds),
                            input_feature_dict=post_feat_gpu,
                            pair_input_feature_dict=post_feat_gpu,
                            N_cycle=int(cfg.model.N_cycle),
                            label_dict=None,
                            is_inference=True,
                        )
                    dumper.dump(
                        group_name="",
                        pdb_id=name,
                        seed=seed,
                        pred_dict=pred_dict,
                        atom_array=atom_array,
                        entity_poly_type={
                            k: v for k, v in data["entity_poly_type"].items() if v != "non-polymer"
                        },
                    )
                    seed_s = round(time.monotonic() - ts0, 3)
                    eng_s = round(t_eng, 3)
                    seed_times[str(seed)] = seed_s
                    engine_times[str(seed)] = eng_s
                    if progress_cb is not None:
                        progress_cb({
                            "event": "seed_done",
                            "job": name,
                            "seed": int(seed),
                            "family": fam,
                            "geom": geom,
                            "seed_time_s": seed_s,
                            "engine_time_s": eng_s,
                        })
                except Exception as exc:
                    if progress_cb is not None:
                        progress_cb({
                            "event": "seed_error",
                            "job": name,
                            "seed": int(seed),
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                    raise
                finally:
                    del raw_preds, post_feat_gpu, pred_dict, fields_cpu, raw_feat, data, atom_array
                    cleanup_device_memory(device)

        wall_s = round(time.monotonic() - t0, 3)
        e_vals = list(engine_times.values())
        return {
            "name": name,
            "family": family_used,
            "geom": geom_meta,
            "seeds": list(seeds),
            "wall_s": wall_s,
            "seed_times_s": seed_times,
            "engine_times_s": engine_times,
            "engine_total_s": round(sum(e_vals), 3),
            "steady_engine_est_s": round(len(seeds) * statistics.median(e_vals[1:] if len(e_vals) > 1 else e_vals), 3),
        }


def _full_digest(raw):
    # This layer checks syntax and object structure. No parsed matrix survives it.
    require(isinstance(json.loads(raw, parse_float=str), dict), "expected full-data JSON object")
    return hashlib.sha256(raw).digest()


def _readback(root, jobs, done):
    """Validate published confidence files while the worker runs the next seed.

    This is opportunistic. Only a matching final byte digest can reuse a result.
    The normal final inventory and error paths remain authoritative.
    """
    checked = {}
    for job in jobs:
        for seed in job["seeds"]:
            base = root / job["name"] / f"seed_{seed}" / "predictions"
            while not base.is_dir():
                if done.wait(0.1):
                    return checked
            if any(p.is_symlink() for p in (root, base.parent.parent, base.parent, base)):
                return checked
            for slot in range(5):
                f = base / f"{job['name']}_full_data_sample_{slot}.json"
                if f.is_symlink() or not f.is_file():
                    return checked
                try:
                    checked[f] = _full_digest(f.read_bytes())
                except (OSError, ValueError):
                    return checked
    return checked


def verify_predictions(pred_root: Path, planned_jobs: list[dict[str, Any]], checked=None) -> dict[str, int]:
    """Verify exact 15-file output set, JSON integrity, and finite numeric ranking scores."""
    require(pred_root.is_dir() and not pred_root.is_symlink(), f"invalid prediction root: {pred_root}")
    total_files = 0
    for item in planned_jobs:
        name = item["name"]
        job_dir = pred_root / name
        require(job_dir.is_dir() and not job_dir.is_symlink(), f"missing job dir: {job_dir}")
        for seed in item["seeds"]:
            s_dir = job_dir / f"seed_{seed}"
            seed_dir = s_dir / "predictions"
            require(s_dir.is_dir() and not s_dir.is_symlink(), f"missing seed dir: {s_dir}")
            require(seed_dir.is_dir() and not seed_dir.is_symlink(), f"missing predictions dir: {seed_dir}")
            outputs = {
                f"{name}{suffix}_sample_{slot}.{ext}": suffix
                for slot in range(5)
                for suffix, ext in (("", "cif"), ("_summary_confidence", "json"), ("_full_data", "json"))
            }
            expected_names = outputs.keys()
            actual_names = {entry.name for entry in seed_dir.iterdir()}
            require(
                actual_names == expected_names,
                f"unexpected output file set in {seed_dir}: missing={sorted(expected_names - actual_names)} extra={sorted(actual_names - expected_names)}",
            )
            for filename, suffix in outputs.items():
                p = seed_dir / filename
                require(
                    p.is_file() and not p.is_symlink() and p.stat().st_size > 0,
                    f"missing or empty expected output: {p}",
                )
                if suffix == "_summary_confidence":
                    summary = json.loads(p.read_bytes())
                    require(isinstance(summary, dict), f"expected JSON object in {p}")
                    score = summary.get("ranking_score")
                    require(
                        type(score) in (int, float) and math.isfinite(float(score)),
                        f"non-finite or non-numeric ranking_score in {p}: {score!r}",
                    )
                elif suffix == "_full_data":
                    digest = checked.get(p) if checked else None
                    if digest is None or bytes.fromhex(sha(p)) != digest:
                        _full_digest(p.read_bytes())
                total_files += 1
    return {"verified_files": total_files}


def _append_progress(progress_path: Path, event: dict[str, Any]) -> None:
    line = json.dumps(event, allow_nan=False) + "\n"
    with progress_path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _verify_input_hashes(input_hashes: dict[str, str]) -> None:
    for path_str, expected in input_hashes.items():
        p = Path(path_str)
        require(p.is_file() and sha(p) == expected, f"input asset changed before featurization: {path_str}")


def _checkpoint_digest(path: Path) -> str:
    # Larger reads reduce GIL hand-offs while Torch is importing.
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _worker_imports():
    """Avoid scanning long-lived imports during every seed's cyclic GC.

    The dedicated CLI worker owns this interpreter. Only imports and config
    exist at this point. Never freeze job features, engine weights or outputs.
    """
    if gc.get_freeze_count():
        yield
        return
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


def _worker_main(spec_path: Path) -> None:
    spec = json.loads(spec_path.read_bytes())
    require(
        Path(__file__).resolve(strict=True) == Path(spec["module_path"]).resolve(strict=True),
        "multimodal worker module entrypoint mismatch",
    )
    expected_uuid = spec["uuid"]
    expected_sm = int(spec["sm"])
    native_dir = Path(spec["native_dir"]).resolve(strict=True)
    ck = Path(spec["checkpoint"]).resolve(strict=True)
    pred_root = Path(spec["pred_root"]).resolve()
    job_path = Path(spec["job_path"]).resolve(strict=True)
    progress_path = Path(spec["progress_path"])
    result_path = Path(spec["result_path"])
    input_hashes: dict[str, str] = spec.get("input_hashes") or {}

    # Start CPU-only compilation while the driver checks the isolated device.
    from .import_cache import cold_imports
    with cold_imports():
        # Verify CUDA driver isolation BEFORE loading torch or C++ extensions.
        actual_uuid, props = cuda_device.query(0)
        require(actual_uuid == expected_uuid,
                f"isolated CUDA device mismatch: expected {expected_uuid}, got {actual_uuid}")
        require(props["major"] * 10 + props["minor"] == expected_sm, "CUDA device SM changed")

        # Only CPU work overlaps here. Verify the public checkpoint before
        # constructing the engine, reading weights, or starting any prediction.
        from concurrent.futures import ThreadPoolExecutor
        from . import startup
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = pool.submit(startup.prefetch_assets, os.environ.get("OPENDDE_ROOT_DIR"))
            verified = pool.submit(_checkpoint_digest, ck)
            import torch

            require_opendde()
            require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "expected one CUDA device")
            major, minor = torch.cuda.get_device_capability()
            require(major * 10 + minor == expected_sm, "CUDA device changed")

            from opendde.config.inference import build_inference_config
            from opendde.data.inference.featurizer import InferenceFeaturizer
            from opendde.model.opendde import OpenDDE
            require(verified.result() == CHECKPOINT, "expected public v2 checkpoint")

    from . import seed as seed_policy
    arg_str = shlex.join([
        "--input_json_path", str(job_path),
        "--dump_dir", str(pred_root),
        "--model_name", "opendde_v2",
        "--load_checkpoint_path", str(ck),
        "--sample_diffusion.N_step", "25",
        "--model.N_cycle", "10",
        "--sample_diffusion.N_sample", "5",
        "--seeds", "101",
        "--dtype", "bf16",
        "--use_msa", "true",
        "--use_template", "false",
        "--use_rna_msa", "true" if any(map(_has_rna_msa, spec["jobs"])) else "false",
    ])
    cfg = build_inference_config(arg_str=arg_str, fill_required_with_null=True)
    featurizer = InferenceFeaturizer(cfg)
    meta_model = OpenDDE.__new__(OpenDDE)
    torch.nn.Module.__init__(meta_model)
    meta_model.configs = cfg
    meta_model.eval()

    predictor = HybridPredictor(native_dir, ck)
    worker_begin = time.monotonic_ns()
    jobs_out: list[dict[str, Any]] = []
    def load_catalog(ccd):
        return startup.molecular_catalog(ccd, pending.result())

    with _worker_imports(), startup.catalog_scope(load_catalog), seed_policy.worker_scope():
        pending.result().clear()
        for job_spec, seeds in zip(spec["jobs"], spec["job_seeds"]):
            _verify_input_hashes(input_hashes)
            # A multi-job input may mix RNA alignments and sequence-only jobs.
            featurizer.use_rna_msa = _has_rna_msa(job_spec)
            rec = predictor.run_job(
                job_spec,
                tuple(int(s) for s in seeds),
                pred_root,
                cfg,
                featurizer,
                meta_model,
                progress_cb=lambda ev: _append_progress(progress_path, ev),
            )
            rec["use_rna_msa"] = featurizer.use_rna_msa
            jobs_out.append(rec)
    worker_ns = time.monotonic_ns() - worker_begin
    tmp_res = result_path.with_suffix(".tmp")
    tmp_res.write_text(json.dumps({"jobs": jobs_out, "worker_ns": worker_ns}, allow_nan=False))
    tmp_res.replace(result_path)


def _worker_cli() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: _worker_cli <spec.json>")
    _worker_main(Path(sys.argv[1]))


def _cpp_input(job):
    """Check representability before any inference or output is started."""
    if set(job) - {"name", "sequences", "modelSeeds"}:
        return False
    letters = {"proteinChain": "ACDEFGHIKLMNPQRSTVWY", "rnaSequence": "ACGU", "dnaSequence": "ACGT"}
    seen = set()
    for item in job["sequences"]:
        kind, body = next(iter(item.items()))
        if set(body) - {"count", "sequence", "ligand", "pairedMsaPath", "unpairedMsaPath", "templatesPath", "id"}:
            return False
        if kind == "ligand":
            value = body.get("ligand", "")
            if not re.fullmatch("CCD_[A-Z0-9]+", value):
                return False
        else:
            value = body.get("sequence", "")
            if kind not in letters or not value or set(value) - set(letters[kind]):
                return False
        if (kind, value) in seen or body.get("count", 1) != 1:
            return False
        seen.add((kind, value))
    return True


def _cpp_payload(base, native_dir, sm):
    # The input executable targets the host CPU. The GPU code comes from the
    # same selected and verified native directory as the stock input provider.
    root = Path(base).resolve(strict=True)
    cpu = platform.machine()
    machine = {"x86_64": 62, "aarch64": 183}.get(cpu)
    if platform.system() != "Linux" or machine is None or sm not in (80, 90, 100, 120):
        return None
    require(Path(native_dir) == root / f"native-{cpu}-sm{sm}", "mixed runtime target mismatch")
    inventory = json.loads((root / "inventory.json").read_bytes())
    if "mixed/raw" not in inventory and "mixed/core.txt" not in inventory:
        return None
    worker, catalog = root / "mixed/raw", root / "mixed/core.txt"
    for path in (worker, catalog):
        require(path.resolve(strict=True) == path and sha(path) == inventory.get(path.relative_to(root).as_posix()),
                f"mixed worker payload mismatch: {path.name}")
    with worker.open("rb") as f:
        head = f.read(20)
    require(head[:6] == b"\x7fELF\x02\x01" and int.from_bytes(head[18:20], "little") == machine
            and os.access(worker, os.X_OK), "wrong mixed worker executable")
    return worker, catalog


def _options_environment(env, state):
    # A request owns this switch; never inherit an external raw override.
    env.pop("ODE_OPTIONS375", None)
    options = int(state["compression"]) | (int(state["early_stop"]) << 1)
    if options:
        env["ODE_OPTIONS375"] = str(options)
    return env


def _options_receipts(stdout, state, planned):
    records = []
    for line in stdout.splitlines():
        if not line.startswith("MMOPTIONS "):
            continue
        fields = line.split()
        require(len(fields) == 5, "invalid MMOPTIONS receipt")
        _, seed, choice, cycles, heads = fields
        seed, choice, cycles, heads = int(seed), int(choice), int(cycles), int(heads)
        require(5 <= cycles <= 10 and 0 < heads <= cycles * 1536, "invalid MMOPTIONS execution counts")
        require(choice == int(state["compression"]) + 2 * int(state["early_stop"]), "MMOPTIONS choice mismatch")
        require(state["early_stop"] or cycles == 10, "unexpected early stop")
        require(state["compression"] or heads == cycles * 1536, "unexpected head compression")
        records.append(dict(seed=seed, choice=choice, cycles=cycles, executed_heads=heads))
    expected = [(job["name"], int(seed)) for job in planned for seed in job["seeds"]]
    enabled = bool(state["compression"] or state["early_stop"])
    require([r["seed"] for r in records] == [seed for _, seed in expected] if enabled else not records,
            "missing, duplicate or unexpected MMOPTIONS receipts")
    for record, (job, _) in zip(records, expected):
        record["job"] = job
    state["options375"] = int(state["compression"]) | (int(state["early_stop"]) << 1)
    state["options_receipts"] = records
    depths = [r["cycles"] for r in records] if enabled else [10] * len(expected)
    state.update(effective_cycles=depths, early_stop_triggered=any(d < 10 for d in depths),
                 attention_heads_executed=(sum(r["executed_heads"] for r in records)
                                           if enabled else sum(depths) * 1536))


def _run_cpp(base, native_dir, req, state, out, ck, uuid):
    if len(req.jobs) != 1 or not _cpp_input(req.jobs[0]):
        return False
    payload = _cpp_payload(base, native_dir, state["sm"])
    if payload is None:
        return False
    worker, catalog = payload
    job = req.jobs[0]
    from importlib.metadata import distribution
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    require_opendde()
    _verify_input_hashes(req.input_hashes)
    require(_checkpoint_digest(ck) == CHECKPOINT, "expected public v2 checkpoint")
    site = Path(distribution("torch").locate_file("torch")).resolve().parent
    libs = [site / "torch/lib", *sorted(site.glob("nvidia/*/lib"))]
    env = _options_environment(dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, ODE_JOINT117="all5"), state)
    env["LD_LIBRARY_PATH"] = os.pathsep.join([str(p) for p in libs] + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    seeds = req.job_seeds[0]
    pred = out / "predictions"
    start = time.monotonic_ns()
    with tempfile.TemporaryDirectory(prefix="ode_cpp_") as td, ThreadPoolExecutor(max_workers=1) as pool:
        spec = Path(td) / "job.json"
        spec.write_text(json.dumps(job, ensure_ascii=False))
        done = Event()
        checked = pool.submit(_readback, pred, req.planned_jobs, done)
        try:
            result = subprocess.run([str(worker), str(native_dir), str(ck), str(catalog), str(spec),
                                     "/", str(out), *map(str, seeds)], env=env, cwd=td,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        finally:
            done.set()
        elapsed = time.monotonic_ns() - start
        # The native parser can decline ambiguous pairings before creating a seed directory.
        reason = result.stderr.strip().split("Standalone mixed worker error: ")[-1]
        if result.returncode == 1 and not any(pred.iterdir()) and reason in {
            "unknown CCD", "ambiguous MSA species sorting", "ambiguous MSA rank tie",
            "MSA rank precision tie", "MSA pairing currently requires two protein chains",
            "unhandled field", "complexity", "unsupported escape",
        }:
            state["cpp_declined"] = reason
            return False
        state["exit_code"] = result.returncode
        print(result.stdout, end="", flush=True)
        if result.stderr:
            print(result.stderr, file=sys.stderr, end="", flush=True)
        require(result.returncode == 0, f"mixed C++ worker exited with code {result.returncode}")
        _options_receipts(result.stdout, state, req.planned_jobs)
        records = [line.split() for line in result.stdout.splitlines() if line.startswith("RAW_NATIVE ")]
        require([int(row[1]) for row in records] == list(seeds), "incomplete native mixed job")
        engine, times = {}, {}
        for row in records:
            _, seed, n, m, a, d, c, sec, total = row
            geom = dict(n=int(n), m=int(m), atoms=int(a), chains=int(c), depth=int(d))
            family = _candidate_family(geom["n"])
            engine[seed], times[seed] = float(sec), float(total)
            require(all(math.isfinite(x) and x > 0 for x in (engine[seed], times[seed])), "invalid timing")
            state["seed_events"].append(dict(event="seed_done", job=job["name"], seed=int(seed),
                                             geom=geom, family=family, seed_time_s=times[seed],
                                             engine_time_s=engine[seed]))
        state.update(input_backend="cpp", worker_ns=elapsed, n=geom["n"], family=family, seeds=list(seeds),
                     jobs=[dict(name=job["name"], seeds=list(seeds), geom=geom, family=family,
                                wall_s=elapsed/1e9, seed_times_s=times, engine_times_s=engine,
                                engine_total_s=sum(engine.values()))])
        state["files"] = verify_predictions(pred, req.planned_jobs, checked.result())
        state["completed"] = True
        return True


def run(base: Path, native_dir: Path, args: Any, req: MultimodalRequest, sm: int, uuid: str, begin: int) -> None:
    ck = args.checkpoint.resolve(strict=True)
    require(ck.is_file(), "expected public v2 checkpoint")
    ext_hashes = {
        name: hashlib.sha256((native_dir / name).read_bytes()).hexdigest()
        for name in MM_EXTENSIONS
    }

    out = args.output.absolute()
    out.mkdir(parents=True, exist_ok=False)
    pred_root = out / "predictions"
    pred_root.mkdir(parents=True, exist_ok=True)

    state: dict[str, Any] = {
        "completed": False,
        "selected": "native-multimodal",
        "sm": sm,
        "device_uuid": uuid,
        "joint117": "all5",
        "checkpoint": CHECKPOINT,
        "job_sha256": req.job_sha256,
        "input_hashes": req.input_hashes,
        "extension_sha256": ext_hashes,
        "cycles": 10,
        "steps": 25,
        "samples": 5,
        "compression": bool(getattr(args, "attn_compression", False)),
        "early_stop": bool(getattr(args, "early_stop", False)),
        "planned_jobs": req.planned_jobs,
        "jobs": [],
        "seed_events": [],
        "exit_code": None,
        "error": None,
    }

    worker_error: Exception | None = None
    try:
        if _run_cpp(base, native_dir, req, state, out, ck, uuid):
            print(json.dumps(state, allow_nan=False))
            return
        state["input_backend"] = "stock"
        with tempfile.TemporaryDirectory(prefix="ode_mm_") as tmp_dir:
            tmp = Path(tmp_dir)
            spec_path = tmp / "worker_spec.json"
            progress_path = tmp / "progress.ndjson"
            result_path = tmp / "result.json"
            spec_path.write_text(json.dumps({
                "module_path": str(Path(__file__).resolve(strict=True)),
                "uuid": uuid,
                "sm": sm,
                "native_dir": str(native_dir),
                "checkpoint": str(ck),
                "pred_root": str(pred_root),
                "job_path": str(req.job),
                "jobs": req.jobs,
                "job_seeds": [list(s) for s in req.job_seeds],
                "input_hashes": req.input_hashes,
                "progress_path": str(progress_path),
                "result_path": str(result_path),
            }, allow_nan=False))

            env = _options_environment(dict(os.environ), state)
            env["CUDA_VISIBLE_DEVICES"] = uuid
            env["ODE_JOINT117"] = "all5"
            env["OPENDDE_KERNEL"] = "0"
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONSAFEPATH"] = "1"
            py_entries: list[str] = []
            for raw_entry in sys.path:
                if not raw_entry:
                    continue
                ep = Path(raw_entry)
                if ep.is_dir():
                    resolved_ep = str(ep.resolve())
                    if resolved_ep not in py_entries:
                        py_entries.append(resolved_ep)
            env["PYTHONPATH"] = os.pathsep.join(py_entries)

            cmd = [
                sys.executable, "-B", "-P", "-c",
                f"import {__name__} as _m; _m._worker_cli()",
                str(spec_path),
            ]
            from concurrent.futures import ThreadPoolExecutor
            from threading import Event

            done = Event()
            with ThreadPoolExecutor(max_workers=1) as pool:
                readback = pool.submit(_readback, pred_root, req.planned_jobs, done)
                try:
                    proc = subprocess.run(cmd, env=env, cwd=str(tmp), stdout=subprocess.PIPE, text=True)
                    print(proc.stdout, end="", flush=True)
                finally:
                    done.set()
            state["exit_code"] = proc.returncode

            if progress_path.is_file():
                for raw_line in progress_path.read_text(encoding="utf-8").splitlines():
                    if raw_line.strip():
                        state["seed_events"].append(json.loads(raw_line))

            if proc.returncode != 0:
                last_err = next(
                    (ev.get("error") for ev in reversed(state["seed_events"]) if ev.get("error")),
                    None,
                )
                msg = (
                    f"multimodal native worker exited with code {proc.returncode}"
                    + (f" ({last_err})" if last_err else "")
                )
                state["error"] = msg
                worker_error = RuntimeError(msg)
            else:
                _options_receipts(proc.stdout, state, req.planned_jobs)
                require(result_path.is_file(), "multimodal native worker produced no result receipt")
                res = json.loads(result_path.read_bytes())
                jobs_res = res.get("jobs")
                require(
                    isinstance(jobs_res, list)
                    and [(j.get("name"), j.get("seeds")) for j in jobs_res]
                    == [(p["name"], p["seeds"]) for p in req.planned_jobs],
                    "multimodal native worker job receipt mismatch",
                )
                done_pairs = {
                    (ev.get("job"), ev.get("seed"))
                    for ev in state["seed_events"]
                    if ev.get("event") == "seed_done"
                }
                expected_pairs = {
                    (p["name"], s) for p in req.planned_jobs for s in p["seeds"]
                }
                require(
                    expected_pairs.issubset(done_pairs),
                    f"missing seed_done progress receipts: {sorted(expected_pairs - done_pairs)}",
                )
                state["jobs"] = jobs_res
                state["worker_ns"] = res["worker_ns"]
                state["files"] = verify_predictions(pred_root, req.planned_jobs, readback.result())
                if len(state["jobs"]) == 1:
                    one = state["jobs"][0]
                    state["n"] = one["geom"]["n"]
                    state["family"] = one["family"]
                    state["seeds"] = one["seeds"]
                state["completed"] = True
    except Exception as exc:
        state["error"] = f"{type(exc).__name__}: {exc}"
        worker_error = exc
    finally:
        state["entry_ns"] = time.monotonic_ns() - begin
        tmp_run = out / "run.json.tmp"
        tmp_run.write_text(json.dumps(state, allow_nan=False, indent=2) + "\n")
        tmp_run.replace(out / "run.json")

    if worker_error is not None:
        raise worker_error
    print(json.dumps(state, allow_nan=False))
