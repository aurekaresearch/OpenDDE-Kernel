"""Reviewed release inputs. Independent of generated packages and inventories."""
MM_EXTENSIONS = ("mm_small.so", "mm_medium.so", "mm_large.so")
# Pinned unmodified lifernel_cuda.so digests and ABI fields for --from-existing provenance checks.
BASE_CORES = {
    "x86_64": "db361d5e3e3dd3b523a6c6a451a9caf81ef05476bc9da287730821716af51e38",
    "aarch64": "f487ff317bdb3d2b91743c3fd24e646e7f93ab24bc7f5bf2bb47c5d4da291908",
}
PINNED_ABI_FIELDS = {
    "schema_version": 1,
    "cuda_build_toolkit": "13.0",
    "cuda_runtime": "13.0",
    "cxx11_abi": True,
    "torch": "2.12.1+cu130",
    "python": "any",
    "gpu_arches": ["10.0", "12.0", "8.0", "9.0"],
    "ptx_arches": ["12.0", "8.0"],
    "supported_pythons": ["3.12", "3.13", "3.14"],
}
