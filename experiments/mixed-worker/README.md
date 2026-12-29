# OpenDDE Kernel • mixed input C++ pilot

This standalone Linux executable for x86-64 and aarch64 takes a job JSON and the original alignment files, builds all 78 fields on the CPU, invokes the existing native multimodal engine and writes predictions. It uses LibTorch C++ and CUDA. Python is only used for building the reusable chemistry catalog and running external validation. The standalone binary does not start Python. The wheel CLI uses a standard-library launcher for input validation, device selection, integrity checks and output verification. It launches the C++ binary directly for supported single jobs on SM80, SM90, SM100 and SM120. The host adapter loads the selected GPU engine at runtime. Other inputs retain their prior providers.

## Installed wheel

Follow the [PyPI installation guide](../../docs/INSTALLATION.md) and set `OPENDDE_ROOT_DIR` to your OpenDDE data directory. The model checkpoint belongs at `$OPENDDE_ROOT_DIR/checkpoint/opendde_v2.pt`. Use a trusted job file and a fresh output directory.

```sh
opendde-kernel --devices 0 -- pred -i job.json -o predictions --seeds 101,102
```

Check `run.json` for `"input_backend": "cpp"` to confirm that the C++ adapter handled the input.

## Check input preparation on the CPU

From this directory in a source checkout, run the following check with a C++20 compiler. Linux also requires the OpenSSL development libraries.

```sh
bash check-direct.sh
```

The check uses a small protein–RNA example to verify that the adapter produces 78 distinct fields, including `ref_pos` and `msa`, and rejects unsupported RNA modifications. It runs without a GPU or model checkpoint.

## Scope

Standard proteins, RNA, DNA and individual catalogued CCD ligands were exercised. Modified bases, SMILES, explicit cross-residue covalent links and general multi-protein MSA pairing are outside the pilot. Some unsupported requests will fail. The limited catalog is supplied only for these tests. Generic ligand CIF chemistry metadata is incomplete. Output validation compares atom identities, numeric coordinates and B factors plus both JSON files for every structure. This does not validate all CIF metadata or agreement with experimental structures.

The optional build_catalog.py extracts a reusable table from the two authenticated stock CCD assets using the build environment. The test table contains standard residues, small CCD identifiers and a selection of additional components. No coordinates from target structures, cached features or seeds are supplied. To rebuild the executable use bash build-direct.sh TORCH_ROOT MATERIALIZED_SM80_CORE with the same native headers.
