"""Recompute historical summary claims using only the Python standard library."""
import csv
import json
import math
from pathlib import Path
from statistics import median


def main():
    root = Path(__file__).resolve().parent
    groups = {}
    with (root / "normal.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            assert row["status"] == "COMPLETE"
            key = (row["device"], int(row["N"]), row["fixture_id"])
            assert row["role"] not in groups.setdefault(key, {})
            groups[key][row["role"]] = row
    results = {}
    for (device, _, _), roles in groups.items():
        assert set(roles) == {"opendde_kernel", "bioir", "torch"}
        own, bioir = roles["opendde_kernel"], roles["bioir"]
        for field in ("physical_gpu_id", "checkpoint_sha256", "consumer_commit",
                      "protocol_id", "atom_count", "msa_depth"):
            assert own[field] == bioir[field], (device, field)
        entry = results.setdefault(device, {"matched_inputs": 0, "cold": [], "resident": []})
        entry["matched_inputs"] += 1
        for short, column in (("cold", "cold_first5_s"),
                              ("resident", "resident_second_seed5_s")):
            a, b = float(own[column]), float(bioir[column])
            assert math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0
            entry[short].append(b / a)
    for entry in results.values():
        for key in ("cold", "resident"):
            values = entry.pop(key)
            entry[key + "_speedup_range"] = [min(values), max(values)]
    coordinates = {}
    seen = set()
    with (root / "error-vs-bioir.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["metric"] != "global_aligned_rmsd_A":
                continue
            key = (row["device"], row["N"], row["seed"], row["generation_ordinal"])
            assert key not in seen and len(row["same_Torch_COMPLETE_sha256"]) == 64
            seen.add(key)
            a, b = float(row["own_error"]), float(row["bioir_error"])
            assert math.isfinite(a) and math.isfinite(b) and a >= 0 and b > 0
            ratios = coordinates.setdefault(row["device"], [])
            ratios.append((a < b, a / b))
    for device, ratios in coordinates.items():
        results[device]["coordinate_pairs"] = len(ratios)
        results[device]["own_lower_coordinate_error"] = sum(x[0] for x in ratios)
        results[device]["median_own_over_bioir_error"] = median(x[1] for x in ratios)
    print(json.dumps({"scope": "single-gpu-benchmark-records",
                      "devices": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
