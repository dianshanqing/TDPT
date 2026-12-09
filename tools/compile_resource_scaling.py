"""Compile the horizon and x-address scans for the eight-cell slab."""
import argparse
import csv
import hashlib
import json
import tempfile
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from verify_history_ablation import COMPILE, ORDER, ROOT, SLAB, STOCK, assemble
from qiskit import transpile

from config import validate_quantum_config
from models import config_dict, load_model
from runtime_identity import circuit_fingerprint, software_versions, source_manifest
from unitary_circuit import build_unitary_circuit_qiskit


REFERENCE = "outputs/circuit_resources/history_controls/qlegacy_T3_tau23_T15"
REFERENCE_COUNTS = f"{REFERENCE}/slab_resources.csv"
REFERENCE_HASHES = f"{REFERENCE}/slab_compiled_fingerprints.json"
WIDTH_STEPS = 3


def read_reference():
    with (ROOT / REFERENCE_COUNTS).open(encoding="utf-8", newline="") as handle:
        counts = {row.pop("profile"): row for row in csv.DictReader(handle)}
    hashes = json.loads((ROOT / REFERENCE_HASHES).read_text(encoding="utf-8"))
    if set(counts) != set(ORDER) or set(hashes) != set(ORDER):
        raise ValueError("Incomplete fifteen-step reference")
    return counts, hashes


def compiled_row(circuit, cfg, steps, profile, scan):
    compiled = transpile(circuit, **COMPILE)
    counts = compiled.count_ops()
    axis_bits = [(size - 1).bit_length() for size in
                 (cfg.geom.nx, cfg.geom.ny, cfg.geom.nz)]
    position_bits = sum(axis_bits)
    tape_bits_per_step = 8 if profile in ("baseline", "compressed") else 9
    expected_width = position_bits + 23 + tape_bits_per_step * steps
    if circuit.num_qubits != expected_width or compiled.num_qubits != expected_width:
        raise ValueError(f"Unexpected circuit width for {profile}, T={steps}")
    if compiled.layout is not None or set(counts) != {"u", "cx"}:
        raise ValueError("Unexpected routing or basis gates")
    return dict(scan=scan, nx=cfg.geom.nx, ny=cfg.geom.ny, nz=cfg.geom.nz,
                x_bits=axis_bits[0], y_bits=axis_bits[1], z_bits=axis_bits[2],
                position_bits=position_bits, steps=steps, profile=profile,
                qubits=compiled.num_qubits, raw_gates=circuit.size(),
                raw_depth=circuit.depth(), compiled_u=counts["u"],
                compiled_cx=counts["cx"], compiled_gates=compiled.size(),
                compiled_depth=compiled.depth(),
                compiled_fingerprint=circuit_fingerprint(compiled))


def run_scan(steps_list, nx_list):
    base = load_model(SLAB)
    configs = {}
    for nx in dict.fromkeys([base.geom.nx, *nx_list]):
        cfg = replace(base, geom=replace(base.geom, nx=nx))
        validate_quantum_config(cfg, WIDTH_STEPS)
        if not (cfg.geom.slab_x1 < nx - 1 and cfg.geom.detector_x < nx - 1):
            raise ValueError("The x boundary must lie downstream of the slab and detector")
        configs[nx] = cfg
    counts, hashes = read_reference()
    points = [(base.geom.nx, t) for t in steps_list]
    points.extend((nx, WIDTH_STEPS) for nx in nx_list if (nx, WIDTH_STEPS) not in points)

    rows = []
    for nx, steps in points:
        cfg = configs[nx]
        horizon = nx == base.geom.nx and steps in steps_list
        width = steps == WIDTH_STEPS and nx in nx_list
        if horizon:
            builds, _ = assemble(cfg, steps)
            circuits = [(p, builds[p][0]) for p in ORDER]
        else:
            circuits = [(p, build_unitary_circuit_qiskit(cfg, steps, kernel_profile=p)[0])
                        for p in STOCK]
        for profile, circuit in circuits:
            scans = []
            if horizon:
                scans.append("horizon")
            if width and profile in STOCK:
                scans.append("x_address")
            row = compiled_row(circuit, cfg, steps, profile, "+".join(scans))
            if nx == base.geom.nx and steps == 15:
                for field, value in counts[profile].items():
                    if row[field] != int(value):
                        raise ValueError(f"Fifteen-step {profile} differs in {field}")
                if row["compiled_fingerprint"] != hashes[profile]["compiled_fingerprint"]:
                    raise ValueError(f"Fifteen-step {profile} gate fingerprint differs")
            rows.append(row)
            print(f"nx={nx} T={steps} {profile}: {row['compiled_cx']} CX, "
                  f"depth {row['compiled_depth']}", flush=True)

    sources = source_manifest()
    for name in (SLAB, "tools/verify_history_ablation.py", "tools/compile_resource_scaling.py",
                 REFERENCE_COUNTS, REFERENCE_HASHES):
        sources[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    versions = software_versions()
    versions["psutil"] = version("psutil")
    protocol = dict(schema_version=1, task="Compile unmarked forward transport circuits",
                    model_input=SLAB, base_config=config_dict(base),
                    horizon_scan=dict(nx=base.geom.nx, steps=steps_list, profiles=ORDER),
                    x_address_scan=dict(steps=WIDTH_STEPS, nx=nx_list, profiles=STOCK,
                                        sole_input_override="geom.nx"),
                    compile_options=COMPILE, coupling_map=None, backend=None,
                    simulations_executed=False, software=versions, sha256=sources,
                    anchor=dict(steps=15, nx=base.geom.nx, counts=REFERENCE_COUNTS,
                                fingerprints=REFERENCE_HASHES,
                                matched_profiles=list(ORDER) if 15 in steps_list else []),
                    distinct_compilations=len(rows))
    return protocol, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True,
                        help="new directory for protocol.json and resources.csv")
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 3, 7, 11, 15],
                        help="distinct positive horizons at the base grid size")
    parser.add_argument("--nx", type=int, nargs="+", default=[16, 17, 33],
                        help="distinct x extents with detector x=14 in the interior")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O for the original gate-construction checks")
    if min(args.steps) < 1 or len(set(args.steps)) != len(args.steps):
        parser.error("--steps must contain distinct positive integers")
    if min(args.nx) < 16 or len(set(args.nx)) != len(args.nx):
        parser.error("--nx must contain distinct integers of at least 16")
    outdir = args.outdir.resolve()
    if outdir.exists():
        parser.error(f"output directory already exists: {outdir}")

    protocol, rows = run_scan(args.steps, args.nx)
    outdir.parent.mkdir(parents=True, exist_ok=True)
    # Publish the two complete files together on the output filesystem.
    with tempfile.TemporaryDirectory(dir=outdir.parent) as scratch:
        result = Path(scratch) / "result"
        result.mkdir()
        with (result / "protocol.json").open("x", encoding="utf-8") as handle:
            json.dump(protocol, handle, indent=2, allow_nan=False)
            handle.write("\n")
        with (result / "resources.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if outdir.exists():
            raise FileExistsError(outdir)
        result.rename(outdir)


if __name__ == "__main__":
    main()
