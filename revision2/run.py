#!/usr/bin/env python3
"""List, validate, launch, and resume the portable R2 experiment configurations."""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def jobs():
    return json.loads((ROOT / "jobs.json").read_text())


def validate_config(config):
    methods = {"solo", "dml", "ssml", "masked-supervised", "td", "switokd", "smkd_p"}
    datasets = {"burgers", "darcy", "cifar10", "cifar100", "ETTh1", "Weather"}
    if config["method"] not in methods or config["dataset"] not in datasets:
        raise ValueError("Unknown method or dataset")
    expected = 1 if config["method"] == "solo" else 2
    if len(config["models"]) != expected:
        raise ValueError(f"{config['method']} requires {expected} models")
    if config["epochs"] <= config.get("warmup", 0):
        raise ValueError("Epoch budget must exceed warm-up")
    if config["dataset"] == "darcy" and config["data_protocol"] != "raw_fixed_official_files_first800_train_first200_test_v1":
        raise ValueError("Only the fixed-file Darcy protocol is supported")
    if config["method"] == "td" and len(config.get("teachers", [])) != expected:
        raise ValueError("TD-KD requires one frozen teacher checkpoint per branch")
    if config["method"] == "smkd_p" and not config["dataset"].startswith("cifar"):
        raise ValueError("SMKD-P is classification-only")


def check():
    manifest = json.loads((ROOT / "source_provenance.json").read_text())
    for relative, record in manifest["copied_files"].items():
        if sha256(ROOT / relative) != record["release_sha256"]:
            raise RuntimeError(f"Published source changed: {relative}")
    parsed = 0
    for directory in ("src", "experiments", "tests", "reproduce"):
        for path in (ROOT / directory).rglob("*.py"):
            ast.parse(path.read_text(), filename=str(path))
            parsed += 1
    records = jobs()
    if len(records) != 406 or len({r['run_id'] for r in records}) != 406:
        raise RuntimeError("Expected 406 unique current-protocol jobs")
    ids = {r["run_id"] for r in records}
    for record in records:
        config = json.loads((ROOT / record["config"]).read_text())
        validate_config(config)
        for teacher in config.get("teachers", []):
            if Path(teacher).parts[1] not in ids:
                raise RuntimeError(f"Unregistered teacher: {teacher}")
        if "/media/" in json.dumps(config) or "/home/" in json.dumps(config):
            raise RuntimeError(f"Machine-specific path in {record['config']}")
    print(json.dumps({"configs": len(records), "syntax_checked_files": parsed,
                      "source_hashes_checked": len(manifest['copied_files']),
                      "data_and_training_checked": False}, indent=2))


def resolve_request(args):
    if args.job:
        matches = [r for r in jobs() if r["job_id"] == args.job]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous job: {args.job}")
        record = matches[0]
        path = ROOT / record["config"]
        run_id = args.run_id or record["run_id"]
    else:
        path = Path(args.config).expanduser()
        path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
        run_id = args.run_id
        if not run_id:
            raise ValueError("--config requires an explicit --run-id")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id) or run_id in (".", ".."):
        raise ValueError("run-id must be a simple directory name")
    config = json.loads(path.read_text())
    validate_config(config)
    return path, run_id, config


def launch(args):
    path, run_id, config = resolve_request(args)
    directory = ROOT / "runs" / run_id
    if not directory.resolve().is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("Run directory escapes runs/")
    missing = [t for t in config.get("teachers", []) if not (ROOT / t).is_file()]
    if args.dry_run:
        print(json.dumps({"config": str(path), "run_id": run_id, "output": str(directory),
                          "resume": args.resume, "missing_teacher_checkpoints": missing}, indent=2))
        return 0
    if missing:
        raise FileNotFoundError(f"Run the matching Solo jobs first: {missing}")
    stored = directory / "config.json"
    if args.resume:
        if not (directory / "checkpoints/last.pt").is_file():
            raise FileNotFoundError("Resume requires checkpoints/last.pt")
        if json.loads(stored.read_text()) != config:
            raise ValueError("Resume config differs from the recorded config")
        if (directory / "result.json").exists():
            raise FileExistsError("This run is already complete; choose a new run-id")
    else:
        directory.parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir(exist_ok=False)
        write_json(stored, config)
        sources = [ROOT / "run.py"]
        for folder in ("src", "experiments", "vendor"):
            sources.extend(sorted((ROOT / folder).rglob("*.py")))
        write_json(directory / "source_manifest.json", {str(p.relative_to(ROOT)): sha256(p) for p in sources})
        with tarfile.open(directory / "source_snapshot.tar.gz", "x:gz") as archive:
            for source in sources:
                archive.add(source, arcname=str(source.relative_to(ROOT)), recursive=False)
    versions = {}
    for name in ("torch", "torchvision", "numpy", "scipy", "pandas", "scikit-learn"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    metadata = {"run_id": run_id, "config_sha256": sha256(stored), "status": "running",
                "resumed": args.resume, "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "python": sys.version, "packages": versions,
                "data_root": os.environ.get("SSML_R2_DATA_ROOT", str(ROOT.parent / "data")),
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
    write_json(directory / "metadata.json", metadata)
    command = [sys.executable, str(ROOT / "run.py"), "_worker", "--directory", str(directory)]
    if args.stop_after_epoch is not None:
        command += ["--stop-after-epoch", str(args.stop_after_epoch)]
    print(f"Run directory: {directory}\nTraining log: {directory / 'run.log'}", flush=True)
    try:
        with (directory / "run.log").open("a" if args.resume else "x") as stream:
            completed = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        metadata["returncode"] = completed.returncode
        metadata["status"] = ("completed" if (directory / "result.json").exists() else "stopped") if completed.returncode == 0 else "failed"
    except BaseException:
        metadata["status"] = "interrupted"
        raise
    finally:
        metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(directory / "metadata.json", metadata)
    print(f"Status: {metadata['status']} (exit {completed.returncode})")
    return completed.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("test")
    listing = commands.add_parser("list")
    for key in ("dataset", "method", "role"):
        listing.add_argument("--" + key)
    launching = commands.add_parser("launch")
    selector = launching.add_mutually_exclusive_group(required=True)
    selector.add_argument("--job")
    selector.add_argument("--config")
    launching.add_argument("--run-id")
    launching.add_argument("--resume", action="store_true")
    launching.add_argument("--dry-run", action="store_true")
    launching.add_argument("--stop-after-epoch", type=int)
    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("--directory", type=Path, required=True)
    worker.add_argument("--stop-after-epoch", type=int)
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "test":
        import unittest
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    elif args.command == "list":
        for row in jobs():
            if all(getattr(args, key) in (None, row[key]) for key in ("dataset", "method", "role")):
                print(row["job_id"], row["run_id"], sep="\t")
    elif args.command == "launch":
        return launch(args)
    else:
        directory = args.directory.resolve()
        if not directory.is_relative_to((ROOT / "runs").resolve()):
            raise ValueError("Worker directory must be inside runs/")
        os.chdir(directory)
        sys.argv = ["experiments.revision_job", "--config", str(directory / "config.json")]
        if args.stop_after_epoch is not None:
            sys.argv += ["--stop-after-epoch", str(args.stop_after_epoch)]
        runpy.run_module("experiments.revision_job", run_name="__main__")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
