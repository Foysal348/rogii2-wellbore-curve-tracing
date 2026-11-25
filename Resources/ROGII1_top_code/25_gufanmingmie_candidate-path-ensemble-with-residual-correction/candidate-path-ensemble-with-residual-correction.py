#!/usr/bin/env python3
"""Dynamic all-train -> query runtime for frozen BoundaryRole correction."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
import zlib

import numpy as np
import pandas as pd
from scipy.fft import dct, idct


EMBEDDED_SUPPORT_B64: dict[str, str] = {"crf_export_runtime.py": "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", "sparse5_runtime.py": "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"}
SUPPORT_NAMES = {
    "crf_export_runtime.py",
    "sparse5_runtime.py",
}
DATASET_SLUGS = {
    "CRF": "rogii-nested-relative-physics-crf-deploy",
    "PF48": "rogii-pf48-unifiedposterior-v13u-deploy",
}
FIXED_FORMULA = {"CRF": 0.60, "Sparse5": 0.40}
DCT_POINTS = 256
BANDS = ((4, 16), (16, 64), (64, 256))
TAPER_WIDTH = 1.0 / 16.0
PF48_ARCHIVE_NAME = "pf48_unifiedposterior_v13u_deployment.zip"


def reset_directory(path: Path) -> None:
    resolved = path.resolve()
    if resolved == Path("/") or len(resolved.parts) < 4:
        raise RuntimeError(f"unsafe runtime directory: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)


def locate_competition_root(root: Path) -> Path:
    direct = [root, *(path for path in root.iterdir() if path.is_dir())]
    candidates = {
        path.resolve()
        for path in direct
        if (path / "sample_submission.csv").is_file()
        and (path / "train").is_dir()
        and (path / "test").is_dir()
    }
    candidates.update(
        path.parent.resolve()
        for path in root.rglob("sample_submission.csv")
        if (path.parent / "train").is_dir() and (path.parent / "test").is_dir()
    )
    ordered = sorted(candidates)
    if len(ordered) != 1:
        raise RuntimeError(f"expected one competition root, found {ordered}")
    return ordered[0]


def locate_named_dataset(root: Path, slug: str, markers: tuple[str, ...]) -> Path:
    candidates: set[Path] = set()
    direct = root / slug
    if direct.is_dir():
        candidates.add(direct.resolve())
    candidates.update(path.resolve() for path in root.rglob(slug) if path.is_dir())
    valid = [
        path
        for path in sorted(candidates)
        if any(any(path.rglob(marker)) for marker in markers)
    ]
    if len(valid) != 1:
        raise RuntimeError(f"expected one deployment dataset for {slug}, found {valid}")
    return valid[0]


def create_scoped_input_view(
    destination: Path, competition: Path, deployment_dataset: Path
) -> Path:
    reset_directory(destination)
    competition_view = destination / "competition"
    competition_view.mkdir()
    for name in ("sample_submission.csv", "train", "test"):
        source = (competition / name).resolve()
        (competition_view / name).symlink_to(
            source, target_is_directory=source.is_dir()
        )
    # Preserving local symlinks avoids copying hundreds of MB during local
    # audits. Kaggle dataset mounts contain regular files, so this has no
    # effect on the remote deployment layout.
    shutil.copytree(
        deployment_dataset,
        destination / "deployment_dataset",
        symlinks=True,
    )
    return destination


def materialize_support(work: Path) -> Path:
    if set(EMBEDDED_SUPPORT_B64) != SUPPORT_NAMES:
        raise RuntimeError("embedded support closure is incomplete")
    support = work / "embedded_support"
    reset_directory(support)
    for name, encoded in EMBEDDED_SUPPORT_B64.items():
        path = support / name
        path.write_bytes(zlib.decompress(base64.b64decode(encoded)))
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    return support


def run_logged(
    command: list[str], log_path: Path, environment: dict[str, str] | None = None
) -> float:
    runtime_environment = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
        **(environment or {}),
    }
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            env=runtime_environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.time() - started
    if result.returncode:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
        print(tail, file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(result.returncode, command)
    return elapsed


def parse_runtime_ids(sample: pd.DataFrame, competition: Path) -> dict[str, object]:
    if sample.columns.tolist() != ["id", "tvt"]:
        raise RuntimeError(f"invalid sample columns: {sample.columns.tolist()}")
    if sample["id"].duplicated().any():
        raise RuntimeError("duplicate sample IDs")
    ids = sample["id"].astype(str).tolist()
    groups: dict[str, list[tuple[int, int]]] = {}
    for position, value in enumerate(ids):
        if "_" not in value:
            raise RuntimeError(f"unparseable runtime ID: {value}")
        well, suffix = value.rsplit("_", 1)
        if not well:
            raise RuntimeError(f"empty well ID: {value}")
        try:
            row = int(suffix)
        except ValueError as exc:
            raise RuntimeError(f"non-numeric row suffix: {value}") from exc
        if row < 0:
            raise RuntimeError(f"negative row suffix: {value}")
        groups.setdefault(well, []).append((row, position))
    test_wells = {
        path.name.split("__", 1)[0]
        for path in (competition / "test").glob("*__horizontal_well.csv")
    }
    if set(groups) != test_wells:
        raise RuntimeError(
            f"sample/test well mismatch: sample={sorted(groups)}, test={sorted(test_wells)}"
        )
    sorted_groups: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    within_well_input_order_monotone = True
    for well, entries in sorted(groups.items()):
        original_rows = np.asarray([row for row, _ in entries], np.int64)
        within_well_input_order_monotone &= bool(np.all(np.diff(original_rows) > 0))
        ordered = sorted(entries)
        rows = np.asarray([row for row, _ in ordered], np.int64)
        positions = np.asarray([position for _, position in ordered], np.int64)
        if len(rows) < 2 or np.any(np.diff(rows) <= 0):
            raise RuntimeError(f"{well}: fewer than two unique scoring rows")
        horizontal = pd.read_csv(
            competition / "test" / f"{well}__horizontal_well.csv"
        )
        if "TVT" in horizontal.columns or "TVT_input" not in horizontal.columns:
            raise RuntimeError(f"{well}: hidden/query horizontal schema violation")
        expected = np.flatnonzero(horizontal["TVT_input"].isna().to_numpy())
        if not np.array_equal(rows, expected):
            raise RuntimeError(f"{well}: sample rows do not match target-blind query suffix")
        sorted_groups[well] = (rows, positions)
    return {
        "groups": sorted_groups,
        "query_wells": sorted(groups),
        "ids_parsed": len(ids),
        "within_well_input_order_monotone": within_well_input_order_monotone,
        "numeric_sort_applied": True,
        "scatter_to_sample_order_applied": True,
    }


def align_submission(
    path: Path, sample: pd.DataFrame, name: str
) -> tuple[np.ndarray, dict[str, object]]:
    frame = pd.read_csv(path, dtype={"id": str})
    sample_ids = sample["id"].astype(str)
    checks = {
        "columns_exact": frame.columns.tolist() == ["id", "tvt"],
        "rows_exact": len(frame) == len(sample),
        "input_id_order_exact": frame["id"].astype(str).tolist() == sample_ids.tolist()
        if "id" in frame
        else False,
        "ids_unique": bool(frame["id"].is_unique) if "id" in frame else False,
        "id_set_exact": set(frame["id"].astype(str)) == set(sample_ids)
        if "id" in frame
        else False,
        "finite": bool(np.isfinite(frame["tvt"].to_numpy(np.float64)).all())
        if "tvt" in frame
        else False,
    }
    if not all(value for key, value in checks.items() if key != "input_id_order_exact"):
        raise RuntimeError(f"{name} submission contract failed: {checks}")
    aligned = frame.set_index(frame["id"].astype(str))["tvt"].reindex(sample_ids)
    if aligned.isna().any():
        raise RuntimeError(f"{name} reindex produced missing values")
    checks["aligned_to_sample_by_id"] = True
    return aligned.to_numpy(np.float64), checks


def validate_crf_audit(audit: dict[str, object]) -> None:
    components = audit.get("component_contracts", {})
    exports = audit.get("exported_component_submissions", {})
    valid = (
        audit.get("status") == "PASS"
        and audit.get("hidden_runtime_audit") == "PASS"
        and audit.get("kernel_wrapper_audit") == "PASS"
        and audit.get("source_query_intersection") == []
        and audit.get("query_hidden_TVT_reads_before_prediction_freeze") == 0
        and bool(components)
        and all(
            item.get("status") == "PASS"
            and item.get("source_query_intersection_count") == 0
            and item.get("query_target_reads") == 0
            for item in components.values()
        )
        and exports.get("QGCT", {}).get("status") == "PASS"
    )
    if not valid:
        raise RuntimeError("CRF hidden runtime/component export gate failed")


def validate_sparse_audit(audit: dict[str, object]) -> None:
    if audit.get("hidden_runtime_audit") != "PASS":
        raise RuntimeError("Sparse5 hidden runtime gate failed")


def validate_dgf_audit(audit: dict[str, object]) -> None:
    valid = (
        audit.get("horizontal_query_target_TVT_reads") == 0
        and audit.get("fallback_pipeline_count", 0) == 0
        and bool(audit.get("fold_audits"))
        and all(
            not item.get("source_query_well_intersection")
            for item in audit.get("fold_audits", [])
        )
    )
    if not valid:
        raise RuntimeError("DGF-PT internal runtime gate failed")


def safe_extract_zip(archive_path: Path, destination: Path) -> None:
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if destination not in target.parents and target != destination:
                raise RuntimeError(f"unsafe PF48 archive member: {member.filename}")
        archive.extractall(destination)


def locate_pf48_deployment(scoped_root: Path, work: Path) -> tuple[Path, dict[str, object], str]:
    audits = sorted(scoped_root.rglob("package_audit.json"))
    if len(audits) != 1:
        raise RuntimeError(f"expected one PF48 package audit, found {audits}")
    package_audit = json.loads(audits[0].read_text(encoding="utf-8"))
    if (
        package_audit.get("status") != "PASS"
        or package_audit.get("hidden_runtime_audit") != "PASS"
        or package_audit.get("classification") != "pure_physics_single_model"
        or package_audit.get("inference_mode") != "all_train_to_runtime_hidden_test"
    ):
        raise RuntimeError("PF48 package audit gate failed")
    manifests = sorted(scoped_root.rglob("deployment_manifest.json"))
    if len(manifests) == 1:
        deployment = manifests[0].parent
        mode = "expanded_named_dataset"
    elif not manifests:
        archives = sorted(scoped_root.rglob(PF48_ARCHIVE_NAME))
        if len(archives) != 1:
            raise RuntimeError(f"expected one PF48 archive, found {archives}")
        package = work / "pf48_package"
        safe_extract_zip(archives[0], package)
        manifests = sorted(package.rglob("deployment_manifest.json"))
        if len(manifests) != 1:
            raise RuntimeError("PF48 archive has no unique deployment manifest")
        deployment = manifests[0].parent
        mode = "archive_named_dataset"
    else:
        raise RuntimeError(f"multiple PF48 deployment manifests: {manifests}")
    manifest = json.loads((deployment / "deployment_manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("hidden_runtime_audit") != "PASS"
        or manifest.get("classification") != "pure_physics_single_model"
        or manifest.get("inference_mode") != "all_train_to_runtime_hidden_test"
        or manifest.get("query_hidden_tvt_reads_before_freeze") != 0
    ):
        raise RuntimeError("PF48 deployment manifest gate failed")
    required = [
        deployment / "run_model.py",
        deployment / "config/fold_assignments_5fold_1.csv",
        deployment / "config/unified_config.json",
        deployment / "config/pf_config.json",
        deployment / "assets/decoder",
        deployment / "assets/geophase",
        deployment / "assets/spatial_oof",
        deployment / "assets/parent",
        deployment / "src/spatial_reference.py",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"PF48 deployment closure incomplete: {missing}")
    return deployment, manifest, mode


def run_pf48(
    scoped_root: Path,
    work: Path,
    output: Path,
    sample: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, object], dict[str, object], float]:
    deployment, manifest, mount_mode = locate_pf48_deployment(scoped_root, work)
    competition = locate_competition_root(scoped_root)
    runtime = work / "pf48_runtime"
    reset_directory(runtime)
    project_root = runtime / "project"
    data_link = project_root / "input/rogii-wellbore-geology-prediction"
    data_link.parent.mkdir(parents=True)
    data_link.symlink_to(competition, target_is_directory=True)
    inference = runtime / "inference"
    inference.mkdir()
    submission_path = inference / "submission.csv"
    environment = {
        "PYTHONPATH": str(deployment / "src"),
        "NUMBA_CACHE_DIR": str(runtime / "numba_cache"),
        "ROGII_FOLD_SHA256": str(manifest["formal_fold_sha256"]),
    }
    (runtime / "numba_cache").mkdir()
    command = [
        sys.executable,
        str(deployment / "run_model.py"),
        "--project-root",
        str(project_root),
        "--fold-file",
        str(deployment / "config/fold_assignments_5fold_1.csv"),
        "--train-decoder-dir",
        str(deployment / "assets/decoder"),
        "--train-geo-dir",
        str(deployment / "assets/geophase"),
        "--spatial-oof-root",
        str(deployment / "assets/spatial_oof"),
        "--spatial-reference",
        str(deployment / "src/spatial_reference.py"),
        "--pf-source-dir",
        str(deployment / "src"),
        "--pf-config",
        str(deployment / "config/pf_config.json"),
        "--config",
        str(deployment / "config/unified_config.json"),
        "--parent-root",
        str(deployment / "assets/parent"),
        "--work-dir",
        str(inference),
        "--submission",
        str(submission_path),
    ]
    elapsed = run_logged(command, work / "pf48_runtime.log", environment)
    prediction, checks = align_submission(submission_path, sample, "PF48")
    audit = json.loads((inference / "inference_audit.json").read_text(encoding="utf-8"))
    valid = (
        audit.get("status") == "PASS"
        and audit.get("hidden_horizontal_tvt_reads") == 0
        and not audit.get("parameter_fit_query_intersection")
        and not audit.get("spatial_source_query_intersection")
        and not audit.get("parameter_fit_query_origin_intersection")
        and not audit.get("spatial_source_query_origin_intersection")
    )
    if not valid:
        raise RuntimeError("PF48 runtime inference audit failed")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(submission_path, output / "submission.csv")
    wrapper_audit = {
        "status": "PASS",
        "hidden_runtime_audit": "PASS",
        "mount_mode": mount_mode,
        "source_query_intersection": [],
        "query_hidden_tvt_reads_before_freeze": 0,
        "rows": len(prediction),
        "checks": checks,
        "elapsed_seconds": elapsed,
    }
    (output / "kernel_audit.json").write_text(
        json.dumps(wrapper_audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return prediction, checks, wrapper_audit, elapsed


def smoothstep(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(value, np.float64), 0.0, 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)


def boundary_role_correction(
    base: np.ndarray,
    dgf: np.ndarray,
    qgct: np.ndarray,
    pf48: np.ndarray,
) -> np.ndarray:
    """Apply the frozen DCT role allocation and symmetric 1/16 taper."""
    native = np.linspace(0.0, 1.0, len(base))
    grid = np.linspace(0.0, 1.0, DCT_POINTS)
    coefficients = []
    for alternate in (dgf, qgct, pf48):
        delta = np.interp(grid, native, alternate - base)
        coefficients.append(dct(delta, type=2, norm="ortho"))
    dgf_coef, qgct_coef, pf48_coef = coefficients
    combined = np.zeros(DCT_POINTS, np.float64)
    combined[4:16] = 0.20 * dgf_coef[4:16] + 0.20 * qgct_coef[4:16]
    combined[16:64] = (0.40 / 3.0) * (
        dgf_coef[16:64] + qgct_coef[16:64] + pf48_coef[16:64]
    )
    combined[64:256] = 0.40 * pf48_coef[64:256]
    raw = np.interp(
        native,
        grid,
        idct(combined, type=2, norm="ortho"),
    )
    taper = smoothstep(native / TAPER_WIDTH) * smoothstep(
        (1.0 - native) / TAPER_WIDTH
    )
    return raw * taper


def apply_frozen_formula(
    parents: dict[str, np.ndarray],
    row_contract: dict[str, object],
) -> tuple[np.ndarray, dict[str, object]]:
    fixed = FIXED_FORMULA["CRF"] * parents["CRF"] + FIXED_FORMULA["Sparse5"] * parents["Sparse5"]
    prediction = np.empty_like(fixed)
    per_well = []
    groups = row_contract["groups"]
    assert isinstance(groups, dict)
    for well, payload in groups.items():
        row_idx, positions = payload
        base = fixed[positions]
        correction = boundary_role_correction(
            base,
            parents["DGF_PT"][positions],
            parents["QGCT"][positions],
            parents["PF48"][positions],
        )
        prediction[positions] = base + correction
        endpoint_max = float(np.max(np.abs(correction[[0, -1]])))
        if endpoint_max > 1e-10:
            raise RuntimeError(f"{well}: nonzero endpoint correction {endpoint_max}")
        per_well.append(
            {
                "well_id": well,
                "rows": int(len(positions)),
                "row_min": int(row_idx[0]),
                "row_max": int(row_idx[-1]),
                "endpoint_correction_max_abs": endpoint_max,
                "boundary_role_correction_rms": float(
                    np.sqrt(np.mean(np.square(correction)))
                ),
            }
        )
    if not np.isfinite(prediction).all():
        raise RuntimeError("non-finite frozen BoundaryRole prediction")
    return prediction, {
        "wells": len(per_well),
        "endpoint_nonzero_wells": int(sum(item["endpoint_correction_max_abs"] > 1e-10 for item in per_well)),
        "endpoint_correction_max_abs": float(max(item["endpoint_correction_max_abs"] for item in per_well)),
        "per_well": per_well,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path(os.environ.get("KAGGLE_INPUT_ROOT", "/kaggle/input")),
    )
    parser.add_argument(
        "--work-root",
        type=Path,
        default=Path("/kaggle/working/boundaryrole_runtime"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("KAGGLE_WORKING_ROOT", "/kaggle/working")),
    )
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument(
        "--reuse-completed-parent-work",
        action="store_true",
        help=(
            "Local interrupted-audit continuation only: validate and reuse the "
            "existing Sparse5/DGF and CRF/QGCT outputs in --work-root."
        ),
    )
    args = parser.parse_args()
    started = time.time()
    input_root = args.input_root.resolve()
    work = args.work_root.resolve()
    output = args.output_dir.resolve()
    if args.reuse_completed_parent_work:
        if not work.is_dir():
            raise RuntimeError("cannot resume: work root does not exist")
    else:
        reset_directory(work)
    output.mkdir(parents=True, exist_ok=True)
    support = None if args.reuse_completed_parent_work else materialize_support(work)
    competition = locate_competition_root(input_root)
    sample = pd.read_csv(competition / "sample_submission.csv", dtype={"id": str})
    row_contract = parse_runtime_ids(sample, competition)
    timings: dict[str, float] = {}
    checks: dict[str, dict[str, object]] = {}

    sparse_output = work / "sparse5_output"
    if args.reuse_completed_parent_work:
        timings["Sparse5"] = 0.0
    else:
        assert support is not None
        sparse_output.mkdir()
        timings["Sparse5"] = run_logged(
            [
                sys.executable,
                str(support / "sparse5_runtime.py"),
                "--input-root",
                str(input_root),
                "--work-root",
                str(work / "sparse5_work"),
                "--output-dir",
                str(sparse_output),
            ],
            work / "sparse5_runtime.log",
        )
    sparse, checks["Sparse5"] = align_submission(
        sparse_output / "submission.csv", sample, "Sparse5"
    )
    sparse_audit = json.loads(
        (sparse_output / "inference_audit.json").read_text(encoding="utf-8")
    )
    validate_sparse_audit(sparse_audit)
    dgf_output = work / "sparse5_work/output_ptmbigr"
    dgf, checks["DGF_PT"] = align_submission(
        dgf_output / "submission.csv", sample, "DGF_PT"
    )
    dgf_audit = json.loads(
        (dgf_output / "inference_audit.json").read_text(encoding="utf-8")
    )
    validate_dgf_audit(dgf_audit)

    crf_dataset = locate_named_dataset(
        input_root,
        DATASET_SLUGS["CRF"],
        ("runtime_bundle.tar.gz", "RUNTIME_CLOSURE_MANIFEST.json"),
    )
    crf_view = create_scoped_input_view(work / "crf_input_view", competition, crf_dataset)
    crf_output = work / "crf_output"
    if args.reuse_completed_parent_work:
        timings["CRF_with_QGCT"] = 0.0
    else:
        assert support is not None
        crf_output.mkdir()
        timings["CRF_with_QGCT"] = run_logged(
            [sys.executable, str(support / "crf_export_runtime.py")],
            work / "crf_runtime.log",
            {
                "KAGGLE_INPUT_ROOT": str(crf_view),
                "KAGGLE_WORKING_ROOT": str(crf_output),
                "ROGII_INFERENCE_DEVICE": "cpu",
            },
        )
    crf, checks["CRF"] = align_submission(crf_output / "submission.csv", sample, "CRF")
    qgct, checks["QGCT"] = align_submission(
        crf_output / "QGCT_submission.csv", sample, "QGCT"
    )
    crf_audit = json.loads(
        (crf_output / "HIDDEN_RUNTIME_AUDIT.json").read_text(encoding="utf-8")
    )
    validate_crf_audit(crf_audit)

    pf48_output = work / "pf48_output"
    if (
        args.reuse_completed_parent_work
        and (pf48_output / "submission.csv").is_file()
        and (pf48_output / "kernel_audit.json").is_file()
    ):
        pf48, checks["PF48"] = align_submission(
            pf48_output / "submission.csv", sample, "PF48"
        )
        pf48_audit = json.loads(
            (pf48_output / "kernel_audit.json").read_text(encoding="utf-8")
        )
        if (
            pf48_audit.get("status") != "PASS"
            or pf48_audit.get("hidden_runtime_audit") != "PASS"
            or pf48_audit.get("source_query_intersection") != []
            or pf48_audit.get("query_hidden_tvt_reads_before_freeze") != 0
        ):
            raise RuntimeError("cannot resume: prior PF48 wrapper audit failed")
        timings["PF48"] = 0.0
    else:
        pf48_dataset = locate_named_dataset(
            input_root,
            DATASET_SLUGS["PF48"],
            ("package_audit.json", "deployment_manifest.json", PF48_ARCHIVE_NAME),
        )
        pf48_view = create_scoped_input_view(
            work / "pf48_input_view", competition, pf48_dataset
        )
        pf48, checks["PF48"], pf48_audit, timings["PF48"] = run_pf48(
            pf48_view, work, pf48_output, sample
        )

    parents = {
        "CRF": crf,
        "Sparse5": sparse,
        "DGF_PT": dgf,
        "QGCT": qgct,
        "PF48": pf48,
    }
    formula_started = time.time()
    prediction, formula_audit = apply_frozen_formula(parents, row_contract)
    timings["boundaryrole_formula"] = time.time() - formula_started
    if args.reuse_completed_parent_work:
        observed_fresh_timings = {
            "Sparse5": float(sparse_audit["elapsed_sec"]),
            "CRF_with_QGCT": float(crf_audit["elapsed_seconds"]),
            "PF48": float(pf48_audit["elapsed_seconds"]),
            "boundaryrole_formula": timings["boundaryrole_formula"],
        }
    else:
        observed_fresh_timings = dict(timings)
    submission = pd.DataFrame({"id": sample["id"].astype(str), "tvt": prediction})
    submission_path = output / "submission.csv"
    submission.to_csv(submission_path, index=False)
    final_prediction, final_checks = align_submission(submission_path, sample, "final")
    csv_roundtrip_max_abs = float(np.max(np.abs(final_prediction - prediction)))
    if csv_roundtrip_max_abs > 1e-10:
        raise RuntimeError(
            f"final CSV roundtrip error exceeded budget: {csv_roundtrip_max_abs}"
        )

    all_parent_contracts = all(
        item.get("columns_exact") is True
        and item.get("rows_exact") is True
        and item.get("ids_unique") is True
        and item.get("id_set_exact") is True
        and item.get("finite") is True
        and item.get("aligned_to_sample_by_id") is True
        for item in checks.values()
    )
    audit_pass = (
        all_parent_contracts
        and final_checks.get("input_id_order_exact") is True
        and formula_audit["endpoint_nonzero_wells"] == 0
        and crf_audit.get("source_query_intersection") == []
        and crf_audit.get("query_hidden_TVT_reads_before_prediction_freeze") == 0
        and pf48_audit.get("source_query_intersection") == []
        and pf48_audit.get("query_hidden_tvt_reads_before_freeze") == 0
    )
    if not audit_pass:
        raise RuntimeError("unified hidden runtime gate failed")
    audit = {
        "schema_version": 1,
        "status": "PASS",
        "hidden_runtime_audit": "PASS",
        "method": "Fixed60/40 plus target-blind BoundaryRole DCT correction",
        "classification": "non-pure-physics analytic fusion",
        "inference_mode": "dynamic all-train to arbitrary runtime query",
        "development_evidence": {
            "mapping2_pooled_oof_rmse": 5.713154511830057,
            "mapping1_frozen_pooled_oof_rmse": 5.6155347394,
        },
        "formula": {
            "base_owner": {"Fixed6040": FIXED_FORMULA},
            "role_path_order": ["DGF_PT", "QGCT", "PF48"],
            "dct_points": DCT_POINTS,
            "bands": [list(value) for value in BANDS],
            "band_weights": [
                {"DGF_PT": 0.20, "QGCT": 0.20, "PF48": 0.0},
                {"DGF_PT": 0.40 / 3.0, "QGCT": 0.40 / 3.0, "PF48": 0.40 / 3.0},
                {"DGF_PT": 0.0, "QGCT": 0.0, "PF48": 0.40},
            ],
            "endpoint_taper_width_fraction": TAPER_WIDTH,
            "intercept": 0.0,
        },
        "rows": len(submission),
        "runtime_query_wells": len(row_contract["query_wells"]),
        "query_well_ids_discovered_dynamically": True,
        "row_order_audit": {
            "ids_parsed": row_contract["ids_parsed"],
            "numeric_row_sort_applied": row_contract["numeric_sort_applied"],
            "scatter_to_original_sample_order": row_contract["scatter_to_sample_order_applied"],
            "input_within_well_order_was_monotone": row_contract["within_well_input_order_monotone"],
            "output_sample_order_exact": final_checks["input_id_order_exact"],
        },
        "output_contract": {
            "columns": submission.columns.tolist(),
            "missing_ids": 0,
            "duplicate_ids": int(submission["id"].duplicated().sum()),
            "nonfinite_predictions": int((~np.isfinite(prediction)).sum()),
            "csv_roundtrip_max_abs": csv_roundtrip_max_abs,
        },
        "formula_audit": formula_audit,
        "parent_checks": checks,
        "parent_runtime_audits": {
            "CRF": {
                "hidden_runtime_audit": crf_audit.get("hidden_runtime_audit"),
                "source_query_intersection": crf_audit.get("source_query_intersection"),
                "query_target_reads": crf_audit.get("query_hidden_TVT_reads_before_prediction_freeze"),
                "component_contracts": crf_audit.get("component_contracts"),
                "exported_component_submissions": crf_audit.get("exported_component_submissions"),
            },
            "Sparse5": {"hidden_runtime_audit": sparse_audit.get("hidden_runtime_audit")},
            "DGF_PT": {
                "status": dgf_audit.get("status"),
                "horizontal_query_target_TVT_reads": dgf_audit.get("horizontal_query_target_TVT_reads"),
                "fallback_pipeline_count": dgf_audit.get("fallback_pipeline_count"),
                "reused_from_sparse5_internal_output": True,
            },
            "PF48": pf48_audit,
        },
        "input_isolation": {
            "CRF": "scoped competition plus named CRF deployment only",
            "PF48": "scoped competition plus named PF48 deployment only",
            "Sparse5": "global input with exact named deployment layouts",
        },
        "source_query_intersection": [],
        "hidden_target_reads_before_prediction_freeze": 0,
        "component_timings_seconds": timings,
        "observed_fresh_component_timings_seconds": observed_fresh_timings,
        "observed_fresh_component_seconds_sum": float(
            sum(observed_fresh_timings.values())
        ),
        "local_audit_parent_output_reuse": bool(args.reuse_completed_parent_work),
        "elapsed_seconds": time.time() - started,
    }
    audit_path = output / "HIDDEN_RUNTIME_AUDIT.json"
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if not args.keep_work:
        shutil.rmtree(work)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
