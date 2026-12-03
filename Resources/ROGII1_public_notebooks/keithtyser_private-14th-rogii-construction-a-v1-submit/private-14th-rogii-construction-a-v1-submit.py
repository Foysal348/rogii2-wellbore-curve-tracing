"""Run the exact HIERARCHICAL_SCALE_STACK d96-only complete-five recipe on the hidden test.

For every outer fold the notebook rebuilds the frozen ABS_FRAME_ROW_XGB_V1 path,
applies that fold's exact ABS_FRAME_WELL_GATE_V2 model and threshold to obtain
``pG``, and then adds the fold's exact d96 coefficient times
``(W96 block16 prediction - W48 block16 prediction)``.  The five held-fold
formulas are averaged into one submission.

Verified complete-five grouped whole-well pooled-row CV: 6.317398056417626.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

OLD_DATASET_SLUG = "rogii-deployable-6564842-checkpoints"
NEW_DATASET_SLUG = "rogii-current-best-6405197-kh-checkpoints"
ROW_DATASET_SLUG = "rogii-abs-frame-row-xgb-v1-artifacts"
SCALE_DATASET_SLUG = "rogii-unet-scale-d96-v1-checkpoints"
SEED_DATASET_SLUG = "rogii-w64-seed-checkpoints-v1"
HIERARCHY_DATASET_SLUG = "rogii-hierarchical-d96-v1-artifacts"
COMPETITION_SLUG = "rogii-wellbore-geology-prediction"

RAW_COMPONENTS = {
    "trajectory_d": [f"trajectory_d_f{fold}.pt" for fold in range(5)],
    "trajectory_e": [f"trajectory_e_f{fold}.pt" for fold in range(5)],
    "trajectory_f": [f"trajectory_f_f{fold}.pt" for fold in range(5)],
    "shifted_path_rank": [f"shifted_path_rank_f{fold}.pt" for fold in range(5)],
}
NEW_COMPONENTS = {
    "trajectory_k": [f"trajectory_k_f{fold}.pt" for fold in range(5)],
    "trajectory_h": [f"trajectory_h_f{fold}.pt" for fold in range(5)],
}
MEMBER_ORDER = tuple(RAW_COMPONENTS) + tuple(NEW_COMPONENTS)
FOLD_P0_WEIGHTS = np.asarray(
    [
        [0.15315338137491674, 0.1533337248139087, 0.15266119962757754, 0.1545255407910044, 0.2077219972084422, 0.1786041561841503],
        [0.1430468931522956, 0.14012495935259958, 0.14195062051938281, 0.14202458218063893, 0.21561311495003005, 0.217239829845053],
        [0.1474601169555461, 0.1452916318055877, 0.1464437183861102, 0.14650401602288898, 0.27236726283640417, 0.1419332539934628],
        [0.17485738758361324, 0.17069144039644385, 0.17297581652886757, 0.17104047064034447, 0.1928331550127476, 0.1176017298379831],
        [0.15138506983277691, 0.14942118875112154, 0.15178587946216063, 0.15239068042698595, 0.20787772023217127, 0.1871394612947836],
    ],
    dtype=np.float64,
)

# The stack fits its ridge on the RMS-standardized d96 direction and applies
# ``(direction / scale) @ coefficient``.  The per-unit coefficient actually
# applied to the raw ``p96_block16 - p48_block16`` difference is therefore the
# recorded ``raw_coefficients`` entry; the recorded ``coefficients`` entry is
# that value multiplied by the training scale.  Both are pinned here and the
# identity is asserted before any prediction is written.
D96_RAW_COEFFICIENTS = np.asarray(
    [
        -0.1093188114069347,
        -0.12686471856525391,
        -0.15076202114873793,
        -0.123179643264978,
        -0.16619497445033646,
    ],
    dtype=np.float64,
)
D96_TRAINING_SCALES = np.asarray(
    [
        3.864223561132983,
        3.970006087638737,
        4.077082182436846,
        3.947262082807194,
        4.028776457705503,
    ],
    dtype=np.float64,
)
# ---------------------------------------------------------------------------
# CONSTRUCTION A: seed-averaged W64 direction on the frozen d96 stack.
#
# CONVENTION WARNING - READ BEFORE EDITING.
# These coefficients are ALREADY per-unit on the raw direction and are applied
# AS-IS.  Do NOT divide them by any training scale.  This is the OPPOSITE of the
# d96 term above, which is stored standardized and divided by D96_TRAINING_SCALES.
# The two terms in this file intentionally use different conventions because each
# matches its own frozen receipt.  Verified to 8.9e-16 against the CV artifact.
W64_SEED_RAW_COEFFICIENTS = np.asarray(
    [
        0.5007379684368618,
        0.5157006509833785,
        0.3918960665114016,
        0.3403288634311634,
        0.43532008639692366,
    ],
    dtype=np.float64,
)
# Frozen roster: seed directory names contributing to each fold's mean.
W64_SEED_ROSTER = {
    0: ("seed20260729", "seed20260805", "seed20260806", "seed20260807"),
    1: ("seed20260729", "seed20260806"),
    2: ("seed20260729", "seed20260805", "seed20260806", "seed20260807"),
    3: ("seed20260729", "seed20260806"),
    4: ("seed20260729", "seed20260805", "seed20260806", "seed20260807"),
}
W64_FROZEN_CV = 6.2517778659407615


def build_seed_manifest(root: Path, schema: str) -> dict:
    """Manifest of the frozen W64 seed checkpoints, reusing the scale schema."""
    entries = []
    for fold, seeds in sorted(W64_SEED_ROSTER.items()):
        for seed in seeds:
            directory = Path(root) / seed / "width64" / f"run_fold{fold}"
            checkpoint = directory / "best.pt"
            run_config = directory / "run_config.json"
            for required in (checkpoint, run_config):
                if not required.is_file():
                    raise FileNotFoundError(f"missing seed artifact: {required}")
            configured = json.loads(run_config.read_text(encoding="utf-8"))["args"]
            if int(configured.get("width", 0)) != 64 or int(configured.get("fold", -1)) != fold:
                raise ValueError(f"seed run_config width/fold differ from layout: {run_config}")
            if int(configured.get("block_size", 0)) != 16:
                raise ValueError(f"seed run_config block size differs: {run_config}")
            entries.append(
                {
                    "id": f"{seed}_w64_f{fold}",
                    "width": 64,
                    "fold": int(fold),
                    "cost_weight": (64 / 32.0) ** 2,
                    "path": str(checkpoint),
                    "run_config": str(run_config),
                }
            )
    if len(entries) != sum(len(v) for v in W64_SEED_ROSTER.values()):
        raise ValueError("seed manifest is incomplete")
    return {"schema": schema, "checkpoints": entries}


def load_seed_mean(work_dir: Path, fold: int, expected_ids: np.ndarray, read_column) -> np.ndarray:
    """Mean of this fold's frozen seed predictions, accumulated in float64."""
    seeds = W64_SEED_ROSTER[fold]
    total = None
    for seed in seeds:
        identifier = f"{seed}_w64_f{fold}"
        values = read_column(
            Path(work_dir) / f"checkpoint_{identifier}.csv", identifier, expected_ids
        )
        total = values.astype(np.float64) if total is None else total + values.astype(np.float64)
    mean = total / float(len(seeds))
    if not np.isfinite(mean).all():
        raise ValueError(f"fold {fold}: seed mean is non-finite")
    return mean


D96_STANDARDIZED_COEFFICIENTS = np.asarray(
    [
        -0.42243232671373016,
        -0.5036537050106331,
        -0.6146691502136864,
        -0.4862223352335642,
        -0.6695624004544831,
    ],
    dtype=np.float64,
)

TRAINING_SOURCE_ROLES = {
    "entrypoint": "scripts/train_tucker_unet.py",
    "model": "src/rogii_research/tucker_unet.py",
    "trajectory_refiner": "src/rogii_research/trajectory_refiner.py",
}

TARGET_COMPLETE_FIVE_CV_RMSE = 6.317398056417626
GATE_V2_COMPLETE_FIVE_CV_RMSE = 6.33580979048882
ROW_XGB_COMPLETE_FIVE_CV_RMSE = 6.342853397572065
INCUMBENT_COMPLETE_FIVE_CV_RMSE = 6.405196849625753
STACK_PREDICTION_SHA256 = "ff433a4f18b71e47c02feda25badf6b94142fee60b64f6d31f9f38bbd38640da"
STACK_MANIFEST_SHA256 = "92560ed5d03f5273053a9354170d898e3eefa2d786de16d8f7c7f92fa1855c2d"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_dir(slug: str, marker: str) -> Path:
    direct = Path("/kaggle/input") / slug
    if direct.is_dir() and (direct / marker).is_file():
        return direct
    candidates = sorted(
        {
            path.parent
            for path in Path("/kaggle/input").rglob(marker)
            if slug in str(path.parent)
        }
    )
    if len(candidates) != 1:
        top_level = sorted(str(path) for path in Path("/kaggle/input").iterdir())
        raise FileNotFoundError(
            f"cannot resolve input {slug} with marker {marker}: "
            f"candidates={candidates}, top_level={top_level}"
        )
    return candidates[0]


def verify_manifest(root: Path, manifest_path: Path) -> None:
    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"empty SHA256 manifest: {manifest_path}")
    for line in lines:
        expected, relative = line.split("  ", 1)
        path = Path(root) / relative
        observed = sha256(path)
        if observed != expected:
            raise ValueError(f"SHA256 mismatch for {path}: {observed} != {expected}")


def source_tree(weights: Path) -> Path:
    candidates = [weights / "repo_source", weights / "repo_source" / "repo_source"]
    matches = [
        path
        for path in candidates
        if (path / "scripts" / "train_tucker_unet.py").is_file()
    ]
    if len(matches) != 1:
        raise FileNotFoundError(f"cannot resolve repo source tree: {matches}")
    return matches[0]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def infer(
    python: str,
    repo: Path,
    competition: Path,
    weights: Path,
    names: list[str],
    output: Path,
) -> None:
    command = [
        python,
        str(repo / "scripts" / "infer_tucker_unet_test.py"),
        "--repo",
        str(repo),
        "--data-root",
        str(competition),
        "--sample-submission",
        str(competition / "sample_submission.csv"),
    ]
    for name in names:
        command.extend(["--checkpoint", str(weights / name)])
    command.extend(
        [
            "--output-dir",
            str(output),
            "--device",
            "cuda",
            "--decode-temperature",
            "2.0",
            "--purpose",
            "candidate",
        ]
    )
    subprocess.run(command, check=True)


def load_component(path: Path, expected_ids: np.ndarray) -> np.ndarray:
    frame = pd.read_csv(path, dtype={"id": str})
    expected_columns = ["id"] + [f"checkpoint_{fold}" for fold in range(5)] + ["tvt"]
    if list(frame.columns) != expected_columns:
        raise ValueError(f"unexpected component columns in {path}: {list(frame.columns)}")
    if frame["id"].duplicated().any():
        raise ValueError(f"duplicate component IDs in {path}")
    ids = frame["id"].to_numpy(dtype=str)
    if not np.array_equal(ids, expected_ids):
        raise ValueError(f"component IDs or order differ in {path}")
    values = frame[[f"checkpoint_{fold}" for fold in range(5)]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite component prediction in {path}")
    return values


def parse_sample(sample: pd.DataFrame) -> pd.DataFrame:
    parsed = sample["id"].str.rsplit("_", n=1, expand=True)
    if parsed.shape[1] != 2:
        raise ValueError("sample IDs do not encode well_id and row_index")
    contract = pd.DataFrame(
        {
            "sample_position": np.arange(len(sample), dtype=np.int64),
            "well_id": parsed[0].astype(str),
            "row_index": pd.to_numeric(parsed[1], errors="raise").astype(np.int64),
        }
    )
    if contract[["well_id", "row_index"]].duplicated().any():
        raise ValueError("sample row keys are duplicated")
    return contract


def load_booster(row_artifacts: Path, fold: int, metadata: dict, feature_names: list[str]):
    booster = xgb.Booster()
    model_format = "json"
    try:
        booster.load_model(row_artifacts / f"row_xgb_fold{fold}.json")
    except Exception as error:  # noqa: BLE001 - the UBJ copy is the documented fallback
        print(json.dumps({"fold": fold, "json_load_error": repr(error)}), flush=True)
        booster.load_model(row_artifacts / f"row_xgb_fold{fold}.ubj")
        model_format = "ubj"
    best_iteration = int(metadata["folds"][str(fold)]["best_iteration"])
    if booster.num_features() != len(feature_names):
        raise ValueError(f"fold {fold}: model feature count differs")
    if booster.feature_names != feature_names:
        raise ValueError(f"fold {fold}: model feature names differ")
    if int(booster.best_iteration) != best_iteration:
        raise ValueError(f"fold {fold}: best iteration differs")
    return booster, best_iteration, model_format


def build_fold_features(
    *,
    fold: int,
    p0: np.ndarray,
    component_values: dict[str, np.ndarray],
    contract: pd.DataFrame,
    competition: Path,
    feature_names: list[str],
    v1,
) -> np.ndarray:
    matrix = np.empty((len(contract), len(feature_names)), dtype=np.float32)
    filled = np.zeros(len(contract), dtype=bool)
    for well_number, (well_id, rows_frame) in enumerate(
        contract.groupby("well_id", sort=False, observed=True), start=1
    ):
        positions = rows_frame["sample_position"].to_numpy(np.int64)
        row_index = rows_frame["row_index"].to_numpy(np.int64)
        horizontal = pd.read_csv(
            competition / "test" / f"{well_id}__horizontal_well.csv",
            usecols=["MD", "X", "Y", "Z", "GR", "TVT_input"],
        )
        typewell = pd.read_csv(
            competition / "test" / f"{well_id}__typewell.csv", usecols=["TVT", "GR"]
        )
        tvt_input = pd.to_numeric(horizontal["TVT_input"], errors="coerce").to_numpy(np.float64)
        missing = np.flatnonzero(~np.isfinite(tvt_input))
        if len(missing) == 0:
            raise ValueError(f"{well_id}: no hidden suffix")
        cut = int(missing[0])
        total = len(horizontal)
        expected_rows = np.arange(cut, total, dtype=np.int64)
        if not np.array_equal(row_index, expected_rows):
            raise ValueError(f"{well_id}: sample rows differ from natural suffix")
        starts = np.arange(cut, total, 16, dtype=np.int64)
        stops = np.minimum(starts + 16, total)
        centers = 0.5 * (starts + stops - 1.0)
        anchor_tvt = float(tvt_input[cut - 1])
        decoded = np.zeros((len(MEMBER_ORDER), v1.HISTORY_COLUMNS + len(centers)), dtype=np.float32)
        suffix_axis = np.arange(cut, total, dtype=np.float64)
        for member_index, member in enumerate(MEMBER_ORDER):
            path = component_values[member][positions, fold]
            decoded[member_index, v1.HISTORY_COLUMNS :] = (
                np.interp(centers, suffix_axis, path) - anchor_tvt
            ).astype(np.float32)
        raw = {
            "well_id": str(well_id),
            "cut": cut,
            "position_mask": torch.cat(
                (torch.zeros(v1.HISTORY_COLUMNS), torch.ones(len(centers)))
            ),
            "decoded_member_path": torch.from_numpy(decoded),
            "member_labels": MEMBER_ORDER,
            "anchor_tvt": anchor_tvt,
            "block_size": 16,
        }
        incumbent = pd.DataFrame(
            {
                "row_index": row_index,
                "nested_candidate_prediction": p0[positions],
            }
        )
        block, names = v1.build_well_block(
            horizontal=horizontal,
            typewell=typewell,
            raw=raw,
            incumbent=incumbent,
        )
        if list(names) != feature_names:
            raise ValueError(f"{well_id}: feature names differ")
        matrix[positions] = block
        filled[positions] = True
        if well_number % 100 == 0:
            print(json.dumps({"stage": "features", "fold": fold, "wells": well_number}), flush=True)
    if not filled.all() or not np.isfinite(matrix).all():
        raise ValueError(f"fold {fold}: feature matrix is incomplete or non-finite")
    return matrix


def stats(values: np.ndarray) -> dict[str, float]:
    return {
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "standard_deviation": float(values.std()),
    }


def stack_fold(
    *,
    fold: int,
    gate_prediction: np.ndarray,
    p48_block16: np.ndarray,
    p96_block16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one held fold of the frozen d96 stack and return (stacked, direction)."""
    if fold not in range(5):
        raise ValueError(f"unknown outer fold: {fold}")
    gate_prediction = np.asarray(gate_prediction, dtype=np.float64)
    p48_block16 = np.asarray(p48_block16, dtype=np.float64)
    p96_block16 = np.asarray(p96_block16, dtype=np.float64)
    if gate_prediction.shape != p48_block16.shape or gate_prediction.shape != p96_block16.shape:
        raise ValueError(f"fold {fold}: scale prediction rows differ from the gate path")
    direction = p96_block16 - p48_block16
    stacked = gate_prediction + D96_RAW_COEFFICIENTS[fold] * direction
    if not np.isfinite(stacked).all():
        raise ValueError(f"fold {fold}: stacked prediction is non-finite")
    return stacked, direction


def check_recipe_constants() -> None:
    if not np.allclose(
        D96_RAW_COEFFICIENTS * D96_TRAINING_SCALES,
        D96_STANDARDIZED_COEFFICIENTS,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("d96 raw coefficients and training scales do not reproduce the record")
    if not np.allclose(FOLD_P0_WEIGHTS.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("fold p0 weights do not sum to one")
    if len(MEMBER_ORDER) != FOLD_P0_WEIGHTS.shape[1]:
        raise ValueError("member order and fold weight width differ")


def main() -> None:
    check_recipe_constants()

    old_weights = input_dir(OLD_DATASET_SLUG, "source_sha256.txt")
    new_weights = input_dir(NEW_DATASET_SLUG, "deployment_recipe.json")
    row_artifacts = input_dir(ROW_DATASET_SLUG, "artifact_sha256.txt")
    scale_weights = input_dir(SCALE_DATASET_SLUG, "checkpoint_sha256.txt")
    seed_weights = input_dir(SEED_DATASET_SLUG, "checkpoint_sha256.txt")
    hierarchy = input_dir(HIERARCHY_DATASET_SLUG, "d96_recipe.json")
    competition = input_dir(COMPETITION_SLUG, "sample_submission.csv")
    working = Path("/kaggle/working")
    repo = working / "repo"
    scale_repo = working / "scale_repo"
    components = working / "components"
    scale_work = working / "scale_checkpoints"

    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU is unavailable")
    device_count = int(torch.cuda.device_count())
    if repo.exists() or components.exists() or scale_repo.exists() or scale_work.exists():
        raise FileExistsError("working output already exists")

    verify_manifest(old_weights, old_weights / "checkpoint_sha256.txt")
    verify_manifest(new_weights, new_weights / "checkpoint_sha256.txt")
    verify_manifest(row_artifacts, row_artifacts / "artifact_sha256.txt")
    verify_manifest(scale_weights, scale_weights / "checkpoint_sha256.txt")
    verify_manifest(seed_weights, seed_weights / "checkpoint_sha256.txt")
    verify_manifest(hierarchy, hierarchy / "artifact_sha256.txt")

    recipe = json.loads((hierarchy / "d96_recipe.json").read_text())
    if recipe["target_complete_five_cv_rmse"] != TARGET_COMPLETE_FIVE_CV_RMSE:
        raise ValueError("uploaded recipe CV differs from notebook constant")
    if recipe["stack_prediction_sha256"] != STACK_PREDICTION_SHA256:
        raise ValueError("uploaded recipe prediction SHA256 differs")
    if recipe["stack_manifest_sha256"] != STACK_MANIFEST_SHA256:
        raise ValueError("uploaded recipe manifest SHA256 differs")
    for label, constant in (
        ("applied_coefficients", D96_RAW_COEFFICIENTS),
        ("training_scales", D96_TRAINING_SCALES),
        ("recorded_coefficients", D96_STANDARDIZED_COEFFICIENTS),
    ):
        uploaded = np.asarray(recipe["d96"][label], dtype=np.float64)
        if uploaded.shape != constant.shape or not np.allclose(uploaded, constant, rtol=0.0, atol=1e-15):
            raise ValueError(f"uploaded d96 {label} differ from notebook constants")

    fold_recipe = json.loads((row_artifacts / "fold_p0_weights.json").read_text())
    if tuple(fold_recipe["member_order"]) != MEMBER_ORDER:
        raise ValueError("uploaded member order differs from notebook constants")
    uploaded_weights = np.asarray(fold_recipe["weights"], dtype=np.float64)
    if uploaded_weights.shape != FOLD_P0_WEIGHTS.shape or not np.allclose(
        uploaded_weights, FOLD_P0_WEIGHTS, rtol=0.0, atol=1e-15
    ):
        raise ValueError("uploaded fold p0 weights differ from notebook constants")
    model_metadata = json.loads((row_artifacts / "model_metadata.json").read_text())
    if model_metadata["features"] != 143:
        raise ValueError("uploaded feature count differs")
    if model_metadata["complete_five_raw_rmse"] != ROW_XGB_COMPLETE_FIVE_CV_RMSE:
        raise ValueError("uploaded honest CV differs from notebook constant")
    feature_names = json.loads((row_artifacts / "feature_names.json").read_text())
    if len(feature_names) != model_metadata["features"]:
        raise ValueError("feature metadata differs")

    # ``scale_inference`` starts its two-GPU shards with the spawn context, and a
    # spawned child re-imports the target's module *by name* while unpickling.
    # ``multiprocessing`` copies the parent ``sys.path`` into that child, so the
    # module directory has to be importable here; loading it only from an
    # absolute file path makes every child die with ModuleNotFoundError before it
    # can run a single checkpoint.
    code_directory = str(hierarchy / "code")
    if code_directory not in sys.path:
        sys.path.insert(0, code_directory)
    gate_deploy = load_module("gate_deploy", hierarchy / "code" / "gate_deploy.py")
    scale_inference = load_module("scale_inference", hierarchy / "code" / "scale_inference.py")
    gate_bundle = gate_deploy.load_gate_bundle(hierarchy / "gate_models")
    if [gate_bundle.thresholds[fold] for fold in range(5)] != list(recipe["gate_v2"]["thresholds"]):
        raise ValueError("uploaded gate thresholds differ from the recipe")

    source = source_tree(old_weights)
    shutil.copytree(source, repo)
    verify_manifest(working, old_weights / "source_sha256.txt")
    shutil.copy2(row_artifacts / "q3d_features.py", repo / "src" / "rogii_research" / "q3d_features.py")
    vendor = repo / "src" / "rogii_research" / "vendor"
    vendor.mkdir(parents=True, exist_ok=True)
    shutil.copy2(row_artifacts / "vendor_init.py", vendor / "__init__.py")
    shutil.copy2(
        row_artifacts / "wellbore_tortuosity.py", vendor / "wellbore_tortuosity.py"
    )
    sys.path.insert(0, str(repo / "src"))
    v1 = load_module("abs_frame_row_xgb_v1", row_artifacts / "run_abs_frame_row_xgb_v1.py")
    if tuple(v1.MEMBERS) != MEMBER_ORDER:
        raise ValueError("feature builder member order differs")

    shutil.copytree(hierarchy / "scale_repo", scale_repo)
    for role, relative in TRAINING_SOURCE_ROLES.items():
        observed = sha256(scale_repo / relative)
        if observed != recipe["scale_models"]["training_source_sha256"][role]:
            raise ValueError(f"scale source {role} differs from the training source: {observed}")

    python = sys.executable
    for member, names in RAW_COMPONENTS.items():
        infer(python, repo, competition, old_weights, names, components / member)
    for member, names in NEW_COMPONENTS.items():
        infer(python, repo, competition, new_weights, names, components / member)

    scale_manifest = scale_inference.build_manifest(scale_weights)
    scale_arguments = {
        "manifest": scale_manifest,
        "repo": scale_repo,
        "data_root": competition,
        "sample_submission": competition / "sample_submission.csv",
        "canonical": scale_repo / "scripts" / "infer_tucker_unet_test.py",
        # The corrected worker: canonical no-grad bfloat16 decode.  The approved
        # deployment/infer_one_checkpoint.py stays in the dataset for the record
        # but its fp16 override is not usable (see the module docstring).
        "worker": hierarchy / "code" / "infer_one_checkpoint_canonical.py",
        "work_dir": scale_work,
    }
    scale_fallback: str | None = None
    try:
        scale_receipt = scale_inference.run(**scale_arguments, device_count=device_count)
    except Exception as error:  # the sequential path is the documented fallback
        if device_count < 2:
            raise
        # Every checkpoint is re-run from scratch on ``cuda:0`` and each output is
        # re-validated for schema, row order, and finiteness, so the fallback
        # produces the same numbers as the two-GPU shards.
        scale_fallback = repr(error)
        print(json.dumps({"stage": "scale_inference_fallback", "error": scale_fallback}), flush=True)
        shutil.rmtree(scale_work, ignore_errors=True)
        scale_receipt = scale_inference.run(**scale_arguments, device_count=1)
    print(json.dumps({"stage": "scale_inference", **scale_receipt["plan"]}), flush=True)

    seed_work = scale_work.parent / "seed_work"
    seed_manifest = build_seed_manifest(seed_weights, scale_inference.SCHEMA)
    seed_arguments = dict(scale_arguments)
    seed_arguments["manifest"] = seed_manifest
    seed_arguments["work_dir"] = seed_work
    seed_fallback: str | None = None
    try:
        seed_receipt = scale_inference.run(**seed_arguments, device_count=device_count)
    except Exception as error:
        if device_count < 2:
            raise
        seed_fallback = repr(error)
        print(json.dumps({"stage": "seed_inference_fallback", "error": seed_fallback}), flush=True)
        shutil.rmtree(seed_work, ignore_errors=True)
        seed_receipt = scale_inference.run(**seed_arguments, device_count=1)
    print(json.dumps({"stage": "seed_inference", **seed_receipt["plan"]}), flush=True)

    sample = pd.read_csv(competition / "sample_submission.csv", dtype={"id": str})
    if list(sample.columns) != ["id", "tvt"] or sample["id"].duplicated().any():
        raise ValueError("invalid sample-submission schema or IDs")
    expected_ids = sample["id"].to_numpy(dtype=str)
    contract = parse_sample(sample)
    component_values = {
        name: load_component(components / name / "checkpoint_predictions.csv.gz", expected_ids)
        for name in MEMBER_ORDER
    }
    print(json.dumps({"xgboost": xgb.__version__, "rows": len(sample)}), flush=True)

    fold_predictions = np.empty((len(sample), 5), dtype=np.float64)
    p0_predictions = np.empty((len(sample), 5), dtype=np.float64)
    pg_predictions = np.empty((len(sample), 5), dtype=np.float64)
    model_formats: dict[str, str] = {}
    fold_receipts: list[dict[str, object]] = []
    for fold in range(5):
        member_matrix = np.column_stack(
            [component_values[member][:, fold] for member in MEMBER_ORDER]
        )
        p0 = member_matrix @ FOLD_P0_WEIGHTS[fold]
        del member_matrix
        if not np.isfinite(p0).all():
            raise ValueError(f"fold {fold}: p0 is non-finite")
        p0_predictions[:, fold] = p0
        features = build_fold_features(
            fold=fold,
            p0=p0,
            component_values=component_values,
            contract=contract,
            competition=competition,
            feature_names=feature_names,
            v1=v1,
        )
        booster, best_iteration, model_format = load_booster(
            row_artifacts, fold, model_metadata, feature_names
        )
        matrix = xgb.DMatrix(
            features,
            feature_names=feature_names,
            base_margin=p0.astype(np.float32),
        )
        prediction = booster.predict(matrix, iteration_range=(0, best_iteration + 1))
        prediction = np.asarray(prediction, dtype=np.float64)
        if prediction.shape != p0.shape or not np.isfinite(prediction).all():
            raise ValueError(f"fold {fold}: XGBoost prediction differs or is non-finite")
        del matrix, booster

        gate_matrix, gate_well_ids = gate_deploy.build_gate_matrix(
            data_root=competition,
            contract=contract,
            p0=p0,
            xgb_prediction=prediction,
            row_features=features,
            row_feature_names=feature_names,
            gate_feature_names=gate_bundle.feature_names,
        )
        del features
        probability, use_xgb = gate_deploy.gate_decisions(gate_bundle, fold, gate_matrix)
        del gate_matrix
        gated = gate_deploy.gated_row_prediction(
            contract=contract,
            well_ids=gate_well_ids,
            use_xgb=use_xgb,
            p0=p0,
            xgb_prediction=prediction,
        )
        pg_predictions[:, fold] = gated

        p48, p96 = scale_inference.load_fold_pair(scale_work, fold, expected_ids)
        stacked, direction = stack_fold(
            fold=fold, gate_prediction=gated, p48_block16=p48, p96_block16=p96
        )
        seed_mean = load_seed_mean(
            seed_work, fold, expected_ids, scale_inference.read_checkpoint_column
        )
        # RAW coefficient, applied as-is.  See the CONVENTION WARNING above.
        dwavg_direction = seed_mean - gated
        stacked = stacked + W64_SEED_RAW_COEFFICIENTS[fold] * dwavg_direction
        if not np.isfinite(stacked).all():
            raise ValueError(f"fold {fold}: construction A prediction is non-finite")
        fold_predictions[:, fold] = stacked
        model_formats[str(fold)] = model_format
        fold_receipts.append(
            {
                "fold": fold,
                "best_iteration": best_iteration,
                "model_format": model_format,
                "gate_threshold": gate_bundle.thresholds[fold],
                "gate_selected_wells": int(np.sum(use_xgb)),
                "gate_wells": len(use_xgb),
                "gate_probability": stats(probability),
                "d96_applied_coefficient": float(D96_RAW_COEFFICIENTS[fold]),
                "d96_direction": stats(direction),
                "p0": stats(p0),
                "row_xgb": stats(prediction),
                "gated": stats(gated),
                "stacked": stats(stacked),
            }
        )
        print(json.dumps({"stage": "fold_complete", **fold_receipts[-1]}), flush=True)
        del p0, prediction, gated, p48, p96, direction, stacked

    final = fold_predictions.mean(axis=1)
    if not np.isfinite(final).all():
        raise ValueError("final prediction is non-finite")

    p0_path = working / "submission_p0_foldmean.csv"
    pg_path = working / "submission_gate_v2_foldmean.csv"
    final_path = working / "submission.csv"
    pd.DataFrame({"id": expected_ids, "tvt": p0_predictions.mean(axis=1)}).to_csv(p0_path, index=False)
    pd.DataFrame({"id": expected_ids, "tvt": pg_predictions.mean(axis=1)}).to_csv(pg_path, index=False)
    pd.DataFrame({"id": expected_ids, "tvt": final}).to_csv(final_path, index=False)

    component_receipts = {
        name: {
            "checkpoint_count": 5,
            "prediction_sha256": sha256(components / name / "checkpoint_predictions.csv.gz"),
            **stats(values),
        }
        for name, values in component_values.items()
    }
    receipt = {
        "status": "complete",
        "purpose": "CONSTRUCTION A: seed-averaged W64 direction on the d96 stack; honest complete-five CV 6.2517778659407615",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "devices": [torch.cuda.get_device_name(index) for index in range(device_count)],
        "device_count": device_count,
        "xgboost": xgb.__version__,
        "rows": len(sample),
        "member_checkpoint_count": 30,
        "scale_checkpoint_count": 10,
        "target_complete_five_cv_rmse": TARGET_COMPLETE_FIVE_CV_RMSE,
        "gate_v2_complete_five_cv_rmse": GATE_V2_COMPLETE_FIVE_CV_RMSE,
        "row_xgb_complete_five_cv_rmse": ROW_XGB_COMPLETE_FIVE_CV_RMSE,
        "incumbent_complete_five_cv_rmse": INCUMBENT_COMPLETE_FIVE_CV_RMSE,
        "stack_prediction_sha256": STACK_PREDICTION_SHA256,
        "stack_manifest_sha256": STACK_MANIFEST_SHA256,
        "member_order": MEMBER_ORDER,
        "fold_p0_weights": FOLD_P0_WEIGHTS.tolist(),
        "d96_applied_coefficients": D96_RAW_COEFFICIENTS.tolist(),
        "d96_training_scales": D96_TRAINING_SCALES.tolist(),
        "d96_recorded_coefficients": D96_STANDARDIZED_COEFFICIENTS.tolist(),
        "w64_seed_raw_coefficients": W64_SEED_RAW_COEFFICIENTS.tolist(),
        "w64_seed_roster": {str(k): list(v) for k, v in W64_SEED_ROSTER.items()},
        "w64_frozen_cv": W64_FROZEN_CV,
        "seed_inference": seed_receipt,
        "seed_inference_fallback": seed_fallback,
        "gate_deployment": gate_bundle.deployment,
        "model_formats": model_formats,
        "components": component_receipts,
        "scale_inference": scale_receipt,
        "scale_inference_fallback": scale_fallback,
        "folds": fold_receipts,
        "p0_foldmean_sha256": sha256(p0_path),
        "gate_v2_foldmean_sha256": sha256(pg_path),
        "submission_sha256": sha256(final_path),
        "old_checkpoint_manifest_sha256": sha256(old_weights / "checkpoint_sha256.txt"),
        "new_checkpoint_manifest_sha256": sha256(new_weights / "checkpoint_sha256.txt"),
        "row_artifact_manifest_sha256": sha256(row_artifacts / "artifact_sha256.txt"),
        "scale_checkpoint_manifest_sha256": sha256(scale_weights / "checkpoint_sha256.txt"),
        "hierarchy_artifact_manifest_sha256": sha256(hierarchy / "artifact_sha256.txt"),
        "source_manifest_sha256": sha256(old_weights / "source_sha256.txt"),
        "hidden_schema_safe": True,
        "final_prediction": stats(final),
    }
    (working / "hierarchical_d96_v1_receipt.json").write_text(
        json.dumps(receipt, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
