"""
Assess the quality of camera calibrations, individually and against each other.

For every calibration toml:
- computes self-contained metrics (reprojection error, board geometry, coverage, view angles),
- if there are >= 3 distinct calibrations, computes each camera's drift from the consensus rig,
- writes the results into the toml under [metadata.quality] (see write_quality_to_toml),
- writes two CSV reports (one row per calibration, one row per calibration x camera),
- writes calibration_viewer.html: an offline 3D viewer of every calibration's camera positions.

Usage (on the lab machine):
    # every calibration pinned in sessions.yaml
    python -m python_code.calibration_qc.run_calibration_qc
    # every calibration folder under the recordings root, pinned or not
    python -m python_code.calibration_qc.run_calibration_qc --all
    # specific tomls / calibration folders / session folders, without touching the tomls
    python -m python_code.calibration_qc.run_calibration_qc /path/to/session/calibration --dry-run
"""
import argparse
import os
import shutil
from datetime import datetime
from pathlib import Path

import polars as pl
import toml

from python_code.calibration_qc.calibration_quality import (
    CalibrationData,
    CalibrationQuality,
    compute_calibration_quality,
)
from python_code.calibration_qc.calibration_viewer import write_viewer_html
from python_code.calibration_qc.rig_drift import CalibrationDrift, compute_rig_drift

QUALITY_METADATA_KEY = "quality"
CALIBRATION_TOML_GLOB = "*camera_calibration.toml"
DEFAULT_REPORT_DIR = Path("calibration_qc_report")


def _rounded(value):
    if isinstance(value, float):
        return round(value, 4)
    return value


def _quality_section(quality: CalibrationQuality, drift: CalibrationDrift | None, drift_reference: str | None) -> dict:
    """The [metadata.quality] table. toml has no null, so unset values are omitted."""
    summary_fields = quality.model_dump(exclude={"toml_path", "cameras", "flags"})
    section = {key: _rounded(value) for key, value in summary_fields.items() if value is not None}
    flags = list(quality.flags) + (list(drift.flags) if drift else [])
    section["passed"] = not flags
    section["flags"] = flags
    if drift is not None and drift_reference is not None:
        section["drift_reference"] = drift_reference

    cameras = {}
    for camera_id, camera_quality in quality.cameras.items():
        camera_section = camera_quality.model_dump(exclude={"camera_id"})
        if drift is not None and camera_id in drift.cameras:
            camera_drift = drift.cameras[camera_id]
            camera_section["drift_position_mm"] = camera_drift.position_mm
            camera_section["drift_rotation_deg"] = camera_drift.rotation_deg
            camera_section["drift_focal_length_pct"] = camera_drift.focal_length_pct
        cameras[camera_id] = {key: _rounded(value) for key, value in camera_section.items() if value is not None}
    section["cameras"] = cameras
    return section


def write_quality_to_toml(
    toml_path: Path,
    quality: CalibrationQuality,
    drift: CalibrationDrift | None = None,
    drift_reference: str | None = None,
) -> None:
    """
    Store the QC results in the calibration toml as [metadata.quality], replacing any previous ones.

    It must live under [metadata]: aniposelib and the freemocap/dlc_to_3d loaders treat every
    other top-level table as a camera. Before the first write the original is copied to
    `<name>.toml.bak` (which the `*camera_calibration.toml` discovery glob does not match).
    Note this changes the file's md5, so `calibration_toml_hash` values recorded in
    processing metadata before QC ran won't match the file any more.
    """
    toml_path = Path(toml_path)
    raw = toml.load(toml_path)
    metadata = raw.setdefault("metadata", {})

    backup_path = toml_path.with_name(toml_path.name + ".bak")
    if QUALITY_METADATA_KEY not in metadata and not backup_path.exists():
        shutil.copy2(toml_path, backup_path)

    metadata[QUALITY_METADATA_KEY] = _quality_section(quality, drift, drift_reference)

    temporary_path = toml_path.with_name(toml_path.name + ".tmp")
    with open(temporary_path, "w") as f:
        toml.dump(raw, f)
    before = CalibrationData.from_toml(toml_path)
    after = CalibrationData.from_toml(temporary_path)
    if before.content_hash() != after.content_hash() or [c.name for c in before.cameras] != [c.name for c in after.cameras]:
        temporary_path.unlink()
        raise RuntimeError(f"camera parameters changed when rewriting {toml_path}; left it untouched")
    os.replace(temporary_path, toml_path)


def _toml_from_path(path: Path) -> Path | None:
    """Accept a toml, a calibration folder, or a session folder containing calibration/."""
    path = Path(path)
    if path.is_file():
        return path
    for folder in (path, path / "calibration"):
        match = next(folder.glob(CALIBRATION_TOML_GLOB), None) if folder.is_dir() else None
        if match is not None:
            return match
    return None


def collect_toml_paths(paths: list[Path], scan_all: bool, base_recordings_root: Path) -> list[Path]:
    if paths:
        resolved = []
        for path in paths:
            toml_path = _toml_from_path(path)
            if toml_path is None:
                print(f"No calibration toml found for {path}, skipping")
            else:
                resolved.append(toml_path)
    elif scan_all:
        resolved = sorted(base_recordings_root.glob(f"*/calibration/{CALIBRATION_TOML_GLOB}"))
    else:
        from python_code.batch_processing.session_manager import SessionManager

        resolved = [entry.calibration_toml_path for entry in SessionManager().all() if entry.calibration_toml_path]
    unique = list(dict.fromkeys(Path(p) for p in resolved))
    missing = [p for p in unique if not p.exists()]
    for path in missing:
        print(f"Calibration toml does not exist, skipping: {path}")
    return [p for p in unique if p.exists()]


def _report_rows(
    toml_path: Path, quality: CalibrationQuality, drift: CalibrationDrift | None
) -> tuple[dict, list[dict]]:
    flags = list(quality.flags) + (list(drift.flags) if drift else [])
    summary = {
        "toml_path": str(toml_path),
        "session": toml_path.parent.parent.name,
        **quality.model_dump(exclude={"toml_path", "cameras", "flags"}),
        "n_flags": len(flags),
        "flags": " | ".join(flags),
    }
    camera_rows = []
    for camera_id, camera_quality in quality.cameras.items():
        row = {"toml_path": str(toml_path), "session": summary["session"], **camera_quality.model_dump()}
        if drift is not None and camera_id in drift.cameras:
            row["drift_position_mm"] = drift.cameras[camera_id].position_mm
            row["drift_rotation_deg"] = drift.cameras[camera_id].rotation_deg
            row["drift_focal_length_pct"] = drift.cameras[camera_id].focal_length_pct
        camera_rows.append(row)
    return summary, camera_rows


def run_calibration_qc(toml_paths: list[Path], write_tomls: bool, report_dir: Path | None) -> pl.DataFrame:
    qualities: dict[Path, CalibrationQuality] = {}
    calibrations: dict[Path, CalibrationData] = {}
    for toml_path in toml_paths:
        print(f"Assessing {toml_path}")
        try:
            calibrations[toml_path] = CalibrationData.from_toml(toml_path)
            qualities[toml_path] = compute_calibration_quality(toml_path)
        except Exception as e:
            print(f"  FAILED: {e}")

    # one entry per distinct set of camera parameters, so copied tomls don't bias the consensus
    distinct: dict[str, CalibrationData] = {}
    for toml_path in qualities:
        distinct.setdefault(calibrations[toml_path].content_hash(), calibrations[toml_path])

    drift_by_hash: dict[str, CalibrationDrift] = {}
    drift_reference = None
    if len(distinct) >= 3:
        try:
            drift_by_hash = {drift.content_hash: drift for drift in compute_rig_drift(list(distinct.values()))}
            drift_reference = (
                f"consensus of {len(distinct)} distinct calibrations, computed "
                f"{datetime.now().isoformat(timespec='seconds')}"
            )
        except ValueError as e:
            print(f"Skipping drift: {e}")
    else:
        print(f"Only {len(distinct)} distinct calibration(s); need 3 to compute drift against a consensus rig")

    summary_rows, camera_rows = [], []
    for toml_path, quality in qualities.items():
        drift = drift_by_hash.get(calibrations[toml_path].content_hash())
        summary, cameras = _report_rows(toml_path, quality, drift)
        summary_rows.append(summary)
        camera_rows.extend(cameras)
        if write_tomls:
            try:
                write_quality_to_toml(toml_path, quality, drift, drift_reference)
            except Exception as e:
                print(f"  could not write quality section to {toml_path}: {e}")

    summary_df = pl.DataFrame(summary_rows)
    if report_dir is not None and summary_rows:
        report_dir.mkdir(parents=True, exist_ok=True)
        summary_df.write_csv(report_dir / "calibration_qc_summary.csv")
        pl.DataFrame(camera_rows).write_csv(report_dir / "calibration_qc_cameras.csv")
        try:
            viewer_entries = [
                (toml_path, calibrations[toml_path], quality, drift_by_hash.get(calibrations[toml_path].content_hash()))
                for toml_path, quality in qualities.items()
            ]
            viewer_path = write_viewer_html(report_dir / "calibration_viewer.html", viewer_entries)
            print(f"\nViewer written to {viewer_path.resolve()}")
        except Exception as e:
            print(f"\nCould not write the calibration viewer: {e}")
        print(f"Reports written to {report_dir.resolve()}")

    for row in summary_rows:
        status = "OK  " if row["n_flags"] == 0 else "WARN"
        reprojection = row["reprojection_error_px_median"]
        board = row["board_edge_scale_error_pct"]
        details = [
            f"reproj median {reprojection:.2f} px" if reprojection is not None else "no 2D data",
            f"board scale {board:+.2f}%" if board is not None else "board not checked",
        ]
        print(f"{status} {row['session']}: {', '.join(details)}")
        for flag in row["flags"].split(" | ") if row["flags"] else []:
            print(f"       - {flag}")
    return summary_df


def main() -> None:
    from python_code.batch_processing.session_manager import DEFAULT_BASE_RECORDINGS_ROOT

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path, help="calibration tomls, calibration folders, or session folders")
    parser.add_argument("--all", action="store_true", help="scan every */calibration folder under the recordings root")
    parser.add_argument("--recordings-root", type=Path, default=DEFAULT_BASE_RECORDINGS_ROOT)
    parser.add_argument("--dry-run", action="store_true", help="don't write [metadata.quality] into the tomls")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()

    toml_paths = collect_toml_paths(args.paths, args.all, args.recordings_root)
    if not toml_paths:
        print("No calibration tomls to assess")
        return
    run_calibration_qc(toml_paths, write_tomls=not args.dry_run, report_dir=args.report_dir)


if __name__ == "__main__":
    main()
