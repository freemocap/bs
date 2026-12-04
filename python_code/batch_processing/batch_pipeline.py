"""
Run full_pipeline on multiple recordings in sequence.

Each recording can specify its own calibration toml path, or None to let
the pipeline locate it automatically.
"""
from pathlib import Path
import subprocess
import time
import traceback

from python_code.batch_processing.full_pipeline import full_pipeline
from python_code.batch_processing.session_manager import SessionManager
from python_code.utilities.folder_utilities.recording_folder import PipelineStep

FAILURE_OUTPUT_TAIL_LINES = 25


def _recording_label(recording_folder_path: Path) -> str:
    """Session name, plus clip name for clips: 'full_recording' alone says nothing."""
    if recording_folder_path.name == "full_recording":
        return recording_folder_path.parent.name
    if recording_folder_path.parent.name == "clips":
        return f"{recording_folder_path.parent.parent.name}/{recording_folder_path.name}"
    return recording_folder_path.name


def _describe_failure(error: Exception) -> str:
    if isinstance(error, subprocess.CalledProcessError):
        lines = [f"CalledProcessError: {' '.join(map(str, error.cmd))} exited with status {error.returncode}"]
        if error.output:
            # Drop progress-bar redraws so only the final state of each line remains
            output_lines = [line.rsplit("\r", 1)[-1] for line in error.output.replace("\r\n", "\n").split("\n")]
            output_lines = [line for line in output_lines if line.strip()]
            lines.append(f"last {FAILURE_OUTPUT_TAIL_LINES} lines of its output:")
            lines += [f"| {line}" for line in output_lines[-FAILURE_OUTPUT_TAIL_LINES:]]
        return "\n".join(lines)
    return "".join(traceback.format_exception(error)).rstrip()


def batch_full_pipeline(
    recordings: list[tuple[Path, Path | None]],
    include_eye: bool = True,
    overwrite_synchronization: bool = False,
    overwrite_calibration: bool = False,
    overwrite_dlc: bool = False,
    overwrite_triangulation: bool = False,
    overwrite_eye_postprocessing: bool = False,
    overwrite_skull_postprocessing: bool = False,
    overwrite_gaze: bool = False,
):
    """
    Run full_pipeline on a list of recordings sequentially.

    Args:
        recordings: List of (recording_folder_path, calibration_toml_path) pairs.
            Pass None as the calibration path to let the pipeline find it automatically.
        include_eye: Whether to include eye processing.
        overwrite_*: Overwrite flags forwarded to full_pipeline for every recording.
    """
    batch_timings: dict[Path, float] = {}
    failures: dict[Path, Exception] = {}
    for recording_folder_path, calibration_toml_path in recordings:
        # Required setup for new sessions (not yet synchronized)
        if "clips" not in str(recording_folder_path) and "full_recording" not in str(recording_folder_path):
            recording_folder_path = recording_folder_path / "full_recording"
        recording_folder_path.mkdir(exist_ok=True, parents=False)
        (recording_folder_path / "mocap_data").mkdir(exist_ok=True, parents=False)
        (recording_folder_path / "eye_data").mkdir(exist_ok=True, parents=False)

        print(f"Processing {recording_folder_path}")
        print(f"\n{'=' * 60}")
        print(f"Processing: {recording_folder_path}")
        t0 = time.perf_counter()
        try:
            full_pipeline(
                recording_folder_path=recording_folder_path,
                calibration_toml_path=calibration_toml_path,
                include_eye=include_eye,
                overwrite_synchronization=overwrite_synchronization,
                overwrite_calibration=overwrite_calibration,
                overwrite_dlc=overwrite_dlc,
                overwrite_triangulation=overwrite_triangulation,
                overwrite_eye_postprocessing=overwrite_eye_postprocessing,
                overwrite_skull_postprocessing=overwrite_skull_postprocessing,
                overwrite_gaze=overwrite_gaze,
            )
        except Exception as e:
            failures[recording_folder_path] = e
            print(f"ERROR processing {recording_folder_path}:\n{_describe_failure(e)}")
        batch_timings[recording_folder_path] = time.perf_counter() - t0

    print(f"\n{'=' * 60}")
    print("=== Batch Summary ===")
    for path, elapsed in batch_timings.items():
        status = "FAILED" if path in failures else "OK"
        print(f"  [{status}] {_recording_label(path)}: {elapsed:.1f}s")
    print("  ---")
    print(f"  Total: {sum(batch_timings.values()):.1f}s")
    if failures:
        print(f"\n=== Failures ({len(failures)}) ===")
        for path, error in failures.items():
            print(f"\n  {_recording_label(path)}:")
            for line in _describe_failure(error).splitlines():
                print(f"    {line}")


if __name__ == "__main__":
    # Select sessions via SessionManager instead of maintaining a hand-toggled
    # list. sessions.yaml holds every known session; queries here decide which
    # subset actually runs.
    session_manager = SessionManager()

    to_process = {
        # PR #42 re-run, pass 2: the 11/28 00:46-07:56 batch ran without the quaternion
        # sign-continuity fix (a4f38f0), so its skull outputs still have q -> -q flips
        "session_2025-10-11_ferret_402_E02",
        "session_2025-10-11_ferret_420_E02",
        "session_2025-10-12_ferret_402_E03",
        "session_2025-10-12_ferret_420_E03",
        "session_2025-10-13_ferret_402_E04",
        "session_2025-10-14_ferret_420_E05",
        "session_2025-10-15_ferret_402_E06",
        "session_2025-10-15_ferret_420_E06",
        "session_2025-10-16_ferret_402_E07",
        "session_2025-10-16_ferret_420_E07",
        "session_2025-10-17_ferret_420_E08",
        "session_2025-10-18_ferret_420_E09",
        "session_2025-10-19_ferret_420_E10",
        "session_2025-10-20_ferret_420_E011",
        "session_2025-10-21_ferret_420_E012",
        "session_2025-10-22_ferret_420_EO13",
        "session_2026-02-28_ferret_405_EO0",
        "session_2026-02-28_ferret_407_EO0",
        "session_2026-03-01_ferret_407_EO1",
        "session_2026-03-02_ferret_405_EO2",
        "session_2026-03-02_ferret_407_EO2",
        "session_2026-03-03_ferret_405_EO3",
        "session_2026-03-03_ferret_407_EO3",
        "session_2026-03-04_ferret_405_EO4",
        "session_2026-03-04_ferret_407_EO4",
        "session_2026-03-05_ferret_407_EO5",
        "session_2026-03-07_ferret_407_EO7",
        "session_2026-03-08_ferret_407_EO8",
        "session_2026-03-09_ferret_407_EO9",
        "session_2026-03-11_ferret_407_E11",
        "session_2026-03-14_ferret_407_P47_E14",
        # PR #42 re-run, pass 2: never re-run (outputs still from Oct 17-26 / Nov 19)
        "session_2026-03-07_ferret_416_P40_E1",
        "session_2026-03-08_ferret_416_P41_E2",
        "session_2026-03-09_ferret_416_P42_E3",
        "session_2026-03-10_ferret_403_P43_E1",
        "session_2026-03-10_ferret_411_P43_E2",
        "session_2026-03-10_ferret_416_P43_E4",
        "session_2026-03-11_ferret_403_P44_E2",
        "session_2026-03-11_ferret_411_P44_E3",
        "session_2026-03-11_ferret_416_P44_E5",
        "session_2026-03-12_ferret_403_P45_E3",
        "session_2026-03-12_ferret_411_P45_E4",
        "session_2026-03-12_ferret_416_P45_E6",
        "session_2026-03-13_ferret_403_P46_E4",
        "session_2026-03-13_ferret_411_P46_E5",
        "session_2026-03-14_ferret_403_P47_E5",
        "session_2026-03-14_ferret_411_P47_E6",
        "session_2026-03-16_ferret_403_P49_E7",
        # No analyzable outputs at all yet
        "session_2025-10-14_ferret_402_E03",
        "session_2026-03-01_ferret_405_EO1",
        "session_2026-03-13_ferret_416_P46_E7",
        "session_2026-03-14_ferret_416_P47_E8",
        "session_2026-03-16_ferret_411_P49_E8",
        "session_2026-03-16_ferret_416_P49_E10",
        # PR #42 re-run: dlc_to_3d failed for an unknown reason (pins are valid);
        # still not re-run after pass 1
        "session_2025-10-13_ferret_420_E04",
        "session_2025-10-14_ferret_402_E05",
        # Pre-existing "Time ranges do not overlap" failures
        # "session_2026-03-12_ferret_407_P45_E12",
        # "session_2026-03-13_ferret_407_P46_E13",
    }
    recordings = session_manager.to_recordings(
        [entry for entry in session_manager.all() if entry.name.endswith(tuple(to_process))]
    )
    # recordings = session_manager.to_recordings(session_manager.all())
    # 
    # recordings = session_manager.to_recordings(session_manager.by_animal("416"))
    # recordings = session_manager.not_processed_through(PipelineStep.GAZE_POST_PROCESSED)
    # mgr = SessionManager()
    # prefix_matches = {e.name for e in mgr.by_animal_prefix("7")}
    # stage_matches = mgr.by_day_label_range("EO7", "EO99")  # "EO7 or above"
    # results = [e for e in stage_matches if e.name in prefix_matches]
    # recordings = mgr.to_recordings(results)

    batch_full_pipeline(
        recordings=recordings,
        overwrite_synchronization=False,
        overwrite_calibration=False,
        overwrite_dlc=False,
        overwrite_triangulation=True,
        overwrite_eye_postprocessing=True,
        overwrite_skull_postprocessing=True,
        overwrite_gaze=True,
    )

    # from python_code.batch_processing.postprocess_recording import process_recording
    # from python_code.batch_processing.session_manager import SessionManager
    # from python_code.utilities.folder_utilities.recording_folder import RecordingFolder

    # session_manager = SessionManager(base_recordings_root=Path("/mnt/data/ferret_recordings"))
    # all_recordings = session_manager.to_recordings(session_manager.all())
    # skipped: list[Path] = []
    # failures: dict[Path, Exception] = {}
    # succeeded: list[Path] = []
    # for path, _ in all_recordings:
    #     if not path.exists():
    #         print(f"SKIPPING {path}: not present on this machine")
    #         skipped.append(path)
    #         continue
    #     try:
    #         process_recording(
    #             recording_folder=RecordingFolder.from_folder_path(path),
    #             analyzable_output_only=True,
    #         )
    #         succeeded.append(path)
    #     except Exception as e:
    #         print(f"ERROR processing {path}: {e}")
    #         failures[path] = e

    # print(f"\n{'=' * 60}")
    # print("=== Batch Summary ===")
    # print(f"  Total sessions:  {len(all_recordings)}")
    # print(f"  Succeeded:       {len(succeeded)}")
    # print(f"  Skipped (missing on this machine): {len(skipped)}")
    # print(f"  Failed:          {len(failures)}")
    # if skipped:
    #     print("\n--- Skipped ---")
    #     for path in skipped:
    #         print(f"  {path}")
    # if failures:
    #     print(f"\n--- Failures ({len(failures)}) ---")
    #     for path, error in failures.items():
    #         print(f"  {path}:")
    #         print(f"    {type(error).__name__}: {error}")
