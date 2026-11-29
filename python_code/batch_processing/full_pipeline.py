"""
process the entire pipeline in one go
use boolean parameters to turn steps on and off

requires the following repos/branches installed:
    skellyclicker: https://github.com/freemocap/skellyclicker
    dlc_to_3d: https://github.com/philipqueen/freemocap_playground@philip/bs
    freemocap: https://github.com/freemocap/freemocap
"""
from pathlib import Path
import json
import subprocess
import os
import sys
import time

from pydantic import BaseModel, ConfigDict

from python_code.batch_processing.postprocess_recording import process_recording
from python_code.calibration_qc.calibration_quality import compute_calibration_quality
from python_code.calibration_qc.run_calibration_qc import write_quality_to_toml
from python_code.batch_processing.session_manager import SessionManager
from python_code.cameras.postprocess import postprocess
from python_code.utilities.folder_utilities.recording_folder import RecordingFolder
from python_code.utilities.processing_metadata import describe_calibration_file, write_step_metadata


HEAD_DLC_ITERATION = 18
EYE_DLC_ITERATION = 39
TOY_DLC_ITERATION = 10
SUBPROCESS_OUTPUT_TAIL_BYTES = 8192


def _read_dlc_iteration(dlc_output_folder: Path | None) -> int | None:
    """Return the iteration from skellyclicker_metadata.json, or None if unavailable."""
    if dlc_output_folder is None:
        return None
    metadata_path = dlc_output_folder / "skellyclicker_metadata.json"
    if not metadata_path.exists():
        return None
    with open(metadata_path) as f:
        metadata = json.load(f)
    return metadata.get("iteration")


def _lookup_pinned_calibration(recording_name: str) -> Path | None:
    """Look up this recording's pinned calibration_toml_path from sessions.yaml, if any is set."""
    try:
        session_manager = SessionManager()
    except Exception as e:
        print(f"Could not load sessions.yaml to look up pinned calibration: {e}")
        return None
    matches = [entry for entry in session_manager.all() if entry.name == recording_name]
    return matches[0].calibration_toml_path if matches else None


def _run_calibration_qc(calibration_toml_path: Path | None) -> None:
    """Write single-calibration quality metrics into the toml. Never fails the pipeline.
    Drift against other calibrations needs the whole set: run python_code.calibration_qc.run_calibration_qc."""
    if calibration_toml_path is None:
        return
    try:
        quality = compute_calibration_quality(calibration_toml_path)
        write_quality_to_toml(calibration_toml_path, quality)
        if quality.reprojection_error_px_median is not None:
            print(f"Calibration QC: reprojection error median {quality.reprojection_error_px_median:.2f} px")
        if quality.board_edge_scale_error_pct is not None:
            print(f"Calibration QC: board scale error {quality.board_edge_scale_error_pct:+.2f}%")
        for flag in quality.flags:
            print(f"  CALIBRATION QC WARNING: {flag}")
    except Exception as e:
        print(f"Calibration QC failed (continuing): {e}")


def _dlc_metadata_is_outdated(dlc_output_folder: Path | None, required_iteration: int) -> bool:
    """Return True if skellyclicker_metadata.json exists and has a lower iteration than required."""
    iteration = _read_dlc_iteration(dlc_output_folder)
    return iteration is None or iteration < required_iteration


def _run_subprocess_streaming(command_list: list, clean_env: dict, use_pty: bool = False) -> None:
    """
    Run a subprocess and stream its output in real time, raising on non-zero exit.

    Args:
        command_list: Command and arguments to run.
        clean_env: Environment dict for the subprocess.
        use_pty: If True, allocate a pseudo-terminal so the child process believes
                 it is writing to a real terminal.  This keeps tqdm and other
                 progress-bar libraries in single-line overwrite mode (\\r) instead
                 of printing every update as a new line.
    """
    output_tail = bytearray()
    if use_pty and sys.platform != "win32":
        import pty
        import fcntl
        import termios
        import struct
        master_fd, slave_fd = pty.openpty()
        # Match the PTY window size to the parent terminal so tqdm sizes its
        # bar correctly.  Falls back silently if stdout is not a TTY.
        try:
            term_size = os.get_terminal_size(sys.stdout.fileno())
            winsize = struct.pack("HHHH", term_size.lines, term_size.columns, 0, 0)
            fcntl.ioctl(master_fd, termios.TIOCSWINSZ, winsize)
        except OSError:
            pass
        process = subprocess.Popen(
            command_list,
            env=clean_env,
            stdout=slave_fd,
            stderr=slave_fd,
            stdin=subprocess.DEVNULL,
        )
        os.close(slave_fd)
        try:
            while True:
                try:
                    data = os.read(master_fd, 4096)
                    if not data:
                        break
                    sys.stdout.buffer.write(data)
                    sys.stdout.flush()
                    output_tail.extend(data)
                    del output_tail[:-SUBPROCESS_OUTPUT_TAIL_BYTES]
                except OSError:
                    # Raised when the slave end is closed (process exited)
                    break
        finally:
            os.close(master_fd)
    else:
        process = subprocess.Popen(
            command_list,
            env=clean_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            output_tail.extend(line.encode())
            del output_tail[:-SUBPROCESS_OUTPUT_TAIL_BYTES]

    process.wait()
    if process.returncode != 0:
        # Keep the end of the child's output on the exception so batch summaries
        # can show why it failed, not just the exit status.
        raise subprocess.CalledProcessError(
            process.returncode,
            [str(part) for part in command_list[:2]],
            output=output_tail.decode(errors="replace"),
        )


def run_skellyclicker_subprocess(
        recording_folder_path: Path,
        venv_path: str = "/home/scholl-lab/anaconda3/envs/skellyclicker/bin/python",
        script_path: str = "/home/scholl-lab/skellyclicker/skellyclicker/scripts/process_recording.py",
        include_eye: bool = True,
        include_body: bool = True,
        include_toy: bool = True
    ):
    clean_env = os.environ.copy()
    clean_env.pop("PYTHONPATH", None)
    clean_env.pop("PYTHONHOME", None)
    clean_env.pop("VIRTUAL_ENV", None)

    command_list = [venv_path, "-u", script_path, recording_folder_path]
    if not include_eye:
        command_list.append("--skip-eye")
    if not include_body:
        command_list.append("--skip-body")
    if not include_toy:
        command_list.append("--skip-toy")

    _run_subprocess_streaming(command_list, clean_env, use_pty=True)


DLC_TO_3D_REPO = "/home/scholl-lab/Documents/git_repos/dlc_to_3d"


class TriangulationParameters(BaseModel):
    """Every setting of dlc_to_3d.py. All of them are passed on the command line and
    written to processing_metadata.json, so the metadata records exactly what ran."""
    model_config = ConfigDict(frozen=True)

    venv_path: str = f"{DLC_TO_3D_REPO}/.venv/bin/python"
    script_path: str = f"{DLC_TO_3D_REPO}/dlc_reconstruction/dlc_to_3d.py"

    # Which models to run
    skip_toy: bool = False
    validation: bool = False  # only the head-only validation model

    # SkellyForge filtering, shared by all models (Butterworth applied with filtfilt)
    use_skellyforge: bool = True
    filter_order: int = 4
    cutoff_frequency_hz: float = 15.0
    sampling_rate_hz: float = 90.0
    create_visualization: bool = False

    # Per-model inputs; DLC folders are relative to <recording>/mocap_data/dlc_output
    head_yaml: str = f"{DLC_TO_3D_REPO}/dlc_reconstruction/ferret_head_and_spine.yaml"
    head_dlc_folder: str = "head_body_eyecam_retrain_test_v2"
    head_confidence_threshold: float = 0.4
    toy_yaml: str = "/home/scholl-lab/Documents/git_repos/freemocap_playground/dlc_reconstruction/toy.yaml"
    toy_dlc_folder: str = "toy_model_v2"
    toy_confidence_threshold: float = 0.0
    validation_yaml: str = f"{DLC_TO_3D_REPO}/dlc_reconstruction/ferret_head_only.yaml"
    validation_dlc_folder: str = "error_measurement_model"
    validation_confidence_threshold: float = 0.4

    def to_cli_args(self) -> list[str]:
        args: list[str] = []
        if self.skip_toy:
            args.append("--skip-toy")
        if self.validation:
            args.append("--validation")
        if not self.use_skellyforge:
            args.append("--no-skellyforge")
        if self.create_visualization:
            args.append("--create-visualization")
        args += [
            "--filter-order", str(self.filter_order),
            "--cutoff-frequency", str(self.cutoff_frequency_hz),
            "--sampling-rate", str(self.sampling_rate_hz),
            "--head-yaml", self.head_yaml,
            "--head-dlc-folder", self.head_dlc_folder,
            "--head-confidence-threshold", str(self.head_confidence_threshold),
            "--toy-yaml", self.toy_yaml,
            "--toy-dlc-folder", self.toy_dlc_folder,
            "--toy-confidence-threshold", str(self.toy_confidence_threshold),
            "--validation-yaml", self.validation_yaml,
            "--validation-dlc-folder", self.validation_dlc_folder,
            "--validation-confidence-threshold", str(self.validation_confidence_threshold),
        ]
        return args


def run_triangulation_subprocess(
        recording_folder_path: Path,
        calibration_toml_path: Path,
        parameters: TriangulationParameters = TriangulationParameters(),
    ):
    clean_env = os.environ.copy()
    clean_env.pop("PYTHONPATH", None)
    clean_env.pop("PYTHONHOME", None)
    clean_env.pop("VIRTUAL_ENV", None)

    command_list = [
        parameters.venv_path,
        parameters.script_path,
        str(recording_folder_path),
        str(calibration_toml_path),
        *parameters.to_cli_args(),
    ]
    _run_subprocess_streaming(command_list, clean_env, use_pty=True)


def run_calibration_subprocess(
        calibration_videos_path: Path,
        venv_path: str = "/home/scholl-lab/anaconda3/envs/fmc/bin/python",
        script_path: str = "/home/scholl-lab/Documents/git_repos/freemocap/experimental/batch_process/headless_calibration.py",
    ):
    clean_env = os.environ.copy()
    clean_env.pop("PYTHONPATH", None)
    clean_env.pop("PYTHONHOME", None)
    clean_env.pop("VIRTUAL_ENV", None)

    command_list = [
        venv_path,
        script_path,
        calibration_videos_path,
        "--square-size",
        "57",
        "--5x3",
        "--use-groundplane"
    ]

    _run_subprocess_streaming(command_list, clean_env, use_pty=True)



def full_pipeline(
    recording_folder_path: Path,
    calibration_toml_path: Path | None = None,
    include_eye: bool = True,
    overwrite_synchronization: bool = False,
    overwrite_calibration: bool = False,
    overwrite_dlc: bool = False,
    overwrite_triangulation: bool = False,
    overwrite_eye_postprocessing: bool = False,
    overwrite_skull_postprocessing: bool = False,
    overwrite_gaze: bool = False,
    triangulation_parameters: TriangulationParameters = TriangulationParameters(),
):
    recording_folder = RecordingFolder.from_folder_path(folder=recording_folder_path)
    timings: dict[str, float | None] = {}
    # Track whether the caller pinned a calibration explicitly, so a fresh
    # recalibration below can override a now-stale sessions.yaml pin instead
    # of silently triangulating against the pre-recalibration file.
    explicit_calibration_toml_path = calibration_toml_path

    # Propagate overwrite flags through dependent steps
    if overwrite_synchronization:
        overwrite_calibration = True

    # Synchronization
    if overwrite_synchronization or not recording_folder.is_synchronized():
        print(f"Synchronizing videos at {recording_folder.base_recordings_folder}")
        t0 = time.perf_counter()
        postprocess(session_folder_path=recording_folder.base_recordings_folder, include_eyes=include_eye)
        timings["Synchronization"] = time.perf_counter() - t0
        print(f"Synchronization complete ({timings['Synchronization']:.1f}s)")
    else:
        timings["Synchronization"] = None

    recording_folder.check_synchronization()
    if timings["Synchronization"] is not None:
        write_step_metadata(
            recording_folder.processing_metadata_path,
            step="synchronization",
            parameters={"include_eyes": include_eye},
        )

    # Calibration
    if overwrite_calibration or not recording_folder.is_calibrated():
        if recording_folder.calibration_videos is None:
            raise ValueError("No calibration videos found, cannot run calibration")
        print("Calibrating session...")
        t0 = time.perf_counter()
        run_calibration_subprocess(calibration_videos_path=recording_folder.calibration_videos)
        timings["Calibration"] = time.perf_counter() - t0
        print(f"Calibration complete ({timings['Calibration']:.1f}s)")
    else:
        timings["Calibration"] = None

    recording_folder.check_calibration()
    if timings["Calibration"] is not None:
        fresh_calibration_toml_path = recording_folder.calibration_toml_path
        # Before describe_calibration_file, so the recorded hash includes the quality section.
        _run_calibration_qc(fresh_calibration_toml_path)
        write_step_metadata(
            recording_folder.processing_metadata_path,
            step="calibration",
            parameters={
                "venv_path": "/home/scholl-lab/anaconda3/envs/fmc/bin/python",
                "script_path": "/home/scholl-lab/Documents/git_repos/freemocap/experimental/batch_process/headless_calibration.py",
            },
            extra=describe_calibration_file(fresh_calibration_toml_path),
        )
        if calibration_toml_path is not None and Path(calibration_toml_path) != fresh_calibration_toml_path:
            print(
                f"WARNING: recalibration produced {fresh_calibration_toml_path}, but the pinned "
                f"calibration_toml_path={calibration_toml_path} will still be used for triangulation. "
                f"Re-run session_manager.resolve_calibration_paths(overwrite=True) to update the pin."
            )

    # DLC — check each model independently
    run_dlc_body = overwrite_dlc or _dlc_metadata_is_outdated(recording_folder.head_body_dlc_output, HEAD_DLC_ITERATION)
    run_dlc_eye = include_eye and (overwrite_dlc or _dlc_metadata_is_outdated(recording_folder.eye_dlc_output, EYE_DLC_ITERATION))
    run_dlc_toy = overwrite_dlc or _dlc_metadata_is_outdated(recording_folder.toy_dlc_output, TOY_DLC_ITERATION)

    if not overwrite_dlc:
        if run_dlc_body:
            print("Body DLC outputs are from an outdated model iteration, forcing body DLC reprocessing")
        if run_dlc_eye:
            print("Eye DLC outputs are from an outdated model iteration, forcing eye DLC reprocessing")
        if run_dlc_toy:
            print("Toy DLC outputs are from an outdated model iteration, forcing toy DLC reprocessing")

    if run_dlc_body or run_dlc_eye or run_dlc_toy:
        print("Running pose estimation...")
        t0 = time.perf_counter()
        run_skellyclicker_subprocess(
            recording_folder_path=recording_folder_path,
            include_body=run_dlc_body,
            include_eye=run_dlc_eye,
            include_toy=run_dlc_toy,
        )
        timings["Pose estimation"] = time.perf_counter() - t0
        print(f"Pose estimation complete ({timings['Pose estimation']:.1f}s)")
    else:
        timings["Pose estimation"] = None
        print("Pose estimation: skipped")

    recording_folder.check_dlc_output()
    if timings["Pose estimation"] is not None:
        write_step_metadata(
            recording_folder.processing_metadata_path,
            step="pose_estimation",
            parameters={
                "include_eye": run_dlc_eye,
                "include_body": run_dlc_body,
                "include_toy": run_dlc_toy,
            },
            extra={
                "dlc_iterations": {
                    "body": _read_dlc_iteration(recording_folder.head_body_dlc_output),
                    "eye": _read_dlc_iteration(recording_folder.eye_dlc_output),
                    "toy": _read_dlc_iteration(recording_folder.toy_dlc_output),
                }
            },
        )

    # Propagate DLC results to downstream steps
    if run_dlc_eye:
        overwrite_eye_postprocessing = True
    if run_dlc_body and overwrite_calibration:
        overwrite_triangulation = True
    if overwrite_triangulation:
        overwrite_skull_postprocessing = True
    if overwrite_eye_postprocessing or overwrite_skull_postprocessing:
        overwrite_gaze = True

    # Triangulation
    if overwrite_triangulation or not recording_folder.is_triangulated():
        just_recalibrated = timings.get("Calibration") is not None
        if calibration_toml_path is None and explicit_calibration_toml_path is None and just_recalibrated:
            # A fresh calibration just ran and the caller didn't pin a path —
            # a sessions.yaml pin here would be pre-recalibration and stale,
            # so go straight to auto-discovering the newly produced toml.
            calibration_toml_path = recording_folder.calibration_toml_path
            if calibration_toml_path is not None:
                print(f"Using freshly recalibrated toml: {calibration_toml_path}")
        if calibration_toml_path is None:
            calibration_toml_path = _lookup_pinned_calibration(recording_folder.recording_name)
            if calibration_toml_path is not None:
                print(f"Using calibration pinned in sessions.yaml: {calibration_toml_path}")
        if calibration_toml_path is None:
            calibration_toml_path = recording_folder.calibration_toml_path
        if calibration_toml_path is None:
            raise ValueError("No calibration toml file found, could not run triangulation")
        print("Running triangulation...")
        t0 = time.perf_counter()
        run_triangulation_subprocess(
            recording_folder_path=recording_folder_path,
            calibration_toml_path=calibration_toml_path,
            parameters=triangulation_parameters,
        )
        timings["Triangulation"] = time.perf_counter() - t0
        print(f"Triangulation complete ({timings['Triangulation']:.1f}s)")
    else:
        timings["Triangulation"] = None

    recording_folder.check_triangulation()
    if timings["Triangulation"] is not None:
        write_step_metadata(
            recording_folder.processing_metadata_path,
            step="triangulation",
            parameters=triangulation_parameters.model_dump(mode="json"),
            extra=describe_calibration_file(calibration_toml_path),
        )

    eye_postprocessing = recording_folder.is_eye_postprocessed()
    skull_postprocessing = recording_folder.is_skull_postprocessed()
    gaze_postprocessing = recording_folder.is_gaze_postprocessed()

    run_eye_postprocessing = include_eye and (overwrite_eye_postprocessing or not eye_postprocessing)
    run_skull_postprocessing = overwrite_skull_postprocessing or not skull_postprocessing
    run_gaze_postprocessing = include_eye and (overwrite_gaze or not gaze_postprocessing)
    if run_eye_postprocessing or run_skull_postprocessing or run_gaze_postprocessing:
        print("Running gaze processing...")
        t0 = time.perf_counter()
        process_recording(
            recording_folder=recording_folder,
            skip_eye=not run_eye_postprocessing,
            skip_skull=not run_skull_postprocessing,
            skip_gaze=not run_gaze_postprocessing
        )
        timings["Gaze processing"] = time.perf_counter() - t0
        print(f"Gaze processing complete ({timings['Gaze processing']:.1f}s)")
    else:
        timings["Gaze processing"] = None

    recording_folder.check_eye_postprocessing()
    recording_folder.check_skull_postprocessing()
    recording_folder.check_gaze_postprocessing()

    print(f"\nSession processed: {recording_folder_path}")
    print("\n=== Pipeline Timing Summary ===")
    total = 0.0
    for step, elapsed in timings.items():
        if elapsed is None:
            print(f"  {step}: skipped")
        else:
            print(f"  {step}: {elapsed:.1f}s")
            total += elapsed
    print(f"  ---")
    print(f"  Total: {total:.1f}s")


if __name__=="__main__":
    # For an ad-hoc single-session run, a plain Path is fine. To pull a session
    # out of the tracked registry instead, use SessionManager, e.g.:
    #   from python_code.batch_processing.session_manager import SessionManager
    #   session_manager = SessionManager()
    #   recording_folder_path = session_manager.recording_folder_path(
    #       session_manager.by_animal("407")[-1]
    #   )
    recording_folder_path = Path(
        "/home/scholl-lab/ferret_recordings/session_2025-07-09_ferret_753_EyeCameras_P41_E13/full_recording"
    )

    if "clips" not in str(recording_folder_path) and "full_recording" not in str(recording_folder_path):
        recording_folder_path = recording_folder_path / "full_recording"


    recording_folder_path.mkdir(exist_ok=True, parents=False)
    (recording_folder_path / "mocap_data").mkdir(exist_ok=True, parents=False)
    (recording_folder_path / "eye_data").mkdir(exist_ok=True, parents=False)
    print(f"Processing {recording_folder_path}")

    full_pipeline(
        recording_folder_path=recording_folder_path,
        overwrite_synchronization=False,
        overwrite_calibration=False,
        overwrite_dlc=False,
        overwrite_triangulation=False,
        overwrite_eye_postprocessing=False,
        overwrite_skull_postprocessing=True,
        overwrite_gaze=False
    )
