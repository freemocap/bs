"""
Self-contained HTML viewer of camera positions across calibrations.

Shows every calibration's cameras (centers + viewing frusta) in 3D, either aligned onto the
consensus rig (so differences are real rig changes) or in each calibration's own world frame
(so differences include where the board lay for the groundplane). Alongside: a per-camera strip
plot of drift, and a table of calibrations; clicking a calibration anywhere highlights it.

plotly.js is embedded, so the file works offline (it is ~5 MB).
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from plotly.offline import get_plotlyjs

from python_code.calibration_qc.calibration_quality import CalibrationData, CalibrationQuality
from python_code.calibration_qc.rig_drift import CalibrationDrift, compute_consensus

TEMPLATE_PATH = Path(__file__).parent / "calibration_viewer_template.html"
FRUSTUM_DEPTH_MM = 120.0


def _frustum_segments(center: np.ndarray, world_to_camera: np.ndarray, matrix: np.ndarray, image_size) -> list:
    """Polyline (with None breaks) of a camera pyramid: apex at the center, base FRUSTUM_DEPTH_MM in front."""
    width, height = image_size
    fx, fy, cx, cy = matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]
    camera_to_world = world_to_camera.T
    corners = []
    for u, v in ((0, 0), (width, 0), (width, height), (0, height)):
        direction = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        corners.append(center + camera_to_world @ (direction * FRUSTUM_DEPTH_MM))
    points = []
    for corner in corners:
        points += [center, corner, None]
    points += corners + [corners[0], None]
    return [None if p is None else np.round(p, 2).tolist() for p in points]


def _pose_payload(center, world_to_camera, cam) -> dict:
    return {
        "center": np.round(center, 2).tolist(),
        "frustum": _frustum_segments(center, world_to_camera, cam.matrix, cam.image_size),
    }


def build_viewer_data(
    entries: list[tuple[Path, CalibrationData, CalibrationQuality, CalibrationDrift | None]],
) -> dict:
    # align distinct calibrations once; copies share their original's transform
    distinct: dict[str, CalibrationData] = {}
    for _, calibration, _, _ in entries:
        distinct.setdefault(calibration.content_hash(), calibration)
    hashes = list(distinct)
    consensus = compute_consensus(list(distinct.values()))
    transform_by_hash = dict(zip(hashes, consensus.transforms))

    calibrations_payload = []
    for toml_path, calibration, quality, drift in entries:
        rotation, translation = transform_by_hash[calibration.content_hash()]
        flags = list(quality.flags) + (list(drift.flags) if drift else [])
        cameras = []
        for cam in calibration.cameras:
            camera_quality = quality.cameras[cam.camera_id]
            camera_drift = drift.cameras.get(cam.camera_id) if drift else None
            world_to_camera = cam.rotation_matrix
            cameras.append(
                {
                    "id": cam.camera_id,
                    "flags": [f for f in flags if f.startswith(f"{cam.camera_id}:")],
                    "reprojection_median": camera_quality.reprojection_error_px_median,
                    "reprojection_p95": camera_quality.reprojection_error_px_p95,
                    "focal_length_px": cam.focal_length_px,
                    "drift_position_mm": camera_drift.position_mm if camera_drift else None,
                    "drift_rotation_deg": camera_drift.rotation_deg if camera_drift else None,
                    "drift_focal_pct": camera_drift.focal_length_pct if camera_drift else None,
                    "raw": _pose_payload(cam.center, world_to_camera, cam),
                    "aligned": _pose_payload(
                        rotation @ cam.center + translation, world_to_camera @ rotation.T, cam
                    ),
                }
            )
        calibrations_payload.append(
            {
                "session": toml_path.parent.parent.name,
                "toml_path": str(toml_path),
                "date_time_calibrated": quality.date_time_calibrated,
                "flags": flags,
                "reprojection_median": quality.reprojection_error_px_median,
                "board_scale_pct": quality.board_edge_scale_error_pct,
                "cameras": cameras,
            }
        )

    reference = distinct[hashes[0]]
    consensus_cameras = []
    for camera_id, center in consensus.centers.items():
        cam = next((c for c in reference.cameras if c.camera_id == camera_id), None)
        payload = {"id": camera_id, "center": np.round(center, 2).tolist()}
        if cam is not None:
            payload["frustum"] = _frustum_segments(center, consensus.rotations[camera_id], cam.matrix, cam.image_size)
        consensus_cameras.append(payload)

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_distinct": len(distinct),
        "drift_available": any(drift is not None for *_, drift in entries),
        "calibrations": calibrations_payload,
        "consensus": consensus_cameras,
    }


def write_viewer_html(
    output_path: Path,
    entries: list[tuple[Path, CalibrationData, CalibrationQuality, CalibrationDrift | None]],
) -> Path:
    data = build_viewer_data(entries)
    template = TEMPLATE_PATH.read_text()
    # "</" inside a <script> block would end it early
    data_json = json.dumps(data, allow_nan=False).replace("</", "<\\/")
    html = template.replace("/*__PLOTLY_JS__*/", get_plotlyjs()).replace("/*__DATA__*/null", data_json)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html)
    return output_path
