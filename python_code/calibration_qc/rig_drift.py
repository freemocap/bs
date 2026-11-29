"""
Compare a set of calibrations of the same rig against each other.

The cameras sit on ball joints, so between calibrations they should move a little but
not a lot. Absolute world positions can't be compared directly: each calibration's world
frame comes from wherever the charuco board lay for the groundplane step. So we:

1. Build a consensus rig: align every calibration onto a common frame with a rigid
   (rotation + translation, no scale) fit of its camera centers, then take the per-camera
   median center and mean orientation. Repeat a few times so the consensus doesn't depend
   on which calibration we started from. The fit is iteratively reweighted so one camera
   that really moved doesn't drag the alignment and smear its drift over the others.
2. For each calibration and camera, report the position/rotation left over after
   alignment ("drift"), and the focal length change vs that camera's median.
3. Flag drift that is unusual for that camera: more than OUTLIER_MADS robust standard
   deviations above the camera's typical drift, and above an absolute floor so that a
   very stable camera isn't flagged for sub-millimetre noise.

Large drift doesn't prove a camera moved: a weakly constrained calibration (e.g. board
only seen face-on) can trade focal length against distance and look like a move.
Cross-check against the per-calibration metrics.
"""
import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.spatial.transform import Rotation

from python_code.calibration_qc.calibration_quality import CalibrationData

CONSENSUS_ITERATIONS = 5
REWEIGHT_ITERATIONS = 5
REWEIGHT_SCALE_MM = 5.0
OUTLIER_MADS = 3.0
DRIFT_POSITION_FLOOR_MM = 15.0
DRIFT_ROTATION_FLOOR_DEG = 1.5
DRIFT_FOCAL_FLOOR_PCT = 3.0


class CameraDrift(BaseModel):
    camera_id: str
    position_mm: float
    rotation_deg: float
    focal_length_pct: float


class CalibrationDrift(BaseModel):
    content_hash: str
    cameras: dict[str, CameraDrift]
    flags: list[str] = []


def _weighted_kabsch(source: np.ndarray, target: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R and translation t minimizing sum w * |R @ source + t - target|^2."""
    weights = weights / weights.sum()
    source_mean = weights @ source
    target_mean = weights @ target
    covariance = ((source - source_mean) * weights[:, None]).T @ (target - target_mean)
    u, _, vt = np.linalg.svd(covariance)
    correction = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    rotation = vt.T @ correction @ u.T
    return rotation, target_mean - rotation @ source_mean


def _robust_align(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weights = np.ones(len(source))
    for _ in range(REWEIGHT_ITERATIONS):
        rotation, translation = _weighted_kabsch(source, target, weights)
        residuals = np.linalg.norm(source @ rotation.T + translation - target, axis=-1)
        weights = 1.0 / np.maximum(residuals, REWEIGHT_SCALE_MM)
    return rotation, translation


def _camera_poses(calibration: CalibrationData) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """camera_id -> (center in world, world->camera rotation matrix)."""
    return {cam.camera_id: (cam.center, cam.rotation_matrix) for cam in calibration.cameras}


def _alignment_transform(poses: dict, consensus_centers: dict) -> tuple[np.ndarray, np.ndarray]:
    shared = [camera_id for camera_id in poses if camera_id in consensus_centers]
    if len(shared) < 3:
        raise ValueError(f"need at least 3 cameras in common with the consensus rig to align, got {shared}")
    source = np.array([poses[camera_id][0] for camera_id in shared])
    target = np.array([consensus_centers[camera_id] for camera_id in shared])
    return _robust_align(source, target)


def _apply_transform(poses: dict, rotation: np.ndarray, translation: np.ndarray) -> dict:
    # a world point p maps to rotation @ p + translation, so a world->camera rotation R becomes R @ rotation.T
    return {
        camera_id: (rotation @ center + translation, camera_rotation @ rotation.T)
        for camera_id, (center, camera_rotation) in poses.items()
    }


class RigConsensus(BaseModel):
    """Consensus rig plus, per calibration, the rigid transform taking its world frame into the consensus frame."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    centers: dict[str, np.ndarray]
    rotations: dict[str, np.ndarray]  # world->camera, consensus frame
    transforms: list[tuple[np.ndarray, np.ndarray]]  # (rotation, translation), one per input calibration
    aligned_poses: list[dict[str, tuple[np.ndarray, np.ndarray]]]


def compute_consensus(calibrations: list[CalibrationData]) -> RigConsensus:
    """Align calibrations onto a common frame. Works for any number >= 1 (the frame starts from the
    first calibration's), but is only a meaningful 'typical rig' with several distinct calibrations."""
    all_poses = [_camera_poses(calibration) for calibration in calibrations]
    consensus_centers = {camera_id: center for camera_id, (center, _) in all_poses[0].items()}
    consensus_rotations: dict[str, np.ndarray] = {}
    transforms, aligned = [], []
    for _ in range(CONSENSUS_ITERATIONS):
        transforms = [_alignment_transform(poses, consensus_centers) for poses in all_poses]
        aligned = [_apply_transform(poses, *transform) for poses, transform in zip(all_poses, transforms)]
        camera_ids = sorted({camera_id for poses in aligned for camera_id in poses})
        consensus_centers = {
            camera_id: np.median([poses[camera_id][0] for poses in aligned if camera_id in poses], axis=0)
            for camera_id in camera_ids
        }
        consensus_rotations = {
            camera_id: Rotation.from_matrix(
                [poses[camera_id][1] for poses in aligned if camera_id in poses]
            ).mean().as_matrix()
            for camera_id in camera_ids
        }
    return RigConsensus(
        centers=consensus_centers, rotations=consensus_rotations, transforms=transforms, aligned_poses=aligned
    )


def _robust_threshold(values: np.ndarray, floor: float) -> float:
    median = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - median))
    return max(floor, median + OUTLIER_MADS * mad)


def compute_rig_drift(calibrations: list[CalibrationData]) -> list[CalibrationDrift]:
    """Drift of each calibration vs the consensus of all of them. Pass deduplicated calibrations
    (one per CalibrationData.content_hash) so copies don't bias the consensus."""
    if len(calibrations) < 3:
        raise ValueError("need at least 3 distinct calibrations to estimate a consensus rig")

    consensus = compute_consensus(calibrations)
    consensus_centers, consensus_rotations, aligned = consensus.centers, consensus.rotations, consensus.aligned_poses

    focal_lengths: dict[str, list[float]] = {}
    for calibration in calibrations:
        for cam in calibration.cameras:
            focal_lengths.setdefault(cam.camera_id, []).append(cam.focal_length_px)
    median_focal = {camera_id: float(np.median(values)) for camera_id, values in focal_lengths.items()}
    focal_by_calibration = [{cam.camera_id: cam.focal_length_px for cam in c.cameras} for c in calibrations]

    drifts = []
    for calibration, poses, focals in zip(calibrations, aligned, focal_by_calibration):
        cameras = {}
        for camera_id, (center, camera_rotation) in poses.items():
            relative = Rotation.from_matrix(camera_rotation @ consensus_rotations[camera_id].T)
            cameras[camera_id] = CameraDrift(
                camera_id=camera_id,
                position_mm=float(np.linalg.norm(center - consensus_centers[camera_id])),
                rotation_deg=float(np.degrees(relative.magnitude())),
                focal_length_pct=100 * (focals[camera_id] - median_focal[camera_id]) / median_focal[camera_id],
            )
        drifts.append(CalibrationDrift(content_hash=calibration.content_hash(), cameras=cameras))

    for camera_id in consensus_centers:
        present = [drift for drift in drifts if camera_id in drift.cameras]
        if len(present) < 3:
            continue
        checks = [
            ("position", "mm", DRIFT_POSITION_FLOOR_MM, lambda d: d.position_mm),
            ("rotation", "deg", DRIFT_ROTATION_FLOOR_DEG, lambda d: d.rotation_deg),
            ("focal length", "%", DRIFT_FOCAL_FLOOR_PCT, lambda d: abs(d.focal_length_pct)),
        ]
        for label, unit, floor, getter in checks:
            values = np.array([getter(drift.cameras[camera_id]) for drift in present])
            threshold = _robust_threshold(values, floor)
            for drift, value in zip(present, values):
                if value > threshold:
                    drift.flags.append(
                        f"{camera_id}: {label} differs from consensus rig by {value:.1f} {unit} "
                        f"(threshold {threshold:.1f} {unit})"
                    )
    return drifts
