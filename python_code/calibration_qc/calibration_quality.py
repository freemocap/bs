"""
Self-contained quality metrics for a single freemocap/anipose camera calibration.

Everything here is computed from the calibration toml plus the charuco 2D
detections freemocap saves next to it
(`output_data/raw_data/charuco_2dData_numCams_numFrames_numTrackedPoints_pixelXY.npy`),
so it does not depend on freemocap's own (unsaved) reprojection error.

Metrics:
- reprojection error: triangulate every charuco corner from all cameras that saw it,
  reproject into each camera, and take the pixel distance. Measures internal consistency.
- board geometry: distance between neighbouring triangulated corners vs the known
  charuco square size. An external, physical check of scale and accuracy.
- image coverage: fraction of an 8x8 image grid with at least one detection. Low
  coverage means distortion/intrinsics are poorly constrained.
- board view angle: angle between the board normal and each camera's line of sight.
  If a camera only ever saw the board face-on, its focal length and distance are
  nearly interchangeable, so its intrinsics/position are weakly determined.

Robust statistics (median, p95, fraction within tolerance) are used throughout,
because a handful of charuco misdetections produce huge outliers.
"""
import hashlib
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import toml
from pydantic import BaseModel, ConfigDict

CHARUCO_2D_FILENAME = "charuco_2dData_numCams_numFrames_numTrackedPoints_pixelXY.npy"
COVERAGE_GRID_CELLS = 8
BOARD_EDGE_TOLERANCE_MM = 2.0
QC_VERSION = 1

# Warning thresholds. These are first guesses from a couple of Scholl Lab calibrations
# (good cameras: median ~0.3-1.2 px, p95 ~1.3-4.5 px, board edge within 0.6%) - tune
# them once the full set of calibrations has been run.
REPROJECTION_MEDIAN_PX_WARN = 1.5
REPROJECTION_P95_PX_WARN = 4.0
BOARD_SCALE_ERROR_PCT_WARN = 1.0
BOARD_WITHIN_TOLERANCE_FRACTION_WARN = 0.85
IMAGE_COVERAGE_FRACTION_WARN = 0.35
BOARD_VIEW_ANGLE_P90_DEG_WARN = 30.0
MIN_FRAMES_DETECTED_WARN = 200


class CameraCalibration(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    key: str  # toml section, e.g. "cam_0"
    name: str  # full freemocap name, e.g. "24676894_synchronized_corrected"
    image_size: tuple[int, int]  # (width, height)
    matrix: np.ndarray  # (3, 3)
    distortions: np.ndarray  # (5,)
    rvec: np.ndarray  # (3,) world -> camera Rodrigues rotation
    tvec: np.ndarray  # (3,) world -> camera translation, mm

    @property
    def camera_id(self) -> str:
        """Stable identifier across calibrations: the Basler serial number prefix."""
        return self.name.split("_")[0]

    @property
    def rotation_matrix(self) -> np.ndarray:
        return cv2.Rodrigues(self.rvec)[0]

    @property
    def center(self) -> np.ndarray:
        """Camera center in world coordinates, mm."""
        return -self.rotation_matrix.T @ self.tvec

    @property
    def focal_length_px(self) -> float:
        return float(self.matrix[0, 0])

    @property
    def k1(self) -> float:
        return float(self.distortions[0])

    @property
    def projection_matrix(self) -> np.ndarray:
        """3x4 [R|t] in normalized (undistorted, K-removed) camera coordinates."""
        return np.hstack([self.rotation_matrix, self.tvec[:, None]])


class CalibrationData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    toml_path: Path
    cameras: list[CameraCalibration]
    metadata: dict

    @classmethod
    def from_toml(cls, toml_path: Path | str) -> "CalibrationData":
        toml_path = Path(toml_path)
        raw = toml.load(toml_path)
        cameras = []
        # anipose/freemocap order cameras by sorted toml key; the 2D data array uses the same order
        for key in sorted(k for k in raw if k != "metadata"):
            section = raw[key]
            cameras.append(
                CameraCalibration(
                    key=key,
                    name=section["name"],
                    image_size=tuple(section["size"]),
                    matrix=np.asarray(section["matrix"], dtype=float),
                    distortions=np.asarray(section["distortions"], dtype=float),
                    rvec=np.asarray(section["rotation"], dtype=float),
                    tvec=np.asarray(section["translation"], dtype=float),
                )
            )
        return cls(toml_path=toml_path, cameras=cameras, metadata=raw.get("metadata", {}))

    @property
    def calibration_folder(self) -> Path:
        return self.toml_path.parent

    @property
    def charuco_2d_path(self) -> Path:
        return self.calibration_folder / "output_data" / "raw_data" / CHARUCO_2D_FILENAME

    @property
    def square_size_mm(self) -> float | None:
        size = self.metadata.get("charuco_square_size")
        return float(size) if size is not None else None

    @property
    def board_inner_corners(self) -> tuple[int, int] | None:
        """(columns, rows) of inner charuco corners, parsed from the stored board description."""
        description = self.metadata.get("charuco_board_object", "")
        width = re.search(r"number_of_squares_width=(\d+)", description)
        height = re.search(r"number_of_squares_height=(\d+)", description)
        if width is None or height is None:
            return None
        return int(width.group(1)) - 1, int(height.group(1)) - 1

    @property
    def date_time_calibrated(self) -> str | None:
        return self.metadata.get("date_time_calibrated")

    @property
    def videos_belong_to_this_folder(self) -> bool | None:
        """
        Whether the toml was produced from this folder's calibration videos (vs copied in
        from another session). Compared by session folder name so it works on copies of
        the data (e.g. Dropbox) where the absolute lab-machine path differs.
        """
        recorded = self.metadata.get("path_to_recorded_videos")
        if recorded is None:
            return None
        recorded_session = Path(recorded).parent.parent.name
        return recorded_session == self.calibration_folder.parent.name

    def content_hash(self) -> str:
        """Hash of the camera parameters only, so copies of the same calibration dedupe
        even if their metadata (e.g. a quality section) differs."""
        digest = hashlib.md5()
        for cam in self.cameras:
            for array in (cam.matrix, cam.distortions, cam.rvec, cam.tvec):
                digest.update(np.round(array, 9).tobytes())
        return digest.hexdigest()


class CameraQuality(BaseModel):
    camera_id: str
    n_frames_detected: int
    n_observations: int
    reprojection_error_px_median: float | None
    reprojection_error_px_p95: float | None
    image_coverage_fraction: float
    board_view_angle_deg_p10: float | None
    board_view_angle_deg_p50: float | None
    board_view_angle_deg_p90: float | None
    focal_length_px: float
    k1: float
    # filled in by rig_drift when this calibration is compared against others
    drift_position_mm: float | None = None
    drift_rotation_deg: float | None = None
    drift_focal_length_pct: float | None = None


class CalibrationQuality(BaseModel):
    toml_path: Path
    date_time_calibrated: str | None
    computed_at: str
    qc_version: int = QC_VERSION
    has_2d_data: bool
    videos_belong_to_this_folder: bool | None
    n_frames: int | None = None
    reprojection_error_px_median: float | None = None
    reprojection_error_px_p95: float | None = None
    board_square_size_mm: float | None = None
    board_edge_mm_median: float | None = None
    board_edge_scale_error_pct: float | None = None
    board_edge_within_tolerance_fraction: float | None = None
    board_edge_tolerance_mm: float = BOARD_EDGE_TOLERANCE_MM
    cameras: dict[str, CameraQuality]
    flags: list[str] = []


def _nan_stat(values: np.ndarray, fn, *args) -> float | None:
    values = values[np.isfinite(values)]
    return float(fn(values, *args)) if values.size else None


def load_charuco_2d(path: Path) -> np.ndarray:
    """(n_cameras, n_frames, n_points, 2) float array with NaN for missing detections.
    freemocap saves this as an object array, hence allow_pickle."""
    return np.load(path, allow_pickle=True).astype(float)


def undistort_to_normalized(cameras: list[CameraCalibration], points_2d: np.ndarray) -> np.ndarray:
    normalized = np.full_like(points_2d, np.nan)
    for i, cam in enumerate(cameras):
        valid = np.isfinite(points_2d[i]).all(axis=-1)
        if valid.any():
            normalized[i][valid] = cv2.undistortPoints(
                points_2d[i][valid].reshape(-1, 1, 2), cam.matrix, cam.distortions
            ).reshape(-1, 2)
    return normalized


def triangulate_dlt(cameras: list[CameraCalibration], normalized: np.ndarray, min_cameras: int = 2) -> np.ndarray:
    """
    Batched linear (DLT) triangulation.
    normalized: (n_cameras, n_points, 2) undistorted normalized coords, NaN where missing.
    Returns (n_points, 3), NaN where fewer than `min_cameras` saw the point.
    """
    n_cameras, n_points, _ = normalized.shape
    design = np.zeros((n_points, 2 * n_cameras, 4))
    seen = np.isfinite(normalized).all(axis=-1)  # (C, P)
    for i, cam in enumerate(cameras):
        projection = cam.projection_matrix
        x = np.where(seen[i], normalized[i, :, 0], 0.0)[:, None]
        y = np.where(seen[i], normalized[i, :, 1], 0.0)[:, None]
        mask = seen[i][:, None]
        design[:, 2 * i] = (x * projection[2] - projection[0]) * mask
        design[:, 2 * i + 1] = (y * projection[2] - projection[1]) * mask

    points_3d = np.full((n_points, 3), np.nan)
    enough = seen.sum(axis=0) >= min_cameras
    if enough.any():
        _, _, vt = np.linalg.svd(design[enough])
        homogeneous = vt[:, -1]
        points_3d[enough] = homogeneous[:, :3] / homogeneous[:, 3:4]
    return points_3d


def reprojection_errors(cameras: list[CameraCalibration], points_3d: np.ndarray, points_2d: np.ndarray) -> np.ndarray:
    """(n_cameras, n_points) pixel error, NaN where the camera had no detection or the point no triangulation."""
    errors = np.full(points_2d.shape[:2], np.nan)
    valid_3d = np.isfinite(points_3d).all(axis=-1)
    for i, cam in enumerate(cameras):
        valid = valid_3d & np.isfinite(points_2d[i]).all(axis=-1)
        if not valid.any():
            continue
        projected, _ = cv2.projectPoints(points_3d[valid], cam.rvec, cam.tvec, cam.matrix, cam.distortions)
        errors[i, valid] = np.linalg.norm(projected.reshape(-1, 2) - points_2d[i, valid], axis=-1)
    return errors


def board_edge_lengths(board_points: np.ndarray, inner_corners: tuple[int, int]) -> np.ndarray:
    """Distances between horizontally and vertically adjacent corners. board_points: (n_frames, n_corners, 3)."""
    columns, rows = inner_corners
    grid = board_points.reshape(-1, rows, columns, 3)  # charuco corner ids are row-major
    horizontal = np.linalg.norm(np.diff(grid, axis=2), axis=-1).ravel()
    vertical = np.linalg.norm(np.diff(grid, axis=1), axis=-1).ravel()
    edges = np.concatenate([horizontal, vertical])
    return edges[np.isfinite(edges)]


def image_coverage(points_2d_camera: np.ndarray, image_size: tuple[int, int], cells: int = COVERAGE_GRID_CELLS) -> float:
    points = points_2d_camera.reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=-1)]
    width, height = image_size
    inside = (points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)
    points = points[inside]
    if points.size == 0:
        return 0.0
    cell_x = (points[:, 0] / width * cells).astype(int)
    cell_y = (points[:, 1] / height * cells).astype(int)
    return len(set(zip(cell_x.tolist(), cell_y.tolist()))) / cells**2


def board_view_angles(camera: CameraCalibration, board_points: np.ndarray, seen_by_camera: np.ndarray) -> np.ndarray:
    """
    Per frame, the angle (deg) between the board plane normal and the camera's ray to the board center.
    board_points: (n_frames, n_corners, 3); seen_by_camera: (n_frames,) frames where this camera detected the board.
    """
    complete = np.isfinite(board_points).all(axis=(1, 2)) & seen_by_camera
    frames = board_points[complete]
    if frames.size == 0:
        return np.array([])
    centers = frames.mean(axis=1)
    _, _, vt = np.linalg.svd(frames - centers[:, None, :])
    normals = vt[:, -1]
    rays = centers - camera.center
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    cosine = np.abs(np.sum(normals * rays, axis=-1)).clip(0, 1)
    return np.degrees(np.arccos(cosine))


def compute_calibration_quality(toml_path: Path | str) -> CalibrationQuality:
    calibration = CalibrationData.from_toml(toml_path)
    computed_at = datetime.now().isoformat(timespec="seconds")
    camera_qualities = {
        cam.camera_id: CameraQuality(
            camera_id=cam.camera_id,
            n_frames_detected=0,
            n_observations=0,
            reprojection_error_px_median=None,
            reprojection_error_px_p95=None,
            image_coverage_fraction=0.0,
            board_view_angle_deg_p10=None,
            board_view_angle_deg_p50=None,
            board_view_angle_deg_p90=None,
            focal_length_px=cam.focal_length_px,
            k1=cam.k1,
        )
        for cam in calibration.cameras
    }
    quality = CalibrationQuality(
        toml_path=calibration.toml_path,
        date_time_calibrated=calibration.date_time_calibrated,
        computed_at=computed_at,
        has_2d_data=calibration.charuco_2d_path.exists(),
        videos_belong_to_this_folder=calibration.videos_belong_to_this_folder,
        board_square_size_mm=calibration.square_size_mm,
        cameras=camera_qualities,
    )
    if not quality.has_2d_data:
        quality.flags = flag_quality(quality)
        return quality

    points_2d = load_charuco_2d(calibration.charuco_2d_path)
    n_cameras, n_frames, n_corners, _ = points_2d.shape
    if n_cameras != len(calibration.cameras):
        raise ValueError(
            f"{calibration.charuco_2d_path} has {n_cameras} cameras but {toml_path} has {len(calibration.cameras)}"
        )
    quality.n_frames = n_frames

    flat_2d = points_2d.reshape(n_cameras, n_frames * n_corners, 2)
    points_3d = triangulate_dlt(calibration.cameras, undistort_to_normalized(calibration.cameras, flat_2d))
    errors = reprojection_errors(calibration.cameras, points_3d, flat_2d)
    quality.reprojection_error_px_median = _nan_stat(errors, np.median)
    quality.reprojection_error_px_p95 = _nan_stat(errors, np.percentile, 95)

    board_points = points_3d.reshape(n_frames, n_corners, 3)
    inner_corners = calibration.board_inner_corners
    if inner_corners is not None and inner_corners[0] * inner_corners[1] == n_corners and quality.board_square_size_mm:
        edges = board_edge_lengths(board_points, inner_corners)
        if edges.size:
            square = quality.board_square_size_mm
            quality.board_edge_mm_median = float(np.median(edges))
            quality.board_edge_scale_error_pct = 100 * (quality.board_edge_mm_median - square) / square
            quality.board_edge_within_tolerance_fraction = float(np.mean(np.abs(edges - square) <= BOARD_EDGE_TOLERANCE_MM))

    for i, cam in enumerate(calibration.cameras):
        camera_quality = camera_qualities[cam.camera_id]
        detected = np.isfinite(points_2d[i]).all(axis=-1)  # (frames, corners)
        camera_quality.n_frames_detected = int(detected.any(axis=-1).sum())
        camera_quality.n_observations = int(np.isfinite(errors[i]).sum())
        camera_quality.reprojection_error_px_median = _nan_stat(errors[i], np.median)
        camera_quality.reprojection_error_px_p95 = _nan_stat(errors[i], np.percentile, 95)
        camera_quality.image_coverage_fraction = image_coverage(points_2d[i], cam.image_size)
        angles = board_view_angles(cam, board_points, detected.any(axis=-1))
        if angles.size:
            p10, p50, p90 = np.percentile(angles, [10, 50, 90])
            camera_quality.board_view_angle_deg_p10 = float(p10)
            camera_quality.board_view_angle_deg_p50 = float(p50)
            camera_quality.board_view_angle_deg_p90 = float(p90)
    quality.flags = flag_quality(quality)
    return quality


def flag_quality(quality: CalibrationQuality) -> list[str]:
    """Human-readable warnings for metrics outside the thresholds above."""
    flags = []
    if not quality.has_2d_data:
        flags.append(f"no charuco 2D data ({CHARUCO_2D_FILENAME}) - only drift can be assessed")
    if quality.videos_belong_to_this_folder is False:
        flags.append("toml was calibrated from another session's videos; 2D data in this folder may not match it")
    if not quality.has_2d_data:
        return flags

    if quality.board_edge_scale_error_pct is None:
        flags.append("could not check board geometry (unknown board layout or square size)")
    else:
        if abs(quality.board_edge_scale_error_pct) > BOARD_SCALE_ERROR_PCT_WARN:
            flags.append(
                f"board scale off by {quality.board_edge_scale_error_pct:+.2f}% "
                f"(median edge {quality.board_edge_mm_median:.2f} mm vs {quality.board_square_size_mm} mm)"
            )
        if quality.board_edge_within_tolerance_fraction < BOARD_WITHIN_TOLERANCE_FRACTION_WARN:
            flags.append(
                f"only {100 * quality.board_edge_within_tolerance_fraction:.0f}% of board edges within "
                f"{BOARD_EDGE_TOLERANCE_MM} mm"
            )

    for camera_id, cam in quality.cameras.items():
        if cam.n_frames_detected < MIN_FRAMES_DETECTED_WARN:
            flags.append(f"{camera_id}: board seen in only {cam.n_frames_detected} frames")
        if cam.reprojection_error_px_median is not None and cam.reprojection_error_px_median > REPROJECTION_MEDIAN_PX_WARN:
            flags.append(f"{camera_id}: median reprojection error {cam.reprojection_error_px_median:.2f} px")
        if cam.reprojection_error_px_p95 is not None and cam.reprojection_error_px_p95 > REPROJECTION_P95_PX_WARN:
            flags.append(f"{camera_id}: p95 reprojection error {cam.reprojection_error_px_p95:.2f} px")
        if cam.image_coverage_fraction < IMAGE_COVERAGE_FRACTION_WARN:
            flags.append(f"{camera_id}: board covered only {100 * cam.image_coverage_fraction:.0f}% of the image")
        if cam.board_view_angle_deg_p90 is not None and cam.board_view_angle_deg_p90 < BOARD_VIEW_ANGLE_P90_DEG_WARN:
            flags.append(
                f"{camera_id}: board mostly seen face-on (p90 tilt {cam.board_view_angle_deg_p90:.0f} deg) - "
                f"focal length and distance poorly separated"
            )
    return flags


if __name__ == "__main__":
    example = Path(
        "/Users/philipqueen/Library/CloudStorage/Dropbox/VisBehavDev/data/example_recordings/"
        "session_2025-10-14_ferret_420_E05/calibration/session_2025-07-11_camera_calibration.toml"
    )
    print(compute_calibration_quality(example).model_dump_json(indent=2))
