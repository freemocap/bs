from pathlib import Path
from typing import Literal
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from python_code.ferret_gaze.eye_kinematics.ferret_eyeball_reference_geometry import NUM_PUPIL_POINTS
from python_code.kinematics_core.angular_velocity_trajectory_model import AngularVelocityTrajectory
from python_code.kinematics_core.angular_acceleration_trajectory_model import AngularAccelerationTrajectory
from python_code.kinematics_core.quaternion_trajectory_model import QuaternionTrajectory
from python_code.kinematics_core.rigid_body_kinematics_model import RigidBodyKinematics
from python_code.kinematics_core.timeseries_model import Timeseries


class FerretGazeKinematics(BaseModel):
    """
    COORDINATE SYSTEM:
        Origin: Eye center [0, 0, 0]
        Body frame = eyeball (optical) frame: +Z = optical axis, +Y = up, +X = subject's left.

    OPTICAL vs VISUAL AXIS:
        The quaternions track the eyeball, so their +Z is the OPTICAL axis
        (optical_axis_directions, keypoint optical_axis_target). Gaze outputs
        (gaze_directions, horizontal/vertical angles, keypoint gaze_target) follow
        the VISUAL axis: a fixed eye-frame direction (angle kappa) read from the
        gaze_target keypoint of the reference geometry. Outputs written before the
        visual axis was added have gaze_target on +Z, so for them the two coincide.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        arbitrary_types_allowed=True,
    )

    name: str = Field(min_length=1)
    kinematics: RigidBodyKinematics
    tracked_pupil_center_world_mm: NDArray[np.float64] | None = None  # (N, 3)
    tracked_pupil_points_world_mm: NDArray[np.float64] | None = None  # (N, 8, 3)

    @model_validator(mode="after")
    def validate_tracked_pupil_shapes(self) -> "FerretGazeKinematics":
        n_frames = self.n_frames
        if self.tracked_pupil_center_world_mm is not None:
            if self.tracked_pupil_center_world_mm.shape != (n_frames, 3):
                raise ValueError(
                    f"tracked_pupil_center_world_mm shape {self.tracked_pupil_center_world_mm.shape} "
                    f"!= ({n_frames}, 3)"
                )
        if self.tracked_pupil_points_world_mm is not None:
            if self.tracked_pupil_points_world_mm.shape != (n_frames, NUM_PUPIL_POINTS, 3):
                raise ValueError(
                    f"tracked_pupil_points_world_mm shape {self.tracked_pupil_points_world_mm.shape} "
                    f"!= ({n_frames}, {NUM_PUPIL_POINTS}, 3)"
                )
        return self

    @classmethod
    def from_rigid_body_kinematics(
        cls,
        rigid_body_kinematics: RigidBodyKinematics,
        tracked_pupil_center_world_mm: NDArray[np.float64] | None = None,
        tracked_pupil_points_world_mm: NDArray[np.float64] | None = None,
    ) -> "FerretGazeKinematics":
        return cls(
            name=rigid_body_kinematics.name,
            kinematics=rigid_body_kinematics,
            tracked_pupil_center_world_mm=tracked_pupil_center_world_mm,
            tracked_pupil_points_world_mm=tracked_pupil_points_world_mm,
        )


    @classmethod
    def load_from_directory(cls, eye_name: str, input_directory: str | Path) -> "FerretGazeKinematics":
        """Load FerretEyeKinematics from disk."""
        if eye_name not in  ['left_gaze', 'right_gaze']:
            raise ValueError(
                f"Unexpected eye_name '{eye_name}'. Expected 'left_gaze' or 'right_gaze'."
            )
        reference_geometry_path = Path(input_directory) / f"{eye_name}_reference_geometry.json"
        kinematics_csv_path = Path(input_directory) / f"{eye_name}_kinematics.csv"

        return cls.load_from_data_paths(
            gaze_kinematics_path=kinematics_csv_path,
            reference_geometry_path=reference_geometry_path
        )

    @classmethod
    def load_from_data_paths(
        cls,
        gaze_kinematics_path: str | Path,
        reference_geometry_path: str | Path,
    ) -> "FerretGazeKinematics":
        eye_name = "left_gaze" if "left" in Path(gaze_kinematics_path).name else "right_gaze"

        kinematics = RigidBodyKinematics.load_from_disk(
            kinematics_csv_path=Path(gaze_kinematics_path),
            reference_geometry_json_path=Path(reference_geometry_path),
        )

        return FerretGazeKinematics.from_rigid_body_kinematics(kinematics)


    def _build_gaze_kinematics_dataframe(self) -> "pl.DataFrame":
        from python_code.kinematics_core.kinematics_serialization import (
            kinematics_to_tidy_dataframe,
            _build_vector_chunk,
        )
        import polars as pl

        # Build base dataframe from RigidBodyKinematics
        df = kinematics_to_tidy_dataframe(self.kinematics)

        # Append horizontal and vertical degree trajectories
        frame_indices = np.arange(self.n_frames, dtype=np.int64)
        angle_trajectories = {
            "gaze_angle": (self.horizontal_degrees, self.vertical_degrees),
            "optical_axis_angle": (
                self.optical_axis_horizontal_degrees,
                self.optical_axis_vertical_degrees,
            ),
        }
        extra_chunks = [
            _build_vector_chunk(
                frame_indices=frame_indices,
                timestamps=self.timestamps,
                values=values[:, np.newaxis],
                trajectory_name=trajectory_name,
                component_names=[component_name],
                units="degrees",
            )
            for trajectory_name, (horizontal, vertical) in angle_trajectories.items()
            for component_name, values in (("horizontal", horizontal), ("vertical", vertical))
        ]

        return pl.concat([df] + extra_chunks).sort(by="frame")

    def _build_gaze_kinematics_parquet_dataframe(self) -> "pl.DataFrame":
        """
        Build the dataframe written to the parquet output.

        Includes everything in the CSV dataframe plus the actual tracked pupil
        positions in world space (real per-frame detections, not idealized
        geometry, already projected to world by the caller - see
        project_tracked_pupil_to_world()). These are parquet-only, not written
        to the CSV.
        """
        from python_code.kinematics_core.kinematics_serialization import _build_vector_chunk
        import polars as pl

        df = self._build_gaze_kinematics_dataframe()

        frame_indices = np.arange(self.n_frames, dtype=np.int64)
        tracked_pupil_chunks = []

        if self.tracked_pupil_center_world_mm is not None:
            tracked_pupil_chunks.append(_build_vector_chunk(
                frame_indices=frame_indices,
                timestamps=self.timestamps,
                values=self.tracked_pupil_center_world_mm,
                trajectory_name="tracked_pupil__pupil_center",
                component_names=["x", "y", "z"],
                units="mm",
            ))
        if self.tracked_pupil_points_world_mm is not None:
            for point_index in range(NUM_PUPIL_POINTS):
                tracked_pupil_chunks.append(_build_vector_chunk(
                    frame_indices=frame_indices,
                    timestamps=self.timestamps,
                    values=self.tracked_pupil_points_world_mm[:, point_index, :],
                    trajectory_name=f"tracked_pupil__p{point_index + 1}",
                    component_names=["x", "y", "z"],
                    units="mm",
                ))

        if not tracked_pupil_chunks:
            return df

        return pl.concat([df] + tracked_pupil_chunks).sort(by="frame")

    def save_to_disk(self, output_directory: str | Path) -> None:
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        # Save reference geometry JSON (same as base save_to_disk)
        reference_geometry_path = output_directory / f"{self.name}_reference_geometry.json"
        self.kinematics.reference_geometry.to_json_file(path=reference_geometry_path)

        # Save kinematics CSV and parquet, built independently: the parquet
        # additionally carries the tracked pupil world-space trajectories,
        # which are not written to the CSV.
        kinematics_csv_path = output_directory / f"{self.name}_kinematics.csv"
        kinematics_parquet_path = output_directory / f"{self.name}_kinematics.parquet"
        self._build_gaze_kinematics_dataframe().write_csv(file=kinematics_csv_path)
        self._build_gaze_kinematics_parquet_dataframe().write_parquet(file=kinematics_parquet_path)


    # =========================================================================
    # Convenience properties
    # =========================================================================

    @property
    def timestamps(self) -> NDArray[np.float64]:
        return self.kinematics.timestamps

    @property
    def framerate_hz(self) -> float:
        return self.kinematics.framerate_hz

    @property
    def n_frames(self) -> int:
        return self.kinematics.n_frames

    @property
    def duration_seconds(self) -> float:
        return self.kinematics.duration

    @property
    def eye_side(self) -> Literal["left", "right"]:
        return "right" if "right" in self.name.lower() else "left"

    # =========================================================================
    # gaze_kinematics kinematics accessors
    # =========================================================================

    @property
    def orientations(self) -> QuaternionTrajectory:
        return self.kinematics.orientations

    @property
    def quaternions_wxyz(self) -> NDArray[np.float64]:
        return self.kinematics.quaternions_wxyz

    @property
    def angular_velocity_trajectory(self) -> AngularVelocityTrajectory:
        return self.kinematics.angular_velocity_trajectory

    @property
    def angular_velocity_global(self) -> NDArray[np.float64]:
        return self.kinematics.angular_velocity_global

    @property
    def angular_velocity_local(self) -> NDArray[np.float64]:
        return self.kinematics.angular_velocity_local

    @property
    def angular_speed(self) -> Timeseries:
        return self.kinematics.angular_speed

    # =========================================================================
    # Angular Acceleration accessors
    # =========================================================================

    @property
    def angular_acceleration_trajectory(self) -> AngularAccelerationTrajectory:
        return self.kinematics.angular_acceleration_trajectory

    @property
    def angular_acceleration_global(self) -> NDArray[np.float64]:
        return self.kinematics.angular_acceleration_global

    @property
    def angular_acceleration_local(self) -> NDArray[np.float64]:
        return self.kinematics.angular_acceleration_local

    @property
    def angular_acceleration_magnitude(self) -> Timeseries:
        return self.kinematics.angular_acceleration_magnitude

    # =========================================================================
    # Gaze direction (Eye and Skull Movements)
    # =========================================================================

    @property
    def visual_axis_in_eye_frame(self) -> NDArray[np.float64]:
        """
        Visual axis as a unit vector in the eyeball (optical) frame.

        Read from the gaze_target keypoint of the reference geometry, so it is
        self-describing on load. Falls back to +Z (optical axis) if gaze_target
        is missing.
        """
        geometry = self.kinematics.reference_geometry
        if "gaze_target" not in geometry.keypoints:
            return np.array([0.0, 0.0, 1.0])
        v = geometry.get_keypoint_position("gaze_target") - geometry.get_keypoint_position("eyeball_center")
        return v / np.linalg.norm(v)

    @property
    def gaze_directions(self) -> NDArray[np.float64]:
        """
        Gaze direction (unit vector) over time, along the VISUAL axis.

        This is visual_axis_in_eye_frame rotated by the current orientation.

        Returns:
            (N, 3) array of unit vectors
        """
        return self.kinematics.orientations.rotate_vector(self.visual_axis_in_eye_frame)

    @property
    def optical_axis_directions(self) -> NDArray[np.float64]:
        """
        Optical axis direction (unit vector) over time.

        This is the +Z axis of the eyeball frame rotated by the current orientation.

        Returns:
            (N, 3) array of unit vectors
        """
        return self.kinematics.orientations.rotate_vector(np.array([0.0, 0.0, 1.0]))

    @property
    def _anatomical_horizontal_sign(self) -> float:
        """
        Sign multiplier for Y component

        +Y points to subject's left (right hand coordinate system).
        - LEFT eye: +Y = subject left → gaze pointed out of head → sign = +1 → Rest gaze aligned more towards +Y
        - RIGHT eye: +Y = subject left → gaze pointed into head → sign = -1 → Rest gaze aligned more towards -Y
        """
        return 1.0 if self.eye_side == "left" else -1.0

    def _horizontal_radians_of(self, directions: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.arctan2(directions[:, 0], directions[:, 1] * self._anatomical_horizontal_sign)

    @staticmethod
    def _vertical_radians_of(directions: NDArray[np.float64]) -> NDArray[np.float64]:
        horizontal = np.sqrt(directions[:, 0] ** 2 + directions[:, 1] ** 2)
        return np.arctan2(directions[:, 2], horizontal)

    @property
    def horizontal_radians(self) -> NDArray[np.float64]:
        """
        Azimuth angle (horizontal gaze direction, visual axis) in radians.

        Positive = looking more +X (subject's left)
        Zero = looking straight ahead (+Y for left eye/-Y for right eye)
        """
        return self._horizontal_radians_of(self.gaze_directions)

    @property
    def vertical_radians(self) -> NDArray[np.float64]:
        """
        Elevation angle (vertical gaze direction, visual axis) in radians.

        Positive = looking up (+Z)
        Zero = looking along skull (XY) plane
        """
        return self._vertical_radians_of(self.gaze_directions)

    @property
    def horizontal_degrees(self) -> NDArray[np.float64]:
        return np.degrees(self.horizontal_radians)

    @property
    def vertical_degrees(self) -> NDArray[np.float64]:
        return np.degrees(self.vertical_radians)

    @property
    def optical_axis_horizontal_degrees(self) -> NDArray[np.float64]:
        """Same convention as horizontal_degrees, for the optical axis."""
        return np.degrees(self._horizontal_radians_of(self.optical_axis_directions))

    @property
    def optical_axis_vertical_degrees(self) -> NDArray[np.float64]:
        """Same convention as vertical_degrees, for the optical axis."""
        return np.degrees(self._vertical_radians_of(self.optical_axis_directions))

    # =========================================================================
    # Gaze velocity (numerical derivative of azimuth / elevation)
    # =========================================================================

    @property
    def horizontal_velocity(self) -> Timeseries:
        """
        Rate of change of azimuth angle (rad/s).

        Computed via central differences (np.gradient). Positive = gaze
        moving in the positive azimuth direction.
        """
        return Timeseries(
            name="horizontal_velocity",
            timestamps=self.timestamps,
            values=np.gradient(self.horizontal_radians, self.timestamps),
        )

    @property
    def vertical_velocity(self) -> Timeseries:
        """
        Rate of change of elevation angle (rad/s).

        Computed via central differences (np.gradient). Positive = gaze
        moving upward.
        """
        return Timeseries(
            name="vertical_velocity",
            timestamps=self.timestamps,
            values=np.gradient(self.vertical_radians, self.timestamps),
        )

    # =========================================================================
    # Gaze acceleration (numerical derivative of velocity)
    # =========================================================================

    @property
    def horizontal_acceleration(self) -> Timeseries:
        """
        Rate of change of horizontal gaze velocity (rad/s²).

        Computed via central differences applied to horizontal_velocity.
        Two numerical differentiations amplify noise — consider smoothing
        the source data if this is used for saccade detection.
        """
        return Timeseries(
            name="horizontal_acceleration",
            timestamps=self.timestamps,
            values=np.gradient(self.horizontal_velocity.values, self.timestamps),
        )

    @property
    def vertical_acceleration(self) -> Timeseries:
        """
        Rate of change of vertical gaze velocity (rad/s²).

        Computed via central differences applied to vertical_velocity.
        Two numerical differentiations amplify noise — consider smoothing
        the source data if this is used for saccade detection.
        """
        return Timeseries(
            name="vertical_acceleration",
            timestamps=self.timestamps,
            values=np.gradient(self.vertical_velocity.values, self.timestamps),
        )


