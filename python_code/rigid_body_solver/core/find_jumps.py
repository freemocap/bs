from pathlib import Path
import numpy as np
from numpy.typing import NDArray
from python_code.kinematics_core.rigid_body_kinematics_model import RigidBodyKinematics
from python_code.utilities.folder_utilities.recording_folder import RecordingFolder

def relative_angle(
    q1: NDArray[np.float64],
    q2: NDArray[np.float64]
) -> float_64:
    dot = np.abs(np.dot(q1, q2))
    return 2 * np.arccos(dot)


if __name__ == "__main__":
    recording = RecordingFolder.from_folder_path("")
    skull = RigidBodyKinematics.load_from_disk(
        kinematics_csv_path=recording.mocap_solver_output / "skull_kinematics.csv",
        reference_geometry_json_path=recording.mocap_solver_output / "skull_reference_geometry.json"
    )

    quaternions = skull.quaternions_wxyz
