import numpy as np
from numpy.typing import NDArray
from python_code.kinematics_core.rigid_body_kinematics_model import RigidBodyKinematics
from python_code.utilities.folder_utilities.recording_folder import RecordingFolder

def relative_angle(
    q1: NDArray[np.float64],
    q2: NDArray[np.float64]
) -> NDArray[np.float64]:
    # quaternions are normalized before this, so we don't need to divide by magnitudes
    dot = np.abs(np.sum(q1*q2, axis=-1))
    dot = np.clip(dot, 0, 1) # ensure arccos gets a valid input
    return 2 * np.arccos(dot)


if __name__ == "__main__":
    recording = RecordingFolder.from_folder_path("")
    skull = RigidBodyKinematics.load_from_disk(
        kinematics_csv_path=recording.mocap_solver_output / "skull_kinematics.csv",
        reference_geometry_json_path=recording.mocap_solver_output / "skull_reference_geometry.json"
    )

    quaternions = skull.quaternions_wxyz

    # compute quaternioln angles, vectorized
    q_prev_to_q_current = relative_angle(quaternions[1:-1], quaternions[:-2])
    q_current_to_q_next = relative_angle(quaternions[1:-1], quaternions[2:])
    q_prev_to_q_next = relative_angle(quaternions[:-2], quaternions[2:])

    discrepancy = q_prev_to_q_current + q_current_to_q_next - q_prev_to_q_next
    med = np.median(discrepancy)
    mad = np.median(np.abs(discrepancy - med))
    std = mad * 1.4826  # this scales MAD to the standard deviation for normal distributions
    multiplier = 5  # set our cutoff to this many standard deviations
    jump_frames = np.where(discrepancy > med + (multiplier * std))[0] + 1
    # +1 aligns the frames with the original frame number

    print(f"number of jump frames for recording {recording.recording_name} is {jump_frames.shape[0]}")
