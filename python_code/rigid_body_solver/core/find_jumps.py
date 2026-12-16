import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt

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
    recording = RecordingFolder.from_folder_path("/Users/philipqueen/session_2026-03-13_ferret_403_P46_E4/full_recording/")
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
    total_frames = quaternions.shape[0] - 2  # -2 since first and last frame are dropped
    thresholds_deg = [5, 10, 20]
    jump_frames_count = {}
    for threshold in thresholds_deg:
        jump_frames = np.where(discrepancy > np.radians(threshold))[0] + 1
        # +1 aligns the frames with the original frame number
        jump_frames_count[threshold] = jump_frames.shape[0]

    print(f"Jump report for recording: {recording.recording_name}")
    for threshold, frame_count in jump_frames_count.items():
        print(f"Using threshold of {threshold} degrees of discrepancy")
        print(f"\tNumber of jumps: {frame_count}")
        print(f"\tPercent of frames with jumps: {(frame_count / (total_frames)*100):0.4f}%")

    frame_numbers = np.arange(0, total_frames)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(frame_numbers, np.degrees(discrepancy), label="discrepancy")
    for threshold, color in zip(thresholds_deg, ["green", "blue", "red"]):
        ax.axhline(threshold, color=color, label=f"{threshold} degrees")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Discrepancy (degrees)")
    ax.set_title("Rotation jump discrepancy: Baseline")
    ax.legend()
    plt.savefig("baseline_discrepancy.png")
