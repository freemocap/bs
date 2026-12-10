import numpy as np
from numpy.typing import NDArray

def rotation_to_quaternion(R: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Based on algorithm presented in:
    https://www.euclideanspace.com/maths/geometry/rotations/conversions/matrixToQuaternion/

    This achieves decent numerical stability by ensuring S isn't too close to 0, which would
    cause issues due to the division by S, and by making sure we don't take the square root
    of a negative number

    In practice, I would use a faster library option, like using scipy's spatial transform
    module's Rotation object like: quat = Rotation.from_matrix(R).as_quat()
    Returns:
        quaternion in [w, x, y, z] order, shape (4,)
    """
    if R.shape != (3,3):
        raise ValueError("R must be a 3x3 rotation matrix")

    tr = R[0, 0] + R[1, 1] + R[2, 2]

    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S

    return np.array([qw, qx, qy, qz])

def initialize_poses(
    X: NDArray[np.float64],
    Y: NDArray[np.float64]
) -> tuple[NDArray[np.float64],NDArray[np.float64]]:
    """
        Input arrays are of the shape (N, 3)
        X is the measured points
        Y is the reference points

        Returns:
            quaternion in [w, x, y, z] order, shape (4,)
            translation, shape (3,)
    """
    mask = ~np.isnan(X).any(axis=1)  # mask for non-NaN points
    if mask.sum() < 3:
        raise RuntimeError("Not enough valid points to run initialization")

    X = X[mask]
    Y = Y[mask]

    X_center = X.mean(axis=0)
    centered_X = X - X_center

    Y_center = Y.mean(axis=0)
    centered_Y = Y - Y_center

    U, S, Vh = np.linalg.svd(centered_X.T @ centered_Y)

    d = np.sign(np.linalg.det(U @ Vh))

    R = U @ np.diag([1.0, 1.0, d]) @ Vh

    if not np.allclose(R.T@R, np.identity(3)):
        raise ValueError("Rotating and then unrotating is not similar enough to identity, something we wrong.")

    quaternion = rotation_to_quaternion(R)
    translation = X_center - (R @ Y_center)

    return quaternion, translation
