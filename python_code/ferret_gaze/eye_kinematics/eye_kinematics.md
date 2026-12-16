# Eye Kinematics

How 2D eye-camera keypoints become 3D eye orientations. Code lives in
`ferret_eye_kinematics_functions.py`.

Notation: $(x_c, y_c)$ is the eye center in the image, $d$ is the eye camera → eye
distance (mm), $R$ is the eyeball radius (mm).

## 1. Eye camera → eye distance

Get the eye camera → eye distance (mm) from the skull reference geometry:

$$
d = \lVert \text{eye} - \text{cam\_tip} \rVert_2
$$

(`eye_camera_distance_from_skull_geometry`, using the `{side}_eye` and `{side}_cam_tip` keypoints.)

## 2. Camera-centered positions

(`get_camera_centered_positions`)

### a. Eye opening in pixels

Median tear duct → outer eye distance in pixels, after MAD filtering to drop
blink/occlusion frames.

### b. Pixel → mm scale

Eye opening from the 3D scans is 5.4 mm (`FERRET_EYE_OPENING_MM`):

$$
s_{\text{px}\to\text{mm}} = \frac{5.4\ \text{mm}}{\lVert \text{outer\_eye} - \text{tear\_duct} \rVert_{\text{px}}}
$$

### c. Eye radius in pixels

$$
R_{\text{px}} = \frac{3\ \text{mm}}{s_{\text{px}\to\text{mm}}}
$$

(`FERRET_EYE_RADIUS_MM` = 3 mm.)

### d. Project pupil points onto the sphere

(`pixels_to_camera_3d`; used for the pupil center, pupil boundary points p1–p8, and corneal reflection points.)

i. Subtract the eye center (midpoint of tear duct and outer eye) from all pupil
   points and convert to mm:

$$
x = (u - x_c)\, s_{\text{px}\to\text{mm}}, \qquad y = (v - y_c)\, s_{\text{px}\to\text{mm}}
$$

ii. Distance from the eye center:

$$
r^2 = x^2 + y^2
$$

iii. Clamp $r^2$ to be less than $R^2$ (in code: $r^2 \le 0.99\,R^2$, i.e. $r \lesssim 0.995\,R$),
     so the square root below stays real.

iv. The z offset is

$$
z_{\text{offset}} = \sqrt{R^2 - r^2}
$$

v. 3D points:

$$
\mathbf{p} = \begin{bmatrix} x \\ y \\ d - \sqrt{R^2 - r^2} \end{bmatrix}
$$

**Why:** the equation of a sphere centered at $(0, 0, d)$ is

$$
R^2 = x^2 + y^2 + (z - d)^2
$$

so

$$
R^2 = r^2 + (z - d)^2 \implies z = d \pm \sqrt{R^2 - r^2}
$$

and we take the minus sign: the near hemisphere, facing the camera.

**Note:** this is an *orthographic* projection, not a *perspective* projection. Perspective
would use `camera_distance_mm` to estimate where each pixel's ray hits the sphere (a
ray–sphere intersection). Right now `camera_distance_mm` just shifts $z$ evenly across
the whole eye surface.

### e. Project tear duct and outer eye onto a plane

(`pixels_to_tangent_plane_3d`; these landmarks are on the eyelids/socket, not the eyeball.)

i. Subtract the eye center and scale to mm (as in 2.d.i).

ii. 3D points, on the plane tangent to the front of the eyeball:

$$
\mathbf{p} = \begin{bmatrix} x \\ y \\ d - R \end{bmatrix}
$$

where $R$ is the eyeball radius.

### f. Gaze direction

The gaze direction is the unit vector from the eye center $\mathbf{c} = (0, 0, d)$ to the pupil center $\mathbf{p}$:

$$
\hat{\mathbf{g}} = \frac{\mathbf{p} - \mathbf{c}}{\lVert \mathbf{p} - \mathbf{c} \rVert}
= \frac{\begin{bmatrix} x & y & -\sqrt{R^2 - r^2} \end{bmatrix}^\top}
       {\left\lVert \begin{bmatrix} x & y & -\sqrt{R^2 - r^2} \end{bmatrix}^\top \right\rVert}
$$

where

$$
\left\lVert \begin{bmatrix} x & y & -\sqrt{R^2 - r^2} \end{bmatrix}^\top \right\rVert
= \sqrt{x^2 + y^2 + R^2 - r^2} = R
$$

so

$$
\hat{\mathbf{g}} = \frac{1}{R}\begin{bmatrix} x \\ y \\ -\sqrt{R^2 - r^2} \end{bmatrix}
$$

This doesn't depend on the camera distance $d$. (For clamped points the norm is not exactly
$R$, but the normalization still gives a unit vector.)

## 3. Rest gaze direction

The normalized median gaze direction:

$$
\hat{\mathbf{g}}_{\text{rest}} = \frac{\operatorname{med}(\hat{\mathbf{g}})}{\lVert \operatorname{med}(\hat{\mathbf{g}}) \rVert}
$$

## 4. More directions

### a. Eye opening direction

$$
\mathbf{e} = \overline{\text{outer\_eye}} - \overline{\text{tear\_duct}}
$$

(means over frames), multiplied by $-1$ for the right eye.

### b. Approximate up

$$
\mathbf{y}_{\text{approx}} = \frac{\hat{\mathbf{g}}_{\text{rest}} \times \mathbf{e}}{\lVert \hat{\mathbf{g}}_{\text{rest}} \times \mathbf{e} \rVert}
$$

## 5. Camera → eye rotation

(`compute_camera_to_eye_rotation`)

### a. Z

$$
\mathbf{z}_{\text{cam}} = \hat{\mathbf{g}}_{\text{rest}}
$$

### b. Y

$\mathbf{y}_{\text{approx}}$ orthogonalized against $\mathbf{z}_{\text{cam}}$ using Gram–Schmidt
(remove the component in the $\mathbf{z}$ direction), then normalized:

$$
\mathbf{y}_{\text{cam}} = \mathbf{y}_{\text{approx}} - (\mathbf{y}_{\text{approx}} \cdot \mathbf{z}_{\text{cam}})\,\mathbf{z}_{\text{cam}}
= \mathbf{y}_{\text{approx}} - \operatorname{proj}_{\mathbf{z}}\, \mathbf{y}_{\text{approx}}
$$

### c. X

$$
\mathbf{x}_{\text{cam}} = \mathbf{y}_{\text{cam}} \times \mathbf{z}_{\text{cam}}
$$

(right-hand rule; points to the subject's left.)

### d. Rotation from camera coordinates to eye coordinates

$$
R_{\text{cam}\to\text{eye}} =
\begin{bmatrix}
- & \mathbf{x}_{\text{cam}}^\top & - \\
- & \mathbf{y}_{\text{cam}}^\top & - \\
- & \mathbf{z}_{\text{cam}}^\top & -
\end{bmatrix}
$$

Each row is an eye-frame basis vector expressed in the camera frame.

## 6. Gaze in the eye frame

```python
gaze_eye = (R_camera_to_eye @ gaze_dir_camera.T).T  # then normalized
```

$$
\hat{\mathbf{g}}_{\text{eye}} = R_{\text{cam}\to\text{eye}}\, \hat{\mathbf{g}}_{\text{cam}}
$$

## 7. Compute quaternions

(`compute_gaze_quaternions`)

Rotate $[0, 0, 1]$ to the gaze, using the shortest-arc rotation. For unit vectors $\mathbf{a}$ and $\mathbf{b}$:

$$
q = \operatorname{normalize}\big([\,1 + \mathbf{a}\cdot\mathbf{b},\ \mathbf{a}\times\mathbf{b}\,]\big)
$$

With $\mathbf{a} = [0, 0, 1]$ and $\mathbf{b} = \hat{\mathbf{g}}_{\text{eye}} = [g_x, g_y, g_z]$:

$$
q = \operatorname{normalize}\big([\,1 + g_z,\ -g_y,\ g_x,\ 0\,]\big) \qquad [w, x, y, z]
$$

The last component is 0 because $\mathbf{a}\times\mathbf{b}$ is perpendicular to $\mathbf{a} = \hat{\mathbf{z}}$:
every rotation axis lies in the plane perpendicular to the rest gaze. This is Listing's law,
i.e. we assume 0 torsion.

(This replaced a longer axis-angle implementation that set gaze within ~0.08° of rest to the
identity. It is singular at 180°, where it raises a `ValueError`.)

## 8. Transform points to the eye frame

(`transform_points_batch`)

```python
points_eye = (R_camera_to_eye @ (points - mean_eye_center).T).T
```

$$
\mathbf{p}_{\text{eye}} = R_{\text{cam}\to\text{eye}}\,(\mathbf{p}_{\text{cam}} - \bar{\mathbf{c}})
$$
