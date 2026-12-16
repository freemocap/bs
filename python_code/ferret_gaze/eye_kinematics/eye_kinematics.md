# Eye Kinematics

How 2D eye-camera keypoints become 3D eye orientations. Code lives in
`ferret_eye_kinematics_functions.py`. All symbols are listed in the
[symbol table](#symbols) at the end.

Conventions:

- Frames are indexed by $n = 1, \dots, N$.
- Superscripts name the coordinate frame a vector is expressed in: $^{\text{cam}}$ (eye camera) or $^{\text{eye}}$ (eye-centered).
- Subscripts name the keypoint: $\text{TD}$ (tear duct), $\text{OE}$ (outer eye), $\text{P}$ (pupil center), $j$ (pupil boundary point $j$).
- A hat ($\hat{\mathbf{v}}$) marks a unit vector, and $\operatorname{normalize}(\mathbf{v}) = \mathbf{v} / \lVert \mathbf{v} \rVert$.
- $\operatorname{med}_{n \in S}$ and $\operatorname{mean}_{n \in S}$ are taken over frames in $S$, componentwise for vectors.

## 1. Eye camera → eye distance

(`eye_camera_distance_from_skull_geometry`)

The distance from the eye camera to the eye (mm), from the skull reference geometry:

$$
d = \lVert \mathbf{K}_{\text{eye}} - \mathbf{K}_{\text{tip}} \rVert_2
$$

where $\mathbf{K}_{\text{eye}}$ and $\mathbf{K}_{\text{tip}}$ are the `{side}_eye` and `{side}_cam_tip` keypoints.

## 2. Camera-centered positions

(`get_camera_centered_positions`)

### a. Eye opening in pixels

The per-frame tear duct → outer eye distance:

$$
\ell_n = \lVert \mathbf{k}_{\text{OE},n} - \mathbf{k}_{\text{TD},n} \rVert
$$

MAD filtering drops blink/occlusion frames. With $\tilde{\ell} = \operatorname{med}_n \ell_n$:

$$
\hat{\sigma}_\ell = 1.4826 \cdot \operatorname{med}_n \lvert \ell_n - \tilde{\ell} \rvert,
\qquad
\mathcal{V} = \lbrace n : \lvert \ell_n - \tilde{\ell} \rvert < 5\,\hat{\sigma}_\ell \rbrace
$$

The landmark positions are medians over the valid frames, and the eye center is their midpoint:

$$
\tilde{\mathbf{k}}_{\text{TD}} = \operatorname{med}_{n \in \mathcal{V}} \mathbf{k}_{\text{TD},n},
\qquad
\tilde{\mathbf{k}}_{\text{OE}} = \operatorname{med}_{n \in \mathcal{V}} \mathbf{k}_{\text{OE},n},
\qquad
\mathbf{k}_c = \tfrac{1}{2}\left(\tilde{\mathbf{k}}_{\text{TD}} + \tilde{\mathbf{k}}_{\text{OE}}\right)
$$

The eye opening in pixels:

$$
\ell = \lVert \tilde{\mathbf{k}}_{\text{OE}} - \tilde{\mathbf{k}}_{\text{TD}} \rVert
$$

### b. Pixel → mm scale

$W = 5.4$ mm is the eye opening from the 3D scans (`FERRET_EYE_OPENING_MM`):

$$
s = \frac{W}{\ell} \quad [\text{mm/px}]
$$

### c. Eye radius in pixels

$R = 3$ mm is the eyeball radius (`FERRET_EYE_RADIUS_MM`):

$$
R_{\text{px}} = \frac{R}{s}
$$

This is only used as a sanity check: processing stops if $R_{\text{px}} < 1$.

### d. Project pupil points onto the sphere

(`pixels_to_camera_3d`; used for the pupil boundary points $\mathbf{k}_{j,n}$, the pupil center, and the corneal reflection points.)

The pupil center in pixels is the mean of the 8 boundary points:

$$
\mathbf{k}_{\text{P},n} = \frac{1}{8} \sum_{j=1}^{8} \mathbf{k}_{j,n}
$$

For each point $\mathbf{k} = (u, v)$:

i. Subtract the eye center $\mathbf{k}_c = (u_c, v_c)$ and convert to mm:

$$
x = s\,(u - u_c), \qquad y = s\,(v - v_c)
$$

ii. Squared distance from the eye center:

$$
r^2 = x^2 + y^2
$$

iii. Clamp $r^2$ below $R^2$ so the square root below stays real:

$$
r^2 \leftarrow \min\left(r^2,\ 0.99\,R^2\right)
$$

which caps $r$ at $\sqrt{0.99}\,R \approx 0.995\,R$.

iv. The z offset from the eye center:

$$
z_{\text{offset}} = \sqrt{R^2 - r^2}
$$

v. The 3D point in the camera frame:

$$
\mathbf{p}^{\text{cam}} = \begin{bmatrix} x \\ y \\ d - \sqrt{R^2 - r^2} \end{bmatrix}
$$

**Why:** the eyeball is modeled as a sphere of radius $R$ centered at $\mathbf{c}^{\text{cam}} = [0, 0, d]^\top$. A point $[x, y, z]^\top$ on that sphere satisfies

$$
R^2 = x^2 + y^2 + (z - d)^2
$$

so

$$
R^2 = r^2 + (z - d)^2 \implies z = d \pm \sqrt{R^2 - r^2}
$$

and we take the minus sign: the near hemisphere, which faces the camera.

**Note:** this is an *orthographic* projection, not a *perspective* projection. Perspective
would use $d$ to work out where each pixel's ray hits the sphere (a ray–sphere intersection).
Right now $d$ just shifts $z$ evenly across the whole eye surface.

### e. Project tear duct and outer eye onto a plane

(`pixels_to_tangent_plane_3d`; these landmarks are on the eyelids/socket, not the eyeball.)

i. Subtract the eye center and convert to mm, as in 2.d.i:

$$
x = s\,(u - u_c), \qquad y = s\,(v - v_c)
$$

ii. Place the point on the plane tangent to the front of the eyeball, $z = d - R$:

$$
\mathbf{p}^{\text{cam}} = \begin{bmatrix} x \\ y \\ d - R \end{bmatrix}
$$

This gives $\mathbf{p}^{\text{cam}}_{\text{TD},n}$ and $\mathbf{p}^{\text{cam}}_{\text{OE},n}$.

### f. Gaze direction

The gaze direction is the unit vector from the eye center $\mathbf{c}^{\text{cam}}$ to the pupil center $\mathbf{p}^{\text{cam}}_{\text{P},n}$:

$$
\hat{\mathbf{g}}^{\text{cam}}_n
= \frac{\mathbf{p}^{\text{cam}}_{\text{P},n} - \mathbf{c}^{\text{cam}}}{\lVert \mathbf{p}^{\text{cam}}_{\text{P},n} - \mathbf{c}^{\text{cam}} \rVert}
= \frac{\begin{bmatrix} x & y & -\sqrt{R^2 - r^2} \end{bmatrix}^\top}
       {\left\lVert \begin{bmatrix} x & y & -\sqrt{R^2 - r^2} \end{bmatrix}^\top \right\rVert}
$$

where $x$, $y$, $r$ are those of the pupil center in frame $n$, and

$$
\left\lVert \begin{bmatrix} x & y & -\sqrt{R^2 - r^2} \end{bmatrix}^\top \right\rVert
= \sqrt{x^2 + y^2 + R^2 - r^2} = R
$$

so

$$
\hat{\mathbf{g}}^{\text{cam}}_n = \frac{1}{R}\begin{bmatrix} x \\ y \\ -\sqrt{R^2 - r^2} \end{bmatrix}
$$

This doesn't depend on the camera distance $d$. (For clamped points the norm is not exactly
$R$, but normalizing still gives a unit vector.)

## 3. Rest gaze direction

The normalized median gaze direction:

$$
\hat{\mathbf{g}}_{\text{rest}}^{\text{cam}} = \operatorname{normalize}\left(\operatorname{med}_n \hat{\mathbf{g}}^{\text{cam}}_n\right)
$$

## 4. More directions

### a. Eye opening direction

The mean tear duct → outer eye vector in the camera frame (means over all frames),
with a sign flip for the right eye so that it points the same anatomical way for both eyes:

$$
\mathbf{e}^{\text{cam}} = \eta \left(\operatorname{mean}_n \mathbf{p}^{\text{cam}}_{\text{OE},n} - \operatorname{mean}_n \mathbf{p}^{\text{cam}}_{\text{TD},n}\right),
\qquad
\eta = \begin{cases} +1 & \text{left eye} \\ -1 & \text{right eye} \end{cases}
$$

### b. Approximate up

$$
\mathbf{y}_{\text{approx}}^{\text{cam}} = \operatorname{normalize}\left(\hat{\mathbf{g}}_{\text{rest}}^{\text{cam}} \times \mathbf{e}^{\text{cam}}\right)
$$

If $\hat{\mathbf{g}}_{\text{rest}}^{\text{cam}}$ and $\mathbf{e}^{\text{cam}}$ are parallel, the code falls back to $\mathbf{y}_{\text{approx}}^{\text{cam}} = [0, -1, 0]^\top$.

## 5. Camera → eye rotation

(`compute_camera_to_eye_rotation`)

The eye frame's axes, expressed in camera coordinates:

### a. Z: rest gaze

$$
\hat{\mathbf{Z}}^{\text{cam}} = \hat{\mathbf{g}}_{\text{rest}}^{\text{cam}}
$$

### b. Y: up

$\mathbf{y}_{\text{approx}}^{\text{cam}}$ orthogonalized against $\hat{\mathbf{Z}}^{\text{cam}}$ using Gram–Schmidt
(remove the component in the $\hat{\mathbf{Z}}$ direction), then normalized:

$$
\hat{\mathbf{Y}}^{\text{cam}}
= \operatorname{normalize}\left(\mathbf{y}_{\text{approx}}^{\text{cam}} - \operatorname{proj}_{\hat{\mathbf{Z}}}\, \mathbf{y}_{\text{approx}}^{\text{cam}}\right)
= \operatorname{normalize}\left(\mathbf{y}_{\text{approx}}^{\text{cam}} - \left(\mathbf{y}_{\text{approx}}^{\text{cam}} \cdot \hat{\mathbf{Z}}^{\text{cam}}\right) \hat{\mathbf{Z}}^{\text{cam}}\right)
$$

### c. X: subject's left

$$
\hat{\mathbf{X}}^{\text{cam}} = \hat{\mathbf{Y}}^{\text{cam}} \times \hat{\mathbf{Z}}^{\text{cam}}
$$

(right-hand rule; points to the subject's left.)

### d. Rotation from camera coordinates to eye coordinates

$$
\mathbf{M} =
\begin{bmatrix}
- & (\hat{\mathbf{X}}^{\text{cam}})^\top & - \\
- & (\hat{\mathbf{Y}}^{\text{cam}})^\top & - \\
- & (\hat{\mathbf{Z}}^{\text{cam}})^\top & -
\end{bmatrix}
$$

Each row is an eye-frame basis vector expressed in the camera frame, so for any direction
$\mathbf{v}$, $\mathbf{v}^{\text{eye}} = \mathbf{M}\,\mathbf{v}^{\text{cam}}$. In particular,
$\mathbf{M}\,\hat{\mathbf{g}}_{\text{rest}}^{\text{cam}} = \hat{\mathbf{z}}_0 = [0, 0, 1]^\top$.

## 6. Gaze in the eye frame

$$
\hat{\mathbf{g}}^{\text{eye}}_n = \operatorname{normalize}\left(\mathbf{M}\,\hat{\mathbf{g}}^{\text{cam}}_n\right)
$$

$\mathbf{M}$ is a rotation, so the normalization only removes rounding error.

## 7. Compute quaternions

(`compute_gaze_quaternions`)

$q_n$ is the shortest-arc rotation taking the rest gaze $\hat{\mathbf{z}}_0 = [0, 0, 1]^\top$ to
$\hat{\mathbf{g}}^{\text{eye}}_n = [g_x, g_y, g_z]^\top$:

$$
q_n = \operatorname{normalize}\left(\left[\,1 + \hat{\mathbf{z}}_0 \cdot \hat{\mathbf{g}}^{\text{eye}}_n,\ \ \hat{\mathbf{z}}_0 \times \hat{\mathbf{g}}^{\text{eye}}_n\,\right]\right)
$$

where

$$
\hat{\mathbf{z}}_0 \cdot \hat{\mathbf{g}}^{\text{eye}}_n = g_z,
\qquad
\hat{\mathbf{z}}_0 \times \hat{\mathbf{g}}^{\text{eye}}_n = [-g_y,\ g_x,\ 0]^\top
$$

so

$$
q_n = [q_w, q_x, q_y, q_z] = \frac{[\,1 + g_z,\ -g_y,\ g_x,\ 0\,]}{\sqrt{2\,(1 + g_z)}}
$$

This is the same as the axis–angle form $q_n = [\cos(\theta_n/2),\ \sin(\theta_n/2)\,\hat{\mathbf{a}}_n]$, with
gaze angle $\theta_n = \arccos g_z$ and rotation axis $\hat{\mathbf{a}}_n = \operatorname{normalize}(\hat{\mathbf{z}}_0 \times \hat{\mathbf{g}}^{\text{eye}}_n)$, because

$$
1 + g_z = 2\cos^2(\theta_n/2),
\qquad
\lVert \hat{\mathbf{z}}_0 \times \hat{\mathbf{g}}^{\text{eye}}_n \rVert = \sin\theta_n = 2\sin(\theta_n/2)\cos(\theta_n/2)
$$

and the shared factor $2\cos(\theta_n/2)$ is removed by the normalization.

$q_z = 0$ because $\hat{\mathbf{z}}_0 \times \hat{\mathbf{g}}^{\text{eye}}_n$ is perpendicular to $\hat{\mathbf{z}}_0$:
every rotation axis lies in the plane perpendicular to the rest gaze. This is Listing's law,
i.e. we assume 0 torsion.

The formula is singular at $g_z = -1$ ($\theta_n = 180°$), where the rotation axis is
undefined; the code raises a `ValueError` when $1 + g_z < 10^{-9}$. (This replaced a longer
axis–angle implementation that set gaze within ~0.08° of rest to the identity.)

## 8. Transform points to the eye frame

(`transform_points_batch`)

Every 3D point (pupil center, pupil boundary points, tear duct, outer eye) is moved to the
eye center and rotated into the eye frame:

$$
\mathbf{p}^{\text{eye}} = \mathbf{M}\left(\mathbf{p}^{\text{cam}} - \bar{\mathbf{c}}^{\text{cam}}\right),
\qquad
\bar{\mathbf{c}}^{\text{cam}} = \operatorname{mean}_n \mathbf{c}^{\text{cam}}_n = \mathbf{c}^{\text{cam}} = [0, 0, d]^\top
$$

(The eye center is the same in every frame, so its mean is just $\mathbf{c}^{\text{cam}}$.)

## Symbols

| Symbol | Meaning | Units |
|---|---|---|
| $n,\ N$ | Frame index, number of frames | – |
| $\mathcal{V}$ | Valid frames after MAD filtering (step 2a) | – |
| $\mathbf{K}_{\text{eye}},\ \mathbf{K}_{\text{tip}}$ | Skull reference keypoints `{side}_eye`, `{side}_cam_tip` | mm |
| $d$ | Eye camera → eye center distance | mm |
| $\mathbf{k}_{\text{TD},n},\ \mathbf{k}_{\text{OE},n}$ | Tear duct, outer eye in the image, frame $n$ | px |
| $\mathbf{k}_{j,n}$ | Pupil boundary point $j = 1, \dots, 8$ in the image, frame $n$ | px |
| $\mathbf{k}_{\text{P},n}$ | Pupil center in the image (mean of the $\mathbf{k}_{j,n}$) | px |
| $\mathbf{k} = (u, v)$ | A generic image point | px |
| $\tilde{\mathbf{k}}_{\text{TD}},\ \tilde{\mathbf{k}}_{\text{OE}}$ | Median tear duct, outer eye over $\mathcal{V}$ | px |
| $\mathbf{k}_c = (u_c, v_c)$ | Eye center in the image | px |
| $\ell_n$ | Tear duct → outer eye distance in frame $n$ | px |
| $\tilde{\ell},\ \hat{\sigma}_\ell$ | Median of $\ell_n$, and robust std (1.4826 × MAD) | px |
| $\ell$ | Eye opening, $\lVert \tilde{\mathbf{k}}_{\text{OE}} - \tilde{\mathbf{k}}_{\text{TD}} \rVert$ | px |
| $W$ | Eye opening from 3D scans, 5.4 (`FERRET_EYE_OPENING_MM`) | mm |
| $R$ | Eyeball radius, 3 (`FERRET_EYE_RADIUS_MM`) | mm |
| $s$ | Pixel → mm scale, $W / \ell$ | mm/px |
| $R_{\text{px}}$ | Eyeball radius in the image, $R / s$ | px |
| $x,\ y$ | Point position relative to the eye center, in the camera frame | mm |
| $r$ | Distance from the eye center in the image plane, $\sqrt{x^2 + y^2}$ | mm |
| $z_{\text{offset}}$ | Depth of a sphere point in front of the eye center, $\sqrt{R^2 - r^2}$ | mm |
| $\mathbf{p}^{\text{cam}},\ \mathbf{p}^{\text{eye}}$ | A 3D point in the camera / eye frame | mm |
| $\mathbf{p}^{\text{cam}}_{\text{P},n},\ \mathbf{p}^{\text{cam}}_{\text{TD},n},\ \mathbf{p}^{\text{cam}}_{\text{OE},n}$ | 3D pupil center, tear duct, outer eye, frame $n$ | mm |
| $\mathbf{c}^{\text{cam}}$ | Eye center, $[0, 0, d]^\top$ | mm |
| $\bar{\mathbf{c}}^{\text{cam}}$ | Mean eye center over frames (equal to $\mathbf{c}^{\text{cam}}$) | mm |
| $\hat{\mathbf{g}}^{\text{cam}}_n,\ \hat{\mathbf{g}}^{\text{eye}}_n$ | Gaze direction in the camera / eye frame, frame $n$ | unit |
| $g_x,\ g_y,\ g_z$ | Components of $\hat{\mathbf{g}}^{\text{eye}}_n$ | unit |
| $\hat{\mathbf{g}}_{\text{rest}}^{\text{cam}}$ | Rest (median) gaze direction, camera frame | unit |
| $\eta$ | Side sign: $+1$ left eye, $-1$ right eye | – |
| $\mathbf{e}^{\text{cam}}$ | Eye opening direction (tear duct → outer eye, sign-corrected) | mm |
| $\mathbf{y}_{\text{approx}}^{\text{cam}}$ | Approximate up direction | unit |
| $\hat{\mathbf{X}}^{\text{cam}},\ \hat{\mathbf{Y}}^{\text{cam}},\ \hat{\mathbf{Z}}^{\text{cam}}$ | Eye-frame axes (left, up, rest gaze) in camera coordinates | unit |
| $\mathbf{M}$ | Camera → eye rotation matrix (`R_camera_to_eye`) | – |
| $\hat{\mathbf{z}}_0$ | Rest gaze in the eye frame, $[0, 0, 1]^\top$ | unit |
| $q_n = [q_w, q_x, q_y, q_z]$ | Gaze quaternion, frame $n$ (scalar first) | unit |
| $\theta_n$ | Gaze angle from rest, $\arccos g_z$ | rad |
| $\hat{\mathbf{a}}_n$ | Rotation axis of $q_n$ | unit |
| $\operatorname{normalize}(\mathbf{v})$ | $\mathbf{v} / \lVert \mathbf{v} \rVert$ | – |
| $\operatorname{proj}_{\hat{\mathbf{Z}}}\,\mathbf{v}$ | Projection of $\mathbf{v}$ onto $\hat{\mathbf{Z}}$, $(\mathbf{v} \cdot \hat{\mathbf{Z}})\,\hat{\mathbf{Z}}$ | – |
| $\operatorname{med},\ \operatorname{mean}$ | Median / mean over frames (componentwise for vectors) | – |
