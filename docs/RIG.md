# The frog's rig

`src/kaeru/rig.py` is a full-body solver written in numpy. It is baked onto a flat Blender armature: every bone in `Solver().bone_table()` has its rest head and tail in root space, and the meshes are modelled around the rest pose (arms in an A, legs in a frog squat, facing -Y, +X is his left).
Meshes are bound with `FrogRig.bind(ob, arm, weights)`, where `weights` is a bone name for rigid parts or `{bone: (N,)}`. `src/kaeru/mannequin.py` is the smallest complete example, and `src/posecheck.py` renders any frog through the pose library in `src/kaeru/poses.py`.

1 unit = 1 cm. The frog is 3.4 tall. -Y is the enemy's side, +Y the kitchen.

## Pose channels

A pose is a dict. Every channel is optional; the defaults are in `rig.NEUTRAL`. `L` channels also exist with `R`.

| Part | Channels |
|---|---|
| Root | `pos` ground point under the pelvis (world), `rot` (pitch, yaw, roll) in degrees, `pivot` height the rotation turns about, `squash` (below 1 squashes, above 1 stretches) |
| Body | `hip` offset, `hip_rot`, `torso`, `head` (each pitch, yaw, roll), `look` world point with weight `look_w` |
| Feet | `footL` sole point in root space, `footL_rot`, `heelL` heel lift in degrees, `toeL`, `kneeL` swivel; pinned to the world with `footL_pin`, `footL_yaw`, `footL_w` |
| Hands | `handL` wrist in chest space, `handL_rot`, `elbowL`, `fistL`, `shL` shoulder offset; pinned to the world with `handL_pin`, `handL_w`; aimed with `handL_fwd`, `handL_palm`, `handL_aim` |
| Sword | `sheathed` 1 or 0, `draw` 0 to 1 slides it out of the scabbard; otherwise `sw_pos` (middle of the handle), `sw_dir`, `sw_edge` in chest space, or `sw_wpos`, `sw_wdir`, `sw_wedge` with weight `sw_w` in the world |
| Grip | `gripR`, `gripL` weld the hands to the handle, `gripSaya` puts the left hand on the scabbard. The sword is animated, the hands follow |
| Face | `blink` (-.25 wide to 1 shut, plus `blinkL`, `blinkR`), `brow` (-1 sad to 1 angry), `squint`, `gaze` world point with weight `gaze_w`, `eyes`, `pupil`, `mouth`, `smile` (-1 to 1), `cheeks`, `throat` |
| Cloth | `wind` (x, y, z) blows the headband and the ribbons |
