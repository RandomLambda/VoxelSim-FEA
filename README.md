# VoxelSim FEA

VoxelSim FEA runs a real linear-elastic finite element analysis on any closed
mesh, straight inside Blender. Pick the part, mark its supports and loads,
choose a material, and solve. No external FEA package, no export/import
round-trip.

## Install

Get it from [extensions.blender.org](https://extensions.blender.org/add-ons/blendfea/)
(Blender 4.2 or newer: *Edit > Preferences > Get Extensions*, search for
"VoxelSim"), or download the zip for your platform from the
[Releases](https://github.com/RandomLambda/VoxelSim-FEA/releases) page and use
*Install from Disk*. The panel is in the 3D Viewport sidebar (N), tab
"VoxelSim FEA".

## Features

**Real material values.** Four built-in isotropic presets (structural steel,
structural aluminum, ABS, PP) plus a Custom slot for your own datasheet
numbers. Stiffness is entered in GPa and yield strength in MPa, as on
datasheets. The solver reports von Mises stress in MPa and displacement in mm.

**Real sizes.** The scene's Unit Scale is respected: model in metres,
centimetres or millimetres and get the same answer.

**Supports and loads are just mesh objects.** Place a closed mesh where the
part is held (a support, with per-axis X/Y/Z locking for rollers) and another
where a load acts. Forces are typed with units: `100 kN`, `2.5 MN`, `10 000 N`
or a calculation like `9.81*50`. VoxelSim FEA voxelizes the part and builds the
model automatically. Supports or loads that miss the part, open meshes, and
supports that leave the part free to move stop the run with a message that
names the object.

**Four ways to look at the result**, all from the same solve and kept side by
side in a "VoxelSim FEA Results" collection, so switching is instant:
- Von Mises stress on the part's own surface
- Displacement magnitude in mm
- Safety factor (yield / von Mises stress), to see where the design is
  closest to yielding
- A 3D voxel cross-section with a Geometry Nodes clip plane you can drag
  through the part to look inside

Results are shown as contour bands or a smooth gradient, with a color-scale
legend drawn in the viewport.

**Honest numbers.** The part is solved on several shifted grids (*Grid
Samples*, default 4). The status line gives the median with its min-max
range, so you can see how much the answer depends on the voxel grid. Peak
stress is reported outside the singular zone at supports and loads, with the
value including that zone shown next to it.

**Responsive.** Voxelization and the solve run in a background process, so
Blender stays usable and the run can be cancelled with Esc. The solver is a
matrix-free conjugate-gradient method with a multigrid preconditioner, on the
CPU (single or multi-process). Its core is shared with Blendtopo, our
topology-optimization add-on.

## Changes

See the [Releases](https://github.com/RandomLambda/VoxelSim-FEA/releases) page.

## License

GPL-3.0-or-later
