# SPDX-License-Identifier: GPL-3.0-or-later
"""Operators: list management, material presets and the modal solve run.

Voxelization and the solve run in a plain-Python subprocess (see
``core.solve_worker``) so the viewport stays responsive; the modal timer polls
it and applies the finished result. If no subprocess can be started, the same
job runs inside Blender via ``solve_worker.InprocClient``, one grid per timer
tick (the UI is blocked while a grid is solved; the status text shows
"[main]"). No Python threads are used.

Units: ``FEA_Settings.youngs_modulus`` is in GPa and ``yield_strength`` in MPa;
the solver works in Pa, converted once in ``_build_job``.

Every solve builds or updates four objects in the "VoxelSim FEA Results"
collection: VoxelSimFEA_Result_Stress, _Displacement and _Safety (copies of
the part's mesh, see ``core.extract.duplicate_result_object``) and
VoxelSimFEA_StressCloud (the voxel cross-section). ``FEA_Settings.result_view``
selects which one is visible; switching it does not re-solve."""

import traceback

import numpy as np

import bpy
from bpy.types import Operator
from bpy.props import IntProperty, StringProperty

from . import ui, properties
from .core import voxelize, extract, solve_worker, materials

RESULTS_COLLECTION = "VoxelSim FEA Results"
RESULT_STRESS_NAME = "VoxelSimFEA_Result_Stress"
RESULT_DISPLACEMENT_NAME = "VoxelSimFEA_Result_Displacement"
RESULT_SAFETY_NAME = "VoxelSimFEA_Result_Safety"
STRESS_CLOUD_NAME = "VoxelSimFEA_StressCloud"

_RESULT_OBJECT_NAMES = {
    'STRESS': RESULT_STRESS_NAME,
    'DISPLACEMENT': RESULT_DISPLACEMENT_NAME,
    'SAFETY': RESULT_SAFETY_NAME,
    'CROSS_SECTION': STRESS_CLOUD_NAME,
}

_GPA_TO_PA = 1.0e9
_MPA_TO_PA = 1.0e6

_RUN_COUNTER = 0

# The last finished solve's raw fields, kept only so switching FEA_Settings.
# result_view (no re-solve) can still refresh the on-screen legend. Never
# written to disk / never part of any .blend save -- purely a live cache.
_LAST_PAYLOAD = None


def _set_wire(obj):
    if obj is not None:
        try:
            obj.display_type = 'WIRE'
        except Exception:
            pass


def _set_textured(obj):
    if obj is not None:
        try:
            obj.display_type = 'TEXTURED'
        except Exception:
            pass


def force_helpers_solid(s):
    """Reset every assigned support/load helper object to solid display.
    Called when the "Wireframe Helper-Objects" checkbox is turned off (see
    properties._on_wireframe_helpers_update)."""
    for item in list(s.bearings) + list(s.loads):
        _set_textured(item.obj)


def _results_collection(context):
    coll = bpy.data.collections.get(RESULTS_COLLECTION)
    if coll is None:
        coll = bpy.data.collections.new(RESULTS_COLLECTION)
        context.scene.collection.children.link(coll)
    return coll


def apply_result_visibility(context, s):
    """Show exactly the object matching ``s.result_view``, hide the other
    three. Called after every solve and from properties.py's update callback
    when the dropdown changes with no new solve; purely visibility
    toggling on objects that already exist."""
    selected = s.result_view
    for key, name in _RESULT_OBJECT_NAMES.items():
        obj = bpy.data.objects.get(name)
        if obj is None:
            continue
        visible = (key == selected)
        try:
            obj.hide_set(not visible)
        except Exception:
            obj.hide_viewport = not visible

    if selected == 'NONE' or _LAST_PAYLOAD is None:
        ui.clear_legend()
        return
    _refresh_legend(s, _LAST_PAYLOAD)


def apply_inputs_visibility(context, s):
    """Show/hide the part + every support/load helper object, driven by
    FEA_Settings.inputs_visible. Called from properties.py's update callback
    (user toggles the checkbox) and once automatically right after a solve
    finishes (see _apply_result)."""
    visible = bool(s.inputs_visible)
    objs = []
    if s.part is not None:
        objs.append(s.part)
    for b in s.bearings:
        if b.obj is not None:
            objs.append(b.obj)
    for ld in s.loads:
        if ld.obj is not None:
            objs.append(ld.obj)
    for obj in objs:
        try:
            obj.hide_set(not visible)
        except Exception:
            try:
                obj.hide_viewport = not visible
            except Exception:
                pass


def _rebuild_result_objects(context, payload, coll):
    """Build/update all FOUR result objects from ``payload`` (a solve's
    cached field arrays) and refresh their visibility/legend/convergence
    plot. Does not include the operator-only status text/report at the end
    of FEA_OT_run._apply_result, which wraps this for the "just finished a
    solve" case.

    Cheap (coloring existing mesh copies, no re-solve), so it doubles as the
    handler for a pure display-setting change (Pixel/Contour shading, band
    count) via refresh_result_colors() below -- that toggle is instant
    instead of requiring "Run FEA" again just to redraw the same data.
    """
    global _LAST_PAYLOAD
    s = context.scene.blendfea
    part = s.part
    if part is None:
        return
    _LAST_PAYLOAD = payload

    properties.ensure_material_preview_shading(context)

    # None = old, fully continuous "Pixel" gradient; an int = discrete
    # "Contour" bands (see extract._apply_contour_colors) -- resolved once
    # here and threaded into every coloring call below so the surface
    # results AND the cross-section cloud always agree on which mode is
    # active.
    bands = int(s.contour_bands) if s.color_mode == 'BANDED' else None

    # Pixel mode gets its resolution from voxel-grid bisecting
    # (extract._bisect_to_voxel_grid) inside apply_stress_colors, so
    # pre-subdividing here is skipped (vsize=None). Contour mode samples
    # smoothly per-vertex (see _apply_contour_colors) and needs a much finer
    # mesh so band edges look smooth rather than following triangle edges
    # (see extract._CONTOUR_SUBDIV_FACTOR).
    stress_safety_subdiv_vsize = payload["vsize"] if bands is not None else None
    contour_subdiv_factor = extract._CONTOUR_SUBDIV_FACTOR if bands is not None else None
    # All three surface results share one refined copy of the part's geometry
    # in Contour mode, so it is computed once.
    contour_geometry = None
    if bands is not None:
        try:
            contour_geometry = extract.refined_geometry(
                part, payload["vsize"] * contour_subdiv_factor)
        except Exception as exc:  # noqa: BLE001 - each result falls back alone
            print(f"[VoxelSim FEA] result mesh refinement failed: {exc}")

    # Build/update all FOUR result objects every run -- cheap (coloring
    # an existing mesh copy, no re-solve), so switching which one is
    # shown afterwards (result_view dropdown) is instant. Each failure
    # is independent and non-fatal: one broken result must never hide
    # the other three or abort a finished solve.
    try:
        stress_obj = extract.duplicate_result_object(
            part, RESULT_STRESS_NAME, collection=coll,
            vsize=stress_safety_subdiv_vsize, subdiv_factor=contour_subdiv_factor,
            geometry=contour_geometry)
        extract.apply_stress_colors(
            stress_obj, payload["stress3d"], payload["origin"],
            payload["vsize"], payload["stress_vmax"], 0.0,
            active3d=payload["active3d"], bands=bands)
    except Exception as exc:  # noqa: BLE001
        print(f"[VoxelSim FEA] stress result build failed: {exc}")
        traceback.print_exc()

    try:
        disp_obj = extract.duplicate_result_object(
            part, RESULT_DISPLACEMENT_NAME, collection=coll,
            vsize=payload["vsize"], subdiv_factor=contour_subdiv_factor,
            geometry=contour_geometry)
        extract.apply_stress_colors(
            disp_obj, payload["displacement3d"], payload["origin"],
            payload["vsize"], payload["displacement_vmax_m"], 0.0,
            bands=bands)
    except Exception as exc:  # noqa: BLE001
        print(f"[VoxelSim FEA] displacement result build failed: {exc}")
        traceback.print_exc()

    try:
        safety_obj = extract.duplicate_result_object(
            part, RESULT_SAFETY_NAME, collection=coll,
            vsize=stress_safety_subdiv_vsize, subdiv_factor=contour_subdiv_factor,
            geometry=contour_geometry)
        cap = payload.get("safety_cap", 10.0)
        # Field is negated so t=1 (red) always means "worst" regardless of
        # sign, matching the cross-section legend (see extract._jet_rgb).
        extract.apply_stress_colors(
            safety_obj, -payload["safety3d"], payload["origin"],
            payload["vsize"], 0.0, -cap,
            active3d=payload["active3d"], bands=bands)
    except Exception as exc:  # noqa: BLE001
        print(f"[VoxelSim FEA] safety result build failed: {exc}")
        traceback.print_exc()

    try:
        cloud = extract.voxel_cloud_to_object(
            payload["stress3d"], payload["active3d"], payload["origin"],
            payload["vsize"], payload["stress_vmax"], 0.0,
            STRESS_CLOUD_NAME, collection=coll, bands=bands)
        extract.ensure_stress_cloud_geonodes(
            cloud, collection=coll, enable_clip=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[VoxelSim FEA] cross-section result build failed: {exc}")

    apply_result_visibility(context, s)

    # Auto-hide the part/supports/loads now that a result exists to look at.
    # Assigned through the property (not hide_set directly) so it goes
    # through _on_inputs_visible_update in properties.py, keeping the
    # N-panel checkbox in sync.
    if s.inputs_visible:
        s.inputs_visible = False

    ui.set_convergence_history(payload.get("cg_resid_history"),
                               payload.get("cg_tol", 1e-6))


def refresh_result_colors(context):
    """Re-bake every result object's colors from the LAST solve's cached
    payload, without re-solving -- see _rebuild_result_objects. A no-op if
    no solve has finished yet (nothing cached to redraw from)."""
    if _LAST_PAYLOAD is None:
        return
    _rebuild_result_objects(context, _LAST_PAYLOAD, _results_collection(context))


def _refresh_legend(s, payload):
    rv = s.result_view
    # Stress and Displacement share one gradient bar (see ui.set_legend):
    # whichever field is coloring the mesh gets the normal right-hand
    # labels; the other field's 0..max is drawn as a second label column
    # on the left of the same bar.
    stress_top = f"{payload['stress_vmax'] / _MPA_TO_PA:.3g}"
    disp_top = f"{payload['displacement_vmax_m'] * 1000.0:.3g}"
    if rv == 'STRESS':
        ui.set_legend("Von Mises Stress", "MPa", "0", stress_top,
                     left_unit="mm", left_bottom="0", left_top=disp_top)
    elif rv == 'DISPLACEMENT':
        ui.set_legend("Displacement", "mm", "0", disp_top,
                     left_unit="MPa", left_bottom="0", left_top=stress_top)
    elif rv == 'SAFETY':
        cap = payload.get("safety_cap", 10.0)
        ui.set_legend("Safety Factor", "",
                     f">= {cap:g} (safe)", "0 (at/above yield)")
    elif rv == 'CROSS_SECTION':
        ui.set_legend("Von Mises Stress (cross-section)", "MPa", "0",
                     stress_top, left_unit="mm", left_bottom="0",
                     left_top=disp_top)
    else:
        ui.clear_legend()


# ---------------------------------------------------------------------------
# Assignment / list management
# ---------------------------------------------------------------------------

class FEA_OT_set_part(Operator):
    bl_idname = "blendfea.set_part"
    bl_label = "Set Part from Active"
    bl_description = "Use the active object as the part to analyze"

    def execute(self, context):
        obj = context.active_object
        if obj is None or obj.type != 'MESH':
            self.report({'ERROR'}, "Active object is not a mesh")
            return {'CANCELLED'}
        context.scene.blendfea.part = obj
        _set_textured(obj)
        return {'FINISHED'}


class _ListAdd(Operator):
    """Base: add the active object to a named collection."""
    collection_name = ""

    def execute(self, context):
        s = context.scene.blendfea
        item = getattr(s, self.collection_name).add()
        if context.active_object and context.active_object.type == 'MESH':
            item.obj = context.active_object
            if s.wireframe_helpers:
                _set_wire(context.active_object)
        return {'FINISHED'}


class FEA_OT_add_bearing(_ListAdd):
    bl_idname = "blendfea.add_bearing"
    bl_label = "Add Support"
    collection_name = "bearings"


class FEA_OT_add_load(_ListAdd):
    bl_idname = "blendfea.add_load"
    bl_label = "Add Load"
    collection_name = "loads"


class FEA_OT_remove_item(Operator):
    bl_idname = "blendfea.remove_item"
    bl_label = "Remove"
    collection_name: StringProperty()
    index: IntProperty()

    def execute(self, context):
        s = context.scene.blendfea
        coll = getattr(s, self.collection_name)
        if 0 <= self.index < len(coll):
            coll.remove(self.index)
        return {'FINISHED'}


class FEA_OT_apply_material_preset(Operator):
    bl_idname = "blendfea.apply_material_preset"
    bl_label = "Apply Preset"
    bl_description = ("Copy the selected preset's reference E (GPa) / "
                      "Poisson / yield strength (MPa) into the editable "
                      "fields below")

    # Applies whichever preset the dropdown (s.material_preset) is set to.
    def execute(self, context):
        s = context.scene.blendfea
        preset = materials.get(s.material_preset)
        if preset is None:
            self.report({'ERROR'}, f"Unknown preset: {s.material_preset}")
            return {'CANCELLED'}
        s.youngs_modulus = preset["youngs_modulus"]
        s.poisson = preset["poisson"]
        s.yield_strength = preset["yield_strength"]
        self.report({'INFO'}, f"Applied {preset['label']}: "
                              f"{preset['note']}")
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# The modal solve run
# ---------------------------------------------------------------------------

class FEA_OT_run(Operator):
    bl_idname = "blendfea.run"
    bl_label = "Run FEA"
    bl_description = "Voxelize the part and solve in the background"

    def invoke(self, context, event):
        s = context.scene.blendfea
        if s.part is None:
            self.report({'ERROR'}, "Set a part first")
            return {'CANCELLED'}
        if len(s.loads) == 0 or len(s.bearings) == 0:
            self.report({'ERROR'}, "Need at least one support and one load")
            return {'CANCELLED'}
        try:
            # Cheap preflight: entries that can never act (no object, no axis
            # fixed), then supports/loads that sit outside the Part's
            # bounding box -- and thus can never reach a grid node at any
            # resolution -- before voxelizing the whole part.
            voxelize.check_inputs(s)
            voxelize.check_reach(s)
        except ValueError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

        global _RUN_COUNTER
        _RUN_COUNTER += 1
        self._run_id = _RUN_COUNTER
        self._settings = s
        self._coll = _results_collection(context)
        self._depsgraph = context.evaluated_depsgraph_get()
        self._client = None
        self._tag = ""
        self._error = ""
        self._all_done = False
        self._interrupted = False

        s.running = True
        s.status = "voxelizing..."
        ui.reset_convergence()

        try:
            self._start(context)
        except Exception as exc:  # noqa: BLE001
            s.running = False
            s.status = "Stopped due to error: " + str(exc)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

        wm = context.window_manager
        self._timer = wm.event_timer_add(0.05, window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _start(self, context):
        s = self._settings
        job = self._build_job(context)
        if solve_worker.solver_available():
            try:
                self._client = solve_worker.SolverClient()
                self._client.start(job)
                self._tag = "[bg]"
                s.status = f"voxelizing (res {s.resolution})... [bg]"
                return
            except Exception as exc:  # noqa: BLE001 - degrade, don't fail
                print(f"[VoxelSim FEA] subprocess solver unavailable, using "
                      f"in-process path: {exc}")
        # Fallback: same job, solved inside Blender one grid per timer tick
        # (the UI is blocked while a grid is being solved).
        self._client = solve_worker.InprocClient()
        self._client.start(job)
        self._tag = "[main]"
        s.status = f"solving (res {s.resolution})... [main]"

    def _build_job(self, context):
        s = self._settings
        dims, origin, vsize, bbox_min, bbox_max = voxelize.grid_layout(s)
        self._depsgraph.update()
        # Geometry goes to the solver in metres (Blender units x Unit Scale);
        # _apply_result converts the grid back for the result objects.
        m = voxelize.length_scale(context.scene)
        self._m_per_bu = m

        queries, descr, labels = [], [], []
        v, f = voxelize._object_triangles(s.part, self._depsgraph)
        queries.append({'verts': v * m, 'faces': f, 'target': 'centers'})
        descr.append(('build', None))
        labels.append(s.part.name)
        # Entries without an object were rejected by voxelize.check_inputs
        for b in s.bearings:
            v, f = voxelize._object_triangles(b.obj, self._depsgraph)
            queries.append({'verts': v * m, 'faces': f, 'target': 'nodes'})
            descr.append(('bearing', (bool(b.fix_x), bool(b.fix_y), bool(b.fix_z))))
            labels.append(b.obj.name)
        for ld in s.loads:
            v, f = voxelize._object_triangles(ld.obj, self._depsgraph)
            queries.append({'verts': v * m, 'faces': f, 'target': 'nodes'})
            descr.append(('load', np.asarray(ld.force, dtype=float)))
            labels.append(ld.obj.name)

        return {
            'grid': {'dims': dims, 'origin': origin * m, 'vsize': vsize * m,
                     'bbox_min': bbox_min * m, 'bbox_max': bbox_max * m},
            'n_samples': int(s.grid_samples),
            'partial_voxels': bool(s.partial_voxels),
            'queries': queries, 'descr': descr, 'labels': labels,
            # GPa/MPa (UI/property units) -> Pa (solver units), see module docstring.
            'material': {'youngs_modulus': s.youngs_modulus * _GPA_TO_PA,
                        'poisson': s.poisson,
                        'yield_strength': s.yield_strength * _MPA_TO_PA},
            'compute_mode': s.compute_mode,
            'cpu_threads': int(s.cpu_threads),
            'verbose': bool(s.verbose_log),
        }

    def modal(self, context, event):
        s = context.scene.blendfea
        if event.type == 'ESC' and event.value == 'PRESS':
            self._interrupted = True
            s.status = "cancelling..."
            return {'RUNNING_MODAL'}

        if event.type == 'TIMER':
            try:
                self._step(context)
            except Exception as exc:  # noqa: BLE001
                self._error = str(exc)
                self.report({'ERROR'}, str(exc))
                self._all_done = True
            if self._all_done:
                return self._finish(context)

        return {'PASS_THROUGH'}

    def _step(self, context):
        if self._interrupted:
            self._all_done = True
            return
        ev, payload = self._client.poll()

        if ev == 'error':
            raise RuntimeError(payload)
        elif ev == 'voxel':
            pct = 100.0 * float(payload)
            s = context.scene.blendfea
            s.status = f"voxelizing (res {s.resolution})  {pct:.0f}% {self._tag}"
        elif ev == 'grid':
            done, total = payload
            context.scene.blendfea.status = (
                f"solving... grid {done}/{total} done {self._tag}")
        elif ev == 'solve':
            s = context.scene.blendfea
            if payload:
                grid_txt = (f"grid {payload['sample']}/{payload['n_samples']}, "
                            if payload.get('n_samples', 1) > 1 else "")
                s.status = (f"solving... {self._tag}  {grid_txt}CG it "
                            f"{payload['iter']}, residual {payload['resid']:.2e} "
                            f"(target {payload['tol']:.1e})")
                ui.push_convergence_point(payload['iter'], payload['resid'],
                                          payload['tol'])
            else:
                s.status = f"solving... {self._tag}"
        elif ev == 'done':
            self._apply_result(context, payload)
            self._client.cleanup()
            self._client = None
            self._all_done = True

        for area in context.screen.areas:
            area.tag_redraw()

    # -- shared result application --------------------------------------------

    def _apply_result(self, context, payload):
        s = context.scene.blendfea
        if s.part is None:
            return
        # The solver's grid is in metres; the result objects live in
        # Blender units (see _build_job).
        m = getattr(self, "_m_per_bu", 1.0)
        if m != 1.0:
            payload = dict(payload,
                           origin=np.asarray(payload["origin"], dtype=float) / m,
                           vsize=float(payload["vsize"]) / m)
        _rebuild_result_objects(context, payload, self._coll)

        max_mpa = payload["max_stress_pa"] / _MPA_TO_PA
        disp_mm = payload["max_displacement_m"] * 1000.0
        sf = payload.get("min_safety_factor")
        ens = payload.get("ensemble")

        def _rng(key, scale, fmt):
            # " (lo-hi)" over the shifted grids, empty for a single grid
            if not ens or ens["n"] < 2 or ens.get(key) is None:
                return ""
            lo, _, hi = ens[key]
            return f" ({lo * scale:{fmt}}-{hi * scale:{fmt}})"

        sf_txt = (f", min safety factor {sf:.2f}"
                  f"{_rng('min_safety_factor', 1.0, '.2f')}"
                  if sf is not None else "")
        n_txt = ""
        if ens:
            n_txt = (f", median of {ens['n']} grids" if ens["n"] > 1
                     else ", one grid solved")
            if ens.get("n_failed"):
                why = (ens.get("errors") or [""])[0]
                n_txt += (f" ({ens['n_failed']} grid(s) skipped"
                          f"{': ' + why if why else ''})")
        conv_txt = "" if payload.get("cg_converged", True) else " (NOT CONVERGED)"
        n_isl = payload.get("n_islands_removed", 0)
        isl_txt = (f", ignored {n_isl} unsupported voxel(s)" if n_isl else "")
        # Reliability combines CG's own convergence flag with the
        # displacement-plausibility check above, so a result that
        # "converged" but produced an absurd deflection is still flagged.
        warn_txt = "" if payload.get("reliable", True) else "  ⚠ result may be unreliable"
        n_open = payload.get("part_open_edges", 0)
        if n_open:
            warn_txt += (f"  ⚠ the part mesh is not closed ({n_open} open "
                         f"edge(s)): its voxel model can have gaps")
        all_mpa = payload.get("max_stress_all_pa", payload["max_stress_pa"]) / _MPA_TO_PA
        zone_txt = (f" (outside support/load zone; {all_mpa:.3g} MPa incl. it)"
                    if payload.get("stress_zone_voxels") else "")
        s.status = (f"done: max von Mises {max_mpa:.3g}"
                   f"{_rng('max_stress_pa', 1.0 / _MPA_TO_PA, '.3g')} MPa"
                   f"{zone_txt}, "
                   f"max displacement {disp_mm:.3g}"
                   f"{_rng('max_displacement_m', 1000.0, '.3g')} mm"
                   f"{sf_txt}{n_txt}{isl_txt} "
                   f"[{payload.get('compute_label', '?')}, "
                   f"{payload.get('cg_iters', 0)} CG it{conv_txt}]{warn_txt}")
        self.report({'WARNING'} if warn_txt else {'INFO'}, s.status)

    def _finish(self, context):
        s = context.scene.blendfea
        wm = context.window_manager
        if self._client is not None:
            try:
                self._client.cancel()
            except Exception:  # noqa: BLE001
                pass
            self._client = None
        if getattr(self, "_timer", None) is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        s.running = False
        if self._error:
            s.status = "Stopped due to error: " + self._error
        elif self._interrupted:
            s.status = "cancelled"
        for area in context.screen.areas:
            area.tag_redraw()
        return {'FINISHED'}


_CLASSES = (
    FEA_OT_set_part,
    FEA_OT_add_bearing, FEA_OT_add_load,
    FEA_OT_remove_item, FEA_OT_apply_material_preset, FEA_OT_run,
)


def register():
    # NOTE: hasattr(cls, "bl_rna") is NOT a reliable "is this class
    # currently registered" check -- see properties.py for the full
    # rationale. try/except RuntimeError is the only reliable guard.
    registered = []
    try:
        for cls in _CLASSES:
            try:
                bpy.utils.unregister_class(cls)
            except RuntimeError:
                pass
            bpy.utils.register_class(cls)
            registered.append(cls)
    except Exception:
        print("blendfea.operators.register() failed -- see traceback below "
              "for the REAL cause (best-effort rollback follows, its own "
              "errors are swallowed so they don't hide this one):")
        traceback.print_exc()
        for cls in reversed(registered):
            try:
                bpy.utils.unregister_class(cls)
            except RuntimeError:
                pass
        raise


def unregister():
    global _LAST_PAYLOAD
    _LAST_PAYLOAD = None
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
