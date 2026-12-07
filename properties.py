import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)


_SUPPRESS_LIVE_UPDATE = False


def _on_live_preview_update(self, context):
    """Live-updates the non-destructive retopo preview object when sliders change."""
    if _SUPPRESS_LIVE_UPDATE or context is None or self.is_confirmed:
        return
    from . import mesher

    shape = mesher.get_cached_shape()
    if shape is None:
        return

    preview_obj = bpy.data.objects.get(mesher.get_preview_object_name())
    if preview_obj is None or preview_obj.type != 'MESH' or preview_obj.data is None:
        return

    # If user is in Edit Mode while dragging a slider, switch briefly to Object Mode
    was_edit = (context.active_object is not None and context.mode == 'EDIT_MESH')
    if was_edit:
        try:
            bpy.ops.object.mode_set(mode='OBJECT')
        except Exception:
            return

    try:
        stats = mesher.build_retopo_mesh(shape, preview_obj.data, self.to_mesher_params())
        self.store_stats(stats)
    except Exception as exc:
        print(f"[CADReToPoly] Live preview update failed: {exc}")
    finally:
        if was_edit:
            try:
                bpy.ops.object.mode_set(mode='EDIT')
            except Exception:
                pass


def _on_debug_colors_update(self, context):
    """Non-destructively swaps display materials on preview & active objects."""
    if context is None:
        return
    from . import mesher

    mats = mesher.get_or_create_materials(use_debug_colors=self.show_debug_colors)
    targets = []

    for name in (mesher.get_preview_object_name(), mesher.get_retopo_object_name()):
        if name:
            obj = bpy.data.objects.get(name)
            if obj is not None and obj.type == 'MESH' and obj.data is not None:
                targets.append(obj)

    if not targets and context.active_object and context.active_object.type == 'MESH':
        targets.append(context.active_object)

    for obj in targets:
        mesh = obj.data
        if len(mesh.materials) == 3:
            for i, m in enumerate(mats):
                mesh.materials[i] = m
        else:
            mesh.materials.clear()
            for m in mats:
                mesh.materials.append(m)


class CADReToPolySettings(bpy.types.PropertyGroup):
    """Model: stores all CADReToPoly retopology settings and inspector stats."""

    # --- Fillet Controls ---
    fillet_segments: IntProperty(
        name="Fillet Segments",
        description="Base segment count across a 90° fillet arc",
        default=3,
        min=1,
        max=16,
        update=_on_live_preview_update,
    )

    fillet_proportional: BoolProperty(
        name="Proportional Fillets",
        description="Scale fillet segments proportionally by fillet radius and arc angle",
        default=True,
        update=_on_live_preview_update,
    )

    fillet_max_radius: FloatProperty(
        name="Fillet Max Radius (mm)",
        description="Maximum radius (in STEP units, typically mm) for a tangent curved face to be classified as a fillet",
        default=10.0,
        min=0.1,
        max=500.0,
        update=_on_live_preview_update,
    )

    # --- Non-Fillet / General Curve Controls ---
    curve_resolution: IntProperty(
        name="Curve Resolution",
        description="Segments per full 360° circle (or proportional turn) for non-fillet curves, holes, cylinders, and splines",
        default=24,
        min=4,
        max=128,
        update=_on_live_preview_update,
    )

    # --- Flat Faces, Normals & Scale ---
    flat_face_mode: EnumProperty(
        name="Flat Face Mode",
        description="How planar CAD faces are meshed",
        items=[
            ('TOPOLOGY_QUAD', "Topology Quads (Smart Flow)", "Supporting loops + 3-to-1 pole step-downs + planar quad relaxation"),
            ('NGON', "Clean N-gons", "Minimal N-gons with optional supporting collar around holes"),
            ('PLANAR_QUAD', "Planar Quads", "Triangulate and join planar faces into quads"),
            ('PLANAR_TRI', "Planar Tris", "Triangulate planar faces"),
        ],
        default='TOPOLOGY_QUAD',
        update=_on_live_preview_update,
    )

    enable_stepdown: BoolProperty(
        name="Quad Step-Down (Poles)",
        description="Use symmetric 3-to-1 quad reducers (3-pole/5-pole transitions) to step down dense extrusion loops on flat planes",
        default=True,
        update=_on_live_preview_update,
    )

    balance_flat_loops: BoolProperty(
        name="Balance Outer Loops",
        description="Subdivide straight outer edges around holed flat faces and propagate continuous quad loops across adjacent prism walls",
        default=True,
        update=_on_live_preview_update,
    )

    relax_iterations: IntProperty(
        name="Quad Relaxation",
        description="Planar Laplacian relaxation passes to equalize quad sizes and aspect ratios",
        default=8,
        min=0,
        max=24,
        update=_on_live_preview_update,
    )

    hole_collar: BoolProperty(
        name="Circle/Hole Quad Collar",
        description="Generate a concentric quad support ring around circular fillets and holes on flat planes",
        default=True,
        update=_on_live_preview_update,
    )

    hole_collar_width: FloatProperty(
        name="Collar Width (mm)",
        description="Target width of each concentric quad support ring (auto-clamped to avoid overlapping edges)",
        default=2.0,
        min=0.1,
        max=50.0,
        update=_on_live_preview_update,
    )

    hole_collar_rings: IntProperty(
        name="Collar Rings",
        description="Number of concentric quad ease-in loops around circular fillets and holes on flat planes",
        default=1,
        min=1,
        max=4,
        update=_on_live_preview_update,
    )

    transfer_normals: BoolProperty(
        name="Transfer CAD Normals",
        description="Write exact analytic OCCT surface normals into Blender Custom Split Normals",
        default=True,
        update=_on_live_preview_update,
    )

    scale_factor: FloatProperty(
        name="Scale",
        description="Unit conversion scale (0.001 converts Fusion 360 mm to Blender meters)",
        default=0.001,
        min=0.0001,
        max=10.0,
        precision=4,
        update=_on_live_preview_update,
    )

    surface_dev_tolerance: FloatProperty(
        name="Surface Dev Tol (mm)",
        description="Maximum allowed surface deviation (mm) before independent validation triggers a recovery strategy",
        default=0.5,
        min=0.01,
        max=25.0,
        precision=3,
        update=_on_live_preview_update,
    )

    show_advanced: BoolProperty(
        name="Advanced Settings",
        description="Show specialized topology, tolerance, and collar parameters",
        default=False,
    )

    # --- Display ---
    show_debug_colors: BoolProperty(
        name="CAD Classification Colors",
        description="Color-code faces: Blue = Flat, Red = Fillet, Green = Curved",
        default=False,
        update=_on_debug_colors_update,
    )

    # --- Session State & Inspector Stats ---
    cached_filepath: StringProperty(name="Loaded STEP", default="")
    is_confirmed: BoolProperty(name="Confirmed / Baked", default=False)
    stat_cad_flat: IntProperty(name="CAD Flat Faces", default=0)
    stat_cad_fillet: IntProperty(name="CAD Fillet Faces", default=0)
    stat_cad_curved: IntProperty(name="CAD Curved Faces", default=0)
    stat_verts: IntProperty(name="Vertices", default=0)
    stat_quads: IntProperty(name="Quads", default=0)
    stat_tris: IntProperty(name="Triangles", default=0)
    stat_ngons: IntProperty(name="N-gons", default=0)
    stat_non_manifold: IntProperty(name="Unexpected Open / Non-Manifold Edges", default=0)
    stat_model_status: StringProperty(name="Model Status", default="")
    stat_winding_flips: IntProperty(name="Winding Flips", default=0)
    stat_val_ok: IntProperty(name="Validated OK", default=0)
    stat_val_recovered: IntProperty(name="Recovered", default=0)
    stat_val_degraded: IntProperty(name="Degraded", default=0)
    stat_val_failed: IntProperty(name="Failed", default=0)

    def reset_to_defaults(self, context):
        """Resets all retopology settings to sensible defaults with one preview rebuild."""
        global _SUPPRESS_LIVE_UPDATE
        _SUPPRESS_LIVE_UPDATE = True
        try:
            self.fillet_segments = 3
            self.fillet_proportional = True
            self.fillet_max_radius = 10.0
            self.curve_resolution = 24
            self.flat_face_mode = 'TOPOLOGY_QUAD'
            self.enable_stepdown = True
            self.balance_flat_loops = True
            self.relax_iterations = 8
            self.hole_collar = True
            self.hole_collar_width = 2.0
            self.hole_collar_rings = 1
            self.transfer_normals = True
            self.scale_factor = 0.001
            self.surface_dev_tolerance = 0.5
        finally:
            _SUPPRESS_LIVE_UPDATE = False
        _on_live_preview_update(self, context)

    def to_mesher_params(self):
        return {
            "fillet_segments": self.fillet_segments,
            "fillet_proportional": self.fillet_proportional,
            "fillet_max_radius": self.fillet_max_radius,
            "curve_resolution": self.curve_resolution,
            "flat_face_mode": self.flat_face_mode,
            "enable_stepdown": self.enable_stepdown,
            "balance_flat_loops": self.balance_flat_loops,
            "relax_iterations": self.relax_iterations,
            "hole_collar": self.hole_collar,
            "hole_collar_width": self.hole_collar_width,
            "hole_collar_rings": self.hole_collar_rings,
            "surface_dev_tolerance": self.surface_dev_tolerance,
            "transfer_normals": self.transfer_normals,
            "scale_factor": self.scale_factor,
            "show_debug_colors": self.show_debug_colors,
        }

    def store_stats(self, stats):
        self.stat_cad_flat = stats["cad_flat"]
        self.stat_cad_fillet = stats["cad_fillet"]
        self.stat_cad_curved = stats["cad_curved"]
        self.stat_verts = stats["verts"]
        self.stat_quads = stats["quads"]
        self.stat_tris = stats["tris"]
        self.stat_ngons = stats["ngons"]
        self.stat_non_manifold = stats["non_manifold"]
        self.stat_model_status = stats.get("model_status", "")
        self.stat_winding_flips = stats.get("inconsistent_winding_edges", 0)
        self.stat_val_ok = stats.get("val_ok", 0)
        self.stat_val_recovered = stats.get("val_recovered", 0)
        self.stat_val_degraded = stats.get("val_degraded", 0)
        self.stat_val_failed = stats.get("val_failed", 0)


classes = (
    CADReToPolySettings,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.cadretopoly = PointerProperty(type=CADReToPolySettings)


def unregister():
    del bpy.types.Scene.cadretopoly
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
