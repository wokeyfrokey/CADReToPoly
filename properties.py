import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)


def _on_retopo_setting_update(self, context):
    """Live re-mesh callback when a retopology slider changes."""
    if not self.live_update:
        return
    if context is None or context.mode != 'OBJECT':
        return
    from . import mesher
    if mesher.get_cached_shape() is not None:
        try:
            bpy.ops.cadretopoly.remesh()
        except Exception:
            pass


def _on_debug_colors_update(self, context):
    """Instantly swaps between clean CAD material and Blue/Red/Green debug materials."""
    if context is None:
        return
    from . import mesher

    obj = None
    cached_name = mesher.get_cached_object_name()
    if cached_name:
        obj = bpy.data.objects.get(cached_name)
    if obj is None:
        obj = context.active_object
    if obj is None or obj.type != 'MESH' or obj.data is None:
        return

    mats = mesher.get_or_create_materials(use_debug_colors=self.show_debug_colors)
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
        update=_on_retopo_setting_update,
    )

    fillet_proportional: BoolProperty(
        name="Proportional Fillets",
        description="Scale fillet segments proportionally by fillet radius and arc angle",
        default=True,
        update=_on_retopo_setting_update,
    )

    fillet_max_radius: FloatProperty(
        name="Fillet Max Radius (mm)",
        description="Maximum radius (in STEP units, typically mm) for a tangent curved face to be classified as a fillet",
        default=10.0,
        min=0.1,
        max=500.0,
        update=_on_retopo_setting_update,
    )

    # --- Non-Fillet / General Curve Controls ---
    curve_resolution: IntProperty(
        name="Curve Resolution",
        description="Segments per full 360° circle (or proportional turn) for non-fillet curves, holes, cylinders, and splines",
        default=24,
        min=4,
        max=128,
        update=_on_retopo_setting_update,
    )

    # --- Flat Faces, Normals & Scale ---
    flat_face_mode: EnumProperty(
        name="Flat Face Mode",
        description="How planar CAD faces are meshed",
        items=[
            ('NGON', "Clean N-gons", "Minimal N-gons with zero unnecessary internal subdivisions"),
            ('PLANAR_QUAD', "Planar Quads", "Triangulate and join planar faces into quads"),
            ('PLANAR_TRI', "Planar Tris", "Triangulate planar faces"),
        ],
        default='NGON',
        update=_on_retopo_setting_update,
    )

    transfer_normals: BoolProperty(
        name="Transfer CAD Normals",
        description="Write exact analytic OCCT surface normals into Blender Custom Split Normals",
        default=True,
        update=_on_retopo_setting_update,
    )

    scale_factor: FloatProperty(
        name="Scale",
        description="Unit conversion scale (0.001 converts Fusion 360 mm to Blender meters)",
        default=0.001,
        min=0.0001,
        max=10.0,
        precision=4,
        update=_on_retopo_setting_update,
    )

    # --- Workflow & Display ---
    live_update: BoolProperty(
        name="Live Update",
        description="Automatically re-mesh from cached CAD shape when sliders change",
        default=True,
    )

    show_debug_colors: BoolProperty(
        name="CAD Classification Colors",
        description="Color-code faces: Blue = Flat, Red = Fillet, Green = Curved",
        default=False,
        update=_on_debug_colors_update,
    )

    # --- Read-only Inspector Stats ---
    cached_filepath: StringProperty(name="Loaded STEP", default="")
    stat_cad_flat: IntProperty(name="CAD Flat Faces", default=0)
    stat_cad_fillet: IntProperty(name="CAD Fillet Faces", default=0)
    stat_cad_curved: IntProperty(name="CAD Curved Faces", default=0)
    stat_verts: IntProperty(name="Vertices", default=0)
    stat_quads: IntProperty(name="Quads", default=0)
    stat_tris: IntProperty(name="Triangles", default=0)
    stat_ngons: IntProperty(name="N-gons", default=0)
    stat_non_manifold: IntProperty(name="Open / Non-Manifold Edges", default=0)

    def to_mesher_params(self):
        return {
            "fillet_segments": self.fillet_segments,
            "fillet_proportional": self.fillet_proportional,
            "fillet_max_radius": self.fillet_max_radius,
            "curve_resolution": self.curve_resolution,
            "flat_face_mode": self.flat_face_mode,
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
