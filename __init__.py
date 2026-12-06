import bpy
import bmesh
from bpy_extras.io_utils import ImportHelper
from bpy.props import StringProperty, FloatProperty
from .classifier import classify_shape


def _get_or_create_debug_materials():
    specs = {
        "CAD_FLAT_Blue": (0.15, 0.45, 0.9, 1.0),
        "CAD_FILLET_Red": (0.9, 0.2, 0.2, 1.0),
        "CAD_CURVED_Green": (0.2, 0.8, 0.3, 1.0),
    }
    mats = {}
    for name, color in specs.items():
        mat = bpy.data.materials.get(name)
        if mat is None:
            mat = bpy.data.materials.new(name=name)
            mat.diffuse_color = color
        mats[name] = mat
    return mats


class CADRETOPOLY_OT_import_debug(bpy.types.Operator, ImportHelper):
    """Import STEP and color-code Flat, Fillet, and Curved faces"""
    bl_idname = "cadretopoly.import_debug"
    bl_label = "Import STEP (Debug Classify)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".step"
    filter_glob: StringProperty(
        default="*.step;*.stp;*.STEP;*.STP",
        options={'HIDDEN'},
    )

    def execute(self, context):
        from OCP.STEPControl import STEPControl_Reader
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.BRep import BRep_Tool
        from OCP.TopLoc import TopLoc_Location
        from OCP.TopAbs import TopAbs_REVERSED

        reader = STEPControl_Reader()
        if reader.ReadFile(self.filepath) != IFSelect_RetDone:
            self.report({'ERROR'}, f"Failed to read STEP file: {self.filepath}")
            return {'CANCELLED'}

        reader.TransferRoots()
        shape = reader.OneShape()

        max_rad = context.scene.cadretopoly_fillet_max_radius
        classified = classify_shape(shape, fillet_max_radius=max_rad)

        # Temporary preview tessellation for Phase 1 visual validation
        BRepMesh_IncrementalMesh(shape, 0.1, False, 0.5, True)

        bm = bmesh.new()
        cat_to_slot = {"FLAT": 0, "FILLET": 1, "CURVED": 2}
        counts = {"FLAT": 0, "FILLET": 0, "CURVED": 0}
        scale = 0.001  # Fusion 360 mm -> Blender meters

        for face, category in classified:
            counts[category] += 1
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is None:
                continue

            trsf = loc.Transformation()
            verts = []
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(trsf)
                verts.append(bm.verts.new((p.X() * scale, p.Y() * scale, p.Z() * scale)))

            is_rev = (face.Orientation() == TopAbs_REVERSED)
            slot = cat_to_slot[category]

            for i in range(1, tri.NbTriangles() + 1):
                n1, n2, n3 = tri.Triangle(i).Get()
                try:
                    f_verts = (verts[n1 - 1], verts[n3 - 1], verts[n2 - 1]) if is_rev else (verts[n1 - 1], verts[n2 - 1], verts[n3 - 1])
                    bm_face = bm.faces.new(f_verts)
                    bm_face.material_index = slot
                except ValueError:
                    pass

        mesh = bpy.data.meshes.new("CADReToPoly_Debug")
        bm.to_mesh(mesh)
        bm.free()

        mats = _get_or_create_debug_materials()
        mesh.materials.append(mats["CAD_FLAT_Blue"])
        mesh.materials.append(mats["CAD_FILLET_Red"])
        mesh.materials.append(mats["CAD_CURVED_Green"])

        obj = bpy.data.objects.new("CADReToPoly_Debug", mesh)
        context.collection.objects.link(obj)
        context.view_layer.objects.active = obj
        obj.select_set(True)

        msg = f"Flat: {counts['FLAT']} | Fillet: {counts['FILLET']} | Curved: {counts['CURVED']}"
        print(f"[CADReToPoly] {msg}")
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class CADRETOPOLY_PT_main(bpy.types.Panel):
    bl_label = "CADReToPoly"
    bl_idname = "CADRETOPOLY_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "CADReToPoly"

    def draw(self, context):
        layout = self.layout
        layout.prop(context.scene, "cadretopoly_fillet_max_radius")
        layout.operator("cadretopoly.import_debug", text="Import STEP (Debug Classify)")


classes = (
    CADRETOPOLY_OT_import_debug,
    CADRETOPOLY_PT_main,
)


def register():
    bpy.types.Scene.cadretopoly_fillet_max_radius = FloatProperty(
        name="Fillet Max Radius (mm)",
        default=10.0,
        min=0.1,
        max=500.0,
    )
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.cadretopoly_fillet_max_radius