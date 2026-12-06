import bpy
from bpy_extras.io_utils import ImportHelper
from bpy.props import StringProperty


class CADRETOPOLY_OT_test_step(bpy.types.Operator, ImportHelper):
    """Test loading a STEP file with OpenCASCADE (OCP)"""
    bl_idname = "cadretopoly.test_step"
    bl_label = "Test STEP Import"
    bl_options = {'REGISTER'}

    filename_ext = ".step"
    filter_glob: StringProperty(
        default="*.step;*.stp;*.STEP;*.STP",
        options={'HIDDEN'},
    )

    def execute(self, context):
        try:
            from OCP.STEPControl import STEPControl_Reader
            from OCP.IFSelect import IFSelect_RetDone
            from OCP.TopExp import TopExp_Explorer
            from OCP.TopAbs import TopAbs_FACE
        except ImportError as e:
            self.report({'ERROR'}, f"OCP import failed: {e}")
            return {'CANCELLED'}

        reader = STEPControl_Reader()
        status = reader.ReadFile(self.filepath)

        if status != IFSelect_RetDone:
            self.report({'ERROR'}, f"Failed to read STEP file: {self.filepath}")
            return {'CANCELLED'}

        reader.TransferRoots()
        shape = reader.OneShape()

        # Count B-Rep faces
        face_count = 0
        explorer = TopExp_Explorer(shape, TopAbs_FACE)
        while explorer.More():
            face_count += 1
            explorer.Next()

        msg = f"OCP Loaded! Found {face_count} B-Rep faces."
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
        layout.operator("cadretopoly.test_step", text="Test STEP Import (Phase 1)")


classes = (
    CADRETOPOLY_OT_test_step,
    CADRETOPOLY_PT_main,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)