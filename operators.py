import os
import bpy
import bmesh
from bpy_extras.io_utils import ImportHelper
from bpy.props import EnumProperty, StringProperty

from . import mesher


class CADRETOPOLY_OT_import_step(bpy.types.Operator, ImportHelper):
    """Controller: import a .STEP file and run Math-to-Quad retopology."""
    bl_idname = "cadretopoly.import_step"
    bl_label = "Import STEP (Retopo)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".step"
    filter_glob: StringProperty(
        default="*.step;*.stp;*.STEP;*.STP",
        options={'HIDDEN'},
    )

    def execute(self, context):
        from OCP.STEPControl import STEPControl_Reader
        from OCP.IFSelect import IFSelect_RetDone

        reader = STEPControl_Reader()
        if reader.ReadFile(self.filepath) != IFSelect_RetDone:
            self.report({'ERROR'}, f"Failed to read STEP file: {self.filepath}")
            return {'CANCELLED'}

        reader.TransferRoots()
        shape = reader.OneShape()

        props = context.scene.cadretopoly
        base_name = os.path.splitext(os.path.basename(self.filepath))[0] or "CADReToPoly"

        mesh = bpy.data.meshes.new(f"{base_name}_Mesh")
        stats = mesher.build_retopo_mesh(shape, mesh, props.to_mesher_params())

        obj = bpy.data.objects.new(base_name, mesh)
        context.collection.objects.link(obj)

        # Select and make active
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        context.view_layer.objects.active = obj

        # Cache shape in memory for live slider updates
        mesher.set_cached_shape(shape, self.filepath, obj.name)
        props.cached_filepath = os.path.basename(self.filepath)
        props.store_stats(stats)

        msg = (
            f"Retopo complete — Quads: {stats['quads']}, "
            f"N-gons: {stats['ngons']}, Tris: {stats['tris']}, "
            f"Open Edges: {stats['non_manifold']}"
        )
        print(f"[CADReToPoly] {msg}")
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class CADRETOPOLY_OT_remesh(bpy.types.Operator):
    """Controller: rebuild the mesh from the cached OCCT shape in memory."""
    bl_idname = "cadretopoly.remesh"
    bl_label = "Rebuild Mesh"
    bl_description = "Re-run Math-to-Quad retopology using the in-memory cached STEP shape"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return mesher.get_cached_shape() is not None

    def execute(self, context):
        shape = mesher.get_cached_shape()
        if shape is None:
            self.report({'WARNING'}, "No cached STEP shape in memory. Import a STEP file first.")
            return {'CANCELLED'}

        props = context.scene.cadretopoly

        # Reuse cached object if it still exists; otherwise recreate it
        obj = bpy.data.objects.get(mesher.get_cached_object_name())
        if obj is None or obj.type != 'MESH' or obj.data is None:
            base_name = os.path.splitext(os.path.basename(mesher.get_cached_filepath()))[0] or "CADReToPoly"
            mesh = bpy.data.meshes.new(f"{base_name}_Mesh")
            obj = bpy.data.objects.new(base_name, mesh)
            context.collection.objects.link(obj)
            mesher.set_cached_object_name(obj.name)

        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        stats = mesher.build_retopo_mesh(shape, obj.data, props.to_mesher_params())
        props.store_stats(stats)

        context.view_layer.objects.active = obj
        obj.select_set(True)
        return {'FINISHED'}


class CADRETOPOLY_OT_select_by_type(bpy.types.Operator):
    """Inspector: select faces or edges by CAD category or polygon topology in Edit Mode."""
    bl_idname = "cadretopoly.select_by_type"
    bl_label = "Select by CAD/Topology Type"
    bl_options = {'REGISTER', 'UNDO'}

    select_mode: EnumProperty(
        name="Type",
        items=[
            ('FLAT', "Flat", "Select CAD Flat faces (slot 0)"),
            ('FILLET', "Fillet", "Select CAD Fillet faces (slot 1)"),
            ('CURVED', "Curved", "Select CAD Curved faces (slot 2)"),
            ('QUADS', "Quads", "Select 4-sided faces"),
            ('TRIS', "Tris", "Select 3-sided faces"),
            ('NGONS', "N-gons", "Select faces with 5+ vertices"),
            ('NON_MANIFOLD', "Open Edges", "Select open / non-manifold edges"),
        ],
        default='FILLET',
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        if context.mode != 'EDIT_MESH':
            bpy.ops.object.mode_set(mode='EDIT')

        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        # Deselect everything
        for v in bm.verts:
            v.select = False
        for e in bm.edges:
            e.select = False
        for f in bm.faces:
            f.select = False

        count = 0
        if self.select_mode == 'NON_MANIFOLD':
            context.tool_settings.mesh_select_mode = (False, True, False)
            for e in bm.edges:
                if len(e.link_faces) != 2:
                    e.select = True
                    count += 1
        else:
            context.tool_settings.mesh_select_mode = (False, False, True)
            slot_map = {'FLAT': 0, 'FILLET': 1, 'CURVED': 2}
            if self.select_mode in slot_map:
                target_slot = slot_map[self.select_mode]
                for f in bm.faces:
                    if f.material_index == target_slot:
                        f.select = True
                        count += 1
            elif self.select_mode == 'QUADS':
                for f in bm.faces:
                    if len(f.verts) == 4:
                        f.select = True
                        count += 1
            elif self.select_mode == 'TRIS':
                for f in bm.faces:
                    if len(f.verts) == 3:
                        f.select = True
                        count += 1
            elif self.select_mode == 'NGONS':
                for f in bm.faces:
                    if len(f.verts) > 4:
                        f.select = True
                        count += 1

        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data)

        self.report({'INFO'}, f"Selected {count} ({self.select_mode})")
        return {'FINISHED'}


class CADRETOPOLY_OT_toggle_wireframe(bpy.types.Operator):
    """Inspector: toggle wireframe overlay on the active object."""
    bl_idname = "cadretopoly.toggle_wireframe"
    bl_label = "Toggle Wireframe"
    bl_description = "Show or hide wireframe edges over the active mesh"

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        new_state = not obj.show_wire
        obj.show_wire = new_state
        obj.show_all_edges = new_state
        return {'FINISHED'}


class CADRETOPOLY_OT_toggle_split_normals(bpy.types.Operator):
    """Inspector: toggle split normal lines in the 3D Viewport overlay."""
    bl_idname = "cadretopoly.toggle_split_normals"
    bl_label = "Toggle Split Normals"
    bl_description = "Toggle Custom Split Normals visualization in Edit Mode"

    @classmethod
    def poll(cls, context):
        return context.space_data is not None and context.space_data.type == 'VIEW_3D'

    def execute(self, context):
        overlay = context.space_data.overlay
        overlay.show_split_normals = not overlay.show_split_normals
        return {'FINISHED'}


classes = (
    CADRETOPOLY_OT_import_step,
    CADRETOPOLY_OT_remesh,
    CADRETOPOLY_OT_select_by_type,
    CADRETOPOLY_OT_toggle_wireframe,
    CADRETOPOLY_OT_toggle_split_normals,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
