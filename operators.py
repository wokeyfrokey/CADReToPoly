import os
import bpy
import bmesh
from bpy_extras.io_utils import ExportHelper, ImportHelper
from bpy.props import EnumProperty, StringProperty

from . import mesher


class CADRETOPOLY_OT_import_step(bpy.types.Operator, ImportHelper):
    """Controller: import a .STEP file into memory and open a live non-destructive retopo preview."""
    bl_idname = "cadretopoly.import_step"
    bl_label = "Import STEP"
    bl_description = "Load a .STEP file as a live non-destructive retopo preview until you Confirm & Bake"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".step"
    filter_glob: StringProperty(
        default="*.step;*.stp;*.STEP;*.STP",
        options={'HIDDEN'},
    )

    def execute(self, context):
        if not self.filepath or not os.path.isfile(self.filepath):
            self.report({'ERROR'}, f"STEP file not found: {self.filepath}")
            return {'CANCELLED'}

        try:
            from OCP.STEPControl import STEPControl_Reader
            from OCP.IFSelect import IFSelect_RetDone

            reader = STEPControl_Reader()
            if reader.ReadFile(self.filepath) != IFSelect_RetDone:
                self.report({'ERROR'}, f"Failed to read STEP file: {self.filepath}")
                return {'CANCELLED'}

            n_roots = reader.TransferRoots()
            shape = reader.OneShape()
            if n_roots <= 0 or shape is None or shape.IsNull():
                self.report({'ERROR'}, f"STEP file contains no valid CAD geometry: {os.path.basename(self.filepath)}")
                return {'CANCELLED'}
        except Exception as exc:
            self.report({'ERROR'}, f"OCCT failed to load STEP file: {exc}")
            return {'CANCELLED'}

        props = context.scene.cadretopoly
        base_name = os.path.splitext(os.path.basename(self.filepath))[0] or "CADReToPoly"

        if context.active_object is not None and context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        # Build live non-destructive Math-to-Quad preview
        mesh = bpy.data.meshes.new(f"{base_name}_LivePreview_Mesh")
        try:
            stats = mesher.build_retopo_mesh(shape, mesh, props.to_mesher_params())
        except Exception as exc:
            bpy.data.meshes.remove(mesh)
            self.report({'ERROR'}, f"Retopology failed: {exc}")
            return {'CANCELLED'}

        total_cad_faces = stats["cad_flat"] + stats["cad_fillet"] + stats["cad_curved"]
        if total_cad_faces == 0:
            bpy.data.meshes.remove(mesh)
            self.report({'WARNING'}, "STEP file contains no surface/solid faces to retopologize.")
            return {'CANCELLED'}

        obj = bpy.data.objects.new(f"{base_name}_LivePreview", mesh)
        context.collection.objects.link(obj)

        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        context.view_layer.objects.active = obj

        # Cache untouched B-Rep in memory and enter Live Preview state
        mesher.set_cached_shape(shape, self.filepath, preview_object_name=obj.name, retopo_object_name="")
        props.cached_filepath = os.path.basename(self.filepath)
        props.is_confirmed = False
        props.store_stats(stats)

        has_issues = (
            stats.get("val_failed", 0) > 0
            or stats.get("unexpected_open_edges", 0) > 0
            or stats.get("inconsistent_winding_edges", 0) > 0
        )
        msg = (
            f"Live Preview ready — Quads: {stats['quads']}, Tris: {stats['tris']}, "
            f"N-gons: {stats['ngons']} | Status: {stats.get('model_status', 'OK')}."
        )
        print(f"[CADReToPoly] {msg}")
        self.report({'WARNING'} if has_issues else {'INFO'}, msg)
        return {'FINISHED'}


class CADRETOPOLY_OT_confirm_retopo(bpy.types.Operator):
    """Controller: finalize/bake the live preview into a permanent standalone Blender mesh."""
    bl_idname = "cadretopoly.confirm_retopo"
    bl_label = "Confirm Retopologize"
    bl_description = "Finalize the live preview into a permanent mesh (detaches from live slider updates)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        props = context.scene.cadretopoly
        return mesher.get_cached_shape() is not None and not props.is_confirmed

    def execute(self, context):
        shape = mesher.get_cached_shape()
        if shape is None:
            self.report({'WARNING'}, "No CAD shape loaded.")
            return {'CANCELLED'}

        props = context.scene.cadretopoly
        base_name = os.path.splitext(os.path.basename(mesher.get_cached_filepath()))[0] or "CADReToPoly"

        if context.active_object is not None and context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        preview_obj = bpy.data.objects.get(mesher.get_preview_object_name())
        if preview_obj is not None and preview_obj.type == 'MESH' and preview_obj.data is not None:
            # Finalize preview in-place by renaming and detaching from live preview
            preview_obj.name = f"{base_name}_Retopo"
            preview_obj.data.name = f"{base_name}_Retopo_Mesh"
            retopo_obj = preview_obj
        else:
            mesh = bpy.data.meshes.new(f"{base_name}_Retopo_Mesh")
            stats = mesher.build_retopo_mesh(shape, mesh, props.to_mesher_params())
            props.store_stats(stats)
            retopo_obj = bpy.data.objects.new(f"{base_name}_Retopo", mesh)
            context.collection.objects.link(retopo_obj)

        mesher.set_preview_object_name("")
        mesher.set_retopo_object_name(retopo_obj.name)
        props.is_confirmed = True

        bpy.ops.object.select_all(action='DESELECT')
        retopo_obj.select_set(True)
        context.view_layer.objects.active = retopo_obj

        self.report({'INFO'}, f"Confirmed & finalized '{retopo_obj.name}'.")
        return {'FINISHED'}


class CADRETOPOLY_OT_new_preview(bpy.types.Operator):
    """Controller: start a fresh live preview from the in-memory cached CAD shape."""
    bl_idname = "cadretopoly.new_preview"
    bl_label = "New Live Preview from Cached CAD"
    bl_description = "Spawn a new live preview from the untouched CAD shape in memory without re-importing"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        props = context.scene.cadretopoly
        has_shape = mesher.get_cached_shape() is not None
        preview_exists = bool(
            mesher.get_preview_object_name()
            and bpy.data.objects.get(mesher.get_preview_object_name()) is not None
        )
        return has_shape and (props.is_confirmed or not preview_exists)

    def execute(self, context):
        shape = mesher.get_cached_shape()
        props = context.scene.cadretopoly
        base_name = os.path.splitext(os.path.basename(mesher.get_cached_filepath()))[0] or "CADReToPoly"

        if context.active_object is not None and context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        mesh = bpy.data.meshes.new(f"{base_name}_LivePreview_Mesh")
        stats = mesher.build_retopo_mesh(shape, mesh, props.to_mesher_params())
        obj = bpy.data.objects.new(f"{base_name}_LivePreview", mesh)
        context.collection.objects.link(obj)

        mesher.set_preview_object_name(obj.name)
        props.is_confirmed = False
        props.store_stats(stats)

        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        context.view_layer.objects.active = obj

        self.report({'INFO'}, "Started new live preview from cached CAD.")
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


class CADRETOPOLY_OT_export_debug_csv(bpy.types.Operator, ExportHelper):
    """Inspector: choose a file path and export the per-face debug CSV report."""
    bl_idname = "cadretopoly.export_debug_csv"
    bl_label = "Export Debug CSV"
    bl_description = "Choose where to save the per-face diagnostic CSV report"

    filename_ext = ".csv"
    filter_glob: StringProperty(
        default="*.csv",
        options={'HIDDEN'},
    )

    @classmethod
    def poll(cls, context):
        return mesher.get_last_stats() is not None

    def invoke(self, context, event):
        step_path = mesher.get_cached_filepath()
        if step_path:
            stem = os.path.splitext(os.path.basename(step_path))[0] or "cadretopoly"
            self.filepath = os.path.join(os.path.dirname(step_path), f"{stem}_retopo_debug.csv")
        else:
            self.filepath = "cadretopoly_retopo_debug.csv"
        return super().invoke(context, event)

    def execute(self, context):
        props = context.scene.cadretopoly
        try:
            out_path = mesher.write_debug_csv(
                self.filepath,
                mesher.get_cached_filepath(),
                props.to_mesher_params(),
                mesher.get_last_stats(),
            )
        except OSError as exc:
            self.report({'ERROR'}, f"Failed to save Debug CSV: {exc}")
            return {'CANCELLED'}
        self.report({'INFO'}, f"Debug CSV saved: {out_path}")
        return {'FINISHED'}


class CADRETOPOLY_OT_reset_defaults(bpy.types.Operator):
    """Controller: reset all retopology settings to recommended defaults."""
    bl_idname = "cadretopoly.reset_defaults"
    bl_label = "Reset Defaults"
    bl_description = "Reset all retopology parameters back to their recommended defaults"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        context.scene.cadretopoly.reset_to_defaults(context)
        self.report({'INFO'}, "CADReToPoly settings reset to defaults.")
        return {'FINISHED'}


classes = (
    CADRETOPOLY_OT_import_step,
    CADRETOPOLY_OT_confirm_retopo,
    CADRETOPOLY_OT_new_preview,
    CADRETOPOLY_OT_reset_defaults,
    CADRETOPOLY_OT_select_by_type,
    CADRETOPOLY_OT_toggle_wireframe,
    CADRETOPOLY_OT_toggle_split_normals,
    CADRETOPOLY_OT_export_debug_csv,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
