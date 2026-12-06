import bpy
from . import mesher


class CADRETOPOLY_PT_main(bpy.types.Panel):
    """View: 3D Viewport N-panel for CADReToPoly."""
    bl_label = "CADReToPoly"
    bl_idname = "CADRETOPOLY_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "CADReToPoly"

    def draw(self, context):
        layout = self.layout
        props = context.scene.cadretopoly
        has_cache = mesher.get_cached_shape() is not None
        in_live_preview = has_cache and not props.is_confirmed

        # --- Section 1: CAD Import ---
        box = layout.box()
        box.label(text="1. CAD Import", icon='IMPORT')
        box.operator("cadretopoly.import_step", text="Import STEP", icon='FILE_3D')

        if has_cache and props.cached_filepath:
            if in_live_preview:
                box.label(text=f"Live Preview: {props.cached_filepath}", icon='REC')
            else:
                box.label(text=f"Confirmed: {props.cached_filepath}", icon='CHECKMARK')

        # --- Section 2: Live Retopo Controls & Confirm ---
        box = layout.box()
        box.label(text="2. Retopo Resolution (Live)", icon='MOD_REMESH')

        col = box.column(align=True)
        col.label(text="Fillets:")
        col.prop(props, "fillet_segments")
        col.prop(props, "fillet_proportional")
        col.prop(props, "fillet_max_radius")

        box.separator(factor=0.5)
        col = box.column(align=True)
        col.label(text="Non-Fillet Curves:")
        col.prop(props, "curve_resolution")

        box.separator(factor=0.5)
        col = box.column(align=True)
        col.label(text="Surfaces & Normals:")
        col.prop(props, "flat_face_mode", text="")
        if props.flat_face_mode in ('TOPOLOGY_QUAD', 'PLANAR_QUAD'):
            col.prop(props, "balance_flat_loops")
            col.prop(props, "enable_stepdown")
            col.prop(props, "relax_iterations")
        col.prop(props, "hole_collar")
        if props.hole_collar:
            col.prop(props, "hole_collar_width")
            col.prop(props, "hole_collar_rings")
        col.prop(props, "transfer_normals")
        col.prop(props, "scale_factor")

        box.separator(factor=0.6)
        action_row = box.row()
        action_row.scale_y = 1.4
        if in_live_preview:
            action_row.operator("cadretopoly.confirm_retopo", text="Confirm Retopologize", icon='CHECKMARK')
        elif has_cache:
            action_row.operator("cadretopoly.new_preview", text="New Live Preview", icon='FILE_REFRESH')
        else:
            action_row.enabled = False
            action_row.operator("cadretopoly.confirm_retopo", text="Confirm Retopologize", icon='CHECKMARK')

        # --- Section 3: Inspector Tools ---
        box = layout.box()
        box.label(text="3. Inspector", icon='VIEWZOOM')

        obj = context.active_object
        wire_on = (obj is not None and obj.type == 'MESH' and obj.show_wire)
        normals_on = (
            context.space_data is not None
            and context.space_data.type == 'VIEW_3D'
            and context.space_data.overlay.show_split_normals
        )

        row = box.row(align=True)
        row.operator(
            "cadretopoly.toggle_wireframe",
            text="Wireframe",
            icon='SHADING_WIRE',
            depress=wire_on,
        )
        row.operator(
            "cadretopoly.toggle_split_normals",
            text="Normals",
            icon='NORMALS_VERTEX_FACE',
            depress=normals_on,
        )
        box.prop(props, "show_debug_colors", text="CAD Colors", toggle=True, icon='COLOR')

        if has_cache or props.stat_verts > 0:
            sub = box.box()
            sub.label(
                text=f"CAD: {props.stat_cad_flat} Flat | {props.stat_cad_fillet} Fillet | {props.stat_cad_curved} Curved"
            )
            sub.label(
                text=f"Mesh: {props.stat_quads} Quads | {props.stat_ngons} N-gons | {props.stat_tris} Tris"
            )
            open_icon = 'CHECKMARK' if props.stat_non_manifold == 0 else 'ERROR'
            sub.label(
                text=f"Verts: {props.stat_verts} | Open Edges: {props.stat_non_manifold}",
                icon=open_icon,
            )

        col = box.column(align=True)
        col.label(text="Select by CAD Class:")
        row = col.row(align=True)
        op = row.operator("cadretopoly.select_by_type", text="Flat")
        op.select_mode = 'FLAT'
        op = row.operator("cadretopoly.select_by_type", text="Fillet")
        op.select_mode = 'FILLET'
        op = row.operator("cadretopoly.select_by_type", text="Curved")
        op.select_mode = 'CURVED'

        col.separator(factor=0.4)
        col.label(text="Inspect Topology:")
        row = col.row(align=True)
        op = row.operator("cadretopoly.select_by_type", text="Quads")
        op.select_mode = 'QUADS'
        op = row.operator("cadretopoly.select_by_type", text="Tris")
        op.select_mode = 'TRIS'
        op = row.operator("cadretopoly.select_by_type", text="N-gons")
        op.select_mode = 'NGONS'
        op = col.operator("cadretopoly.select_by_type", text="Select Open / Non-Manifold Edges", icon='EDGESEL')
        op.select_mode = 'NON_MANIFOLD'

        box.separator(factor=0.5)
        box.operator("cadretopoly.export_debug_csv", text="Export Debug CSV...", icon='EXPORT')


classes = (
    CADRETOPOLY_PT_main,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
