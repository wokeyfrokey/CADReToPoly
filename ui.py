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
        preview_exists = bool(
            mesher.get_preview_object_name()
            and bpy.data.objects.get(mesher.get_preview_object_name()) is not None
        )
        in_live_preview = has_cache and not props.is_confirmed and preview_exists

        # --- Section 1: CAD Import ---
        box = layout.box()
        box.label(text="1. CAD Import", icon='IMPORT')
        box.operator("cadretopoly.import_step", text="Import STEP", icon='FILE_3D')

        if has_cache and props.cached_filepath:
            if in_live_preview:
                box.label(text=f"Live Preview: {props.cached_filepath}", icon='REC')
            elif props.is_confirmed:
                box.label(text=f"Confirmed: {props.cached_filepath}", icon='CHECKMARK')
            else:
                box.label(text=f"Cached (Preview Removed): {props.cached_filepath}", icon='INFO')

        # --- Section 2: Artist-Oriented Retopo Controls ---
        box = layout.box()
        hdr = box.row(align=True)
        hdr.label(text="2. Retopo Controls (Live)", icon='MOD_REMESH')
        hdr.operator("cadretopoly.reset_defaults", text="", icon='LOOP_BACK')

        col = box.column(align=True)
        col.label(text="Density & Fillets:")
        col.prop(props, "curve_resolution")
        col.prop(props, "fillet_segments")
        col.prop(props, "fillet_proportional")
        col.prop(props, "fillet_max_radius")

        box.separator(factor=0.4)
        col = box.column(align=True)
        col.label(text="Surfaces & Shading:")
        col.prop(props, "flat_face_mode", text="")
        if props.flat_face_mode in ('TOPOLOGY_QUAD', 'PLANAR_QUAD'):
            col.prop(props, "balance_flat_loops")
        col.prop(props, "transfer_normals")
        col.prop(props, "scale_factor")

        # Collapsible Advanced Drawer
        box.separator(factor=0.3)
        adv_icon = 'DISCLOSURE_TRI_DOWN' if props.show_advanced else 'DISCLOSURE_TRI_RIGHT'
        box.prop(props, "show_advanced", text="Advanced", icon=adv_icon, emboss=False)
        if props.show_advanced:
            adv = box.box().column(align=True)
            adv.prop(props, "surface_dev_tolerance")
            if props.flat_face_mode in ('TOPOLOGY_QUAD', 'PLANAR_QUAD'):
                adv.prop(props, "enable_stepdown")
                adv.prop(props, "relax_iterations")
                adv.prop(props, "hole_collar")
                if props.hole_collar:
                    adv.prop(props, "hole_collar_width")
                    adv.prop(props, "hole_collar_rings")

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
            status_map = {
                "VALID_CLOSED_SOLID": ("Closed Solid", 'CHECKMARK'),
                "VALID_OPEN_SHELL": ("Open Shell", 'INFO'),
                "CRACKED": ("Cracked", 'ERROR'),
                "T_JUNCTIONS": ("T-Junctions", 'ERROR'),
                "SELF_INTERSECTING": ("Self-Intersecting", 'ERROR'),
                "NON_MANIFOLD": ("Non-Manifold", 'ERROR'),
            }
            status_label, status_icon = status_map.get(
                props.stat_model_status,
                ("OK" if props.stat_non_manifold == 0 else "Check Edges",
                 'CHECKMARK' if props.stat_non_manifold == 0 else 'ERROR'),
            )
            if props.stat_winding_flips > 0:
                status_icon = 'ERROR'
                status_text = f"{status_label} | Flips: {props.stat_winding_flips}"
            elif props.stat_non_manifold > 0:
                status_text = f"{status_label} | Issues: {props.stat_non_manifold}"
            else:
                status_text = f"{status_label} | Verts: {props.stat_verts}"
            sub.label(text=status_text, icon=status_icon)

            if props.stat_val_failed > 0:
                val_icon = 'ERROR'
            elif props.stat_val_degraded > 0:
                val_icon = 'INFO'
            else:
                val_icon = 'CHECKMARK'
            sub.label(
                text=(
                    f"Val: {props.stat_val_ok} OK | {props.stat_val_recovered} Rec | "
                    f"{props.stat_val_degraded} Deg | {props.stat_val_failed} Fail"
                ),
                icon=val_icon,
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
