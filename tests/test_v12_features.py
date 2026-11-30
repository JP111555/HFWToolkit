"""Comprehensive verification tests for HFWToolkit v1.2 features."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from hfw_toolkit.blender.bundle import MACHINE_VARIANT_PROFILES, export_assembly_bundle
from hfw_toolkit.blender.control_rig import analyze_rig_chains
from hfw_toolkit.config import ToolkitConfig
from hfw_toolkit.decima.catalog import MACHINE_CODENAMES
from hfw_toolkit.shaders.character_dxil import (
    infer_character_eye_color,
    infer_character_hair_color,
    infer_character_skin_tone,
)
from hfw_toolkit.updater import (
    DEFAULT_UPDATE_BRANCH,
    _is_windows_store_stub,
    _parse_version_tuple,
    detect_system_pythons,
    get_local_version_info,
)


def test_machine_codename_mapping_glider_and_swooper():
    """Verify Glinthawk = glider and Skydrifter = swooper (fixing the swapped mapping)."""
    assert MACHINE_CODENAMES["glider"] == "Glinthawk"
    assert MACHINE_CODENAMES["swooper"] == "Skydrifter"


def test_eye_and_muscle_state_decoupling():
    """Overridden machines change ONLY optics (Cyan); muscles stay Standard Amber."""
    std = MACHINE_VARIANT_PROFILES["standard"]
    ovr = MACHINE_VARIANT_PROFILES["overridden"]
    apx = MACHINE_VARIANT_PROFILES["apex"]
    assert ovr["muscle_color"] == std["muscle_color"]
    assert ovr["eye_color"] != std["eye_color"]
    assert apx["muscle_color"] != std["muscle_color"]


def test_character_authentic_iris_colors():
    """Aloy gets green irises; Seyka/Kotallo/Zo/Sylens get dark brown; Erend gets hazel; Tilda gets ice-blue."""
    aloy = infer_character_eye_color("Aloy")
    seyka = infer_character_eye_color("Seyka")
    erend = infer_character_eye_color("Erend")
    tilda = infer_character_eye_color("Tilda")
    assert aloy["preset"] == "aloy_green"
    assert seyka["preset"] == "dark_brown"
    assert erend["preset"] == "warm_hazel"
    assert tilda["preset"] == "zenith_blue"
    # Verify linear RGB differs substantially between Aloy and Seyka
    assert aloy["iris_color_linear"] != seyka["iris_color_linear"]
    assert infer_character_skin_tone("Aloy")["preset"] == "fair_rosy"
    assert infer_character_hair_color("Seyka")["preset"] == "espresso_black"


def test_updater_config_defaults_and_persistence(tmp_path: Path):
    """Auto-update must default to opt-in False on `main`, and round-trip cleanly via save/load."""
    cfg_file = tmp_path / "hfw_toolkit_config.json"
    cfg = ToolkitConfig()
    assert cfg.auto_update is False
    assert cfg.update_branch == DEFAULT_UPDATE_BRANCH
    assert cfg.check_updates_on_startup is True

    cfg.auto_update = True
    cfg.check_updates_on_startup = False
    cfg.save(cfg_file)

    reloaded = ToolkitConfig.load(cfg_file)
    assert reloaded.auto_update is True
    assert reloaded.check_updates_on_startup is False
    assert reloaded.update_branch == "main"


def test_python_runtime_detector_and_helpers():
    """System Python detector filters WindowsApps stubs and returns valid sorted versions >= 3.10."""
    assert _parse_version_tuple("Python 3.14.10") == (3, 14, 10)
    assert _parse_version_tuple("3.12") == (3, 12, 0)
    assert _is_windows_store_stub(Path(r"C:\Users\me\AppData\Local\Microsoft\WindowsApps\python.exe")) is True
    assert _is_windows_store_stub(Path(r"C:\Program Files\Python314\python.exe")) is False

    info = detect_system_pythons(ToolkitConfig().toolkit_dir)
    assert tuple(info["current_version_tuple"][:2]) >= (3, 10)
    versions = [tuple(p["version_tuple"]) for p in info["installed_pythons"]]
    assert versions == sorted(versions, reverse=True)


def test_local_version_info_reports_valid_mode():
    loc = get_local_version_info(ToolkitConfig().toolkit_dir)
    assert loc["install_mode"] in ("git", "zip")
    assert loc["short_sha"]


def test_avian_leg_ik_and_wing_feather_analysis():
    """Synthetic avian skeleton test confirming ground-level talon IK and wing feather collection."""
    joints = [
        {"name": "Root", "parent_name": None, "head": [0.0, 0.0, 0.0]},
        {"name": "C_pelvis_sjnt_0", "parent_name": "Root", "head": [0.0, 0.0, 1.5]},
        {"name": "C_spine_sjnt_0", "parent_name": "C_pelvis_sjnt_0", "head": [0.0, 0.3, 1.6]},
        {"name": "C_chest_sjnt_0", "parent_name": "C_spine_sjnt_0", "head": [0.0, 0.6, 1.7]},
        # Elevated avian leg descending to ground talon hub (Z=0.10m)
        {"name": "L_leg_sjnt_0", "parent_name": "C_pelvis_sjnt_0", "head": [-0.3, 0.0, 1.4]},
        {"name": "L_leg_sjnt_1", "parent_name": "L_leg_sjnt_0", "head": [-0.32, 0.1, 0.95]},
        {"name": "L_leg_sjnt_2", "parent_name": "L_leg_sjnt_1", "head": [-0.32, -0.1, 0.55]},
        {"name": "L_Toe_sjnt_0", "parent_name": "L_leg_sjnt_2", "head": [-0.32, 0.0, 0.10]},
        {"name": "L_Toe_01_sjnt_0", "parent_name": "L_Toe_sjnt_0", "head": [-0.36, 0.18, 0.04]},
        {"name": "L_Toe_01_sjnt_1", "parent_name": "L_Toe_01_sjnt_0", "head": [-0.38, 0.30, 0.02]},
        {"name": "L_Toe_02_sjnt_0", "parent_name": "L_Toe_sjnt_0", "head": [-0.28, 0.18, 0.04]},
        {"name": "L_Toe_02_sjnt_1", "parent_name": "L_Toe_02_sjnt_0", "head": [-0.26, 0.30, 0.02]},
        # Avian wing chain + primary/secondary feathers
        {"name": "L_wing_sjnt_0", "parent_name": "C_chest_sjnt_0", "head": [-0.4, 0.5, 1.7]},
        {"name": "L_wing_sjnt_1", "parent_name": "L_wing_sjnt_0", "head": [-1.2, 0.4, 1.75]},
        {"name": "L_wing_sjnt_2", "parent_name": "L_wing_sjnt_1", "head": [-2.2, 0.3, 1.8]},
        {"name": "L_wing_sjnt_3", "parent_name": "L_wing_sjnt_2", "head": [-3.0, 0.2, 1.82]},
        {"name": "L_wingFeather_01_sjnt_0", "parent_name": "L_wing_sjnt_1", "head": [-1.3, 0.1, 1.72]},
        {"name": "L_wingFeather_02_sjnt_0", "parent_name": "L_wing_sjnt_2", "head": [-2.3, 0.0, 1.76]},
        {"name": "L_wingFeather_03_sjnt_0", "parent_name": "L_wing_sjnt_3", "head": [-3.1, -0.1, 1.78]},
    ]
    spec = analyze_rig_chains(joints)
    assert len(spec["legs"]) == 1
    assert spec["legs"][0]["foot_bone"] == "L_Toe_sjnt_0"
    assert len(spec["wings"]) == 1
    assert len(spec["wings"][0].get("feather_chains", [])) == 3


@pytest.mark.skipif(
    not ToolkitConfig.load().streaming_graph_path.is_file(),
    reason="Requires local Horizon Forbidden West game archives",
)
def test_live_game_machines_variants_sacs_and_characters(tmp_path: Path):
    """End-to-end verification against live HFW game archives (codenames, variants, Apex overrides, liquid sacs, characters)."""
    from hfw_toolkit.decima import AssetCatalog, HFWGame, ObjectId
    from hfw_toolkit.extract import (
        assemble_character,
        assemble_machine,
        resolve_machine_entity_id,
    )

    cfg = ToolkitConfig.load()
    game = HFWGame(cfg)
    cat = AssetCatalog(cfg.index_db_path)
    try:
        # 1. Skydrifter != Glinthawk
        sky_oid, sky_code, _ = resolve_machine_entity_id(game, cat, "Skydrifter")
        gli_oid, gli_code, _ = resolve_machine_entity_id(game, cat, "Glinthawk")
        assert sky_code == "swooper"
        assert gli_code == "glider"
        assert str(sky_oid) != str(gli_oid)

        # 2. Stingspawn has zero Bilegut contamination
        st_oid, _, _ = resolve_machine_entity_id(game, cat, "Stingspawn")
        st_asm = assemble_machine(game, st_oid, display_name="Stingspawn", variant_index=0)
        assert len(st_asm.parts) <= 20
        assert not any("frog" in m.name.lower() for m in st_asm.materials.values())

        # 3. Apex Clawstrider applies genuine *_BVar_* texture overrides
        cw_oid, _, _ = resolve_machine_entity_id(game, cat, "Clawstrider")
        cw_base = assemble_machine(game, cw_oid, display_name="Clawstrider", variant_index=0)
        apex_idx = next(
            (v.variant_index for v in cw_base.available_variants if "apex" in v.label.lower()),
            None,
        )
        assert apex_idx is not None
        cw_apex = assemble_machine(game, cw_oid, display_name="Clawstrider", variant_index=apex_idx)
        assert any("bvar" in m.name.lower() for m in cw_apex.materials.values())

        # 4. Bilegut liquid sacs: exactly true liquid sacs, zero canisters/armor false positives
        bg_asm = assemble_machine(game, ObjectId.parse("2880:1"), display_name="Bilegut", variant_index=0)
        bg_dir = tmp_path / "Bilegut"
        export_assembly_bundle(game, bg_asm, bg_dir, max_texture_size=256)
        bg_meta = json.loads((bg_dir / "assembly.json").read_text(encoding="utf-8"))
        bg_sacs = [
            v["name"]
            for v in bg_meta["materials"].values()
            if (v.get("emissive_overlay") or {}).get("kind") == "elemental_sack_overlay"
        ]
        assert 3 <= len(bg_sacs) <= 6
        assert all("canister" not in n.lower() for n in bg_sacs)
        ast.parse((bg_dir / "ue5_import_machine.py").read_text(encoding="utf-8"))

        # 5. Character shader metadata (Aloy green eyes + Seyka dark brown eyes + UE5 script AST)
        for prompt, exp_eye in [("Aloy Carja Blazon no headgear", "aloy_green"), ("Seyka", "dark_brown")]:
            c_asm = assemble_character(game, catalog=cat, prompt=prompt)
            c_dir = tmp_path / prompt.split()[0]
            export_assembly_bundle(game, c_asm, c_dir, max_texture_size=256, asset_kind="character")
            c_meta = json.loads((c_dir / "assembly.json").read_text(encoding="utf-8"))
            eye_presets = {v.get("eye_profile") for v in c_meta["materials"].values() if v.get("surface_profile") == "eye"}
            assert exp_eye in eye_presets
            ast.parse((c_dir / "ue5_import_character.py").read_text(encoding="utf-8"))
    finally:
        cat.close()
        game.close()


def test_windows_batch_launchers_find_python_and_crlf(tmp_path):
    """Both Windows .bat launchers must use CRLF and cleanly discover Python 3.10+ (even with spaces in path)."""
    import subprocess
    import sys

    if sys.platform != "win32":
        pytest.skip("Windows batch launcher check only applies on Windows")

    root = Path(__file__).resolve().parent.parent
    for fname in ("Launch_HFW_Studio.bat", "Setup_And_Doctor.bat"):
        bat_path = root / fname
        raw = bat_path.read_bytes()
        assert b"\r\n" in raw, f"{fname} must use Windows CRLF line endings"
        assert b"\n" not in raw.replace(b"\r\n", b""), f"{fname} contains bare LF line endings"

        text = raw.decode("ascii")
        idx = text.rfind(":FIND_NEWEST_PYTHON")
        assert idx > 0
        probe_bat = tmp_path / f"probe_{fname}"
        probe_src = (
            "@echo off\r\n"
            "setlocal EnableDelayedExpansion\r\n"
            "call :FIND_NEWEST_PYTHON\r\n"
            "echo BEST_PY=!BEST_PY!\r\n"
            "echo BEST_PY_VER=!BEST_PY_VER!\r\n"
            "echo BEST_SCORE=!BEST_SCORE!\r\n"
            "exit /b 0\r\n"
            + text[idx:]
        )
        probe_bat.write_bytes(probe_src.encode("ascii"))

        res = subprocess.run(
            ["cmd", "/c", str(probe_bat)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res.returncode == 0, f"{fname} probe failed: {res.stdout}\n{res.stderr}"
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        assert "cannot find the path" not in combined.lower(), combined
        assert "not recognized" not in combined.lower(), combined

        kv = dict(line.split("=", 1) for line in res.stdout.splitlines() if "=" in line)
        assert kv.get("BEST_PY") and Path(kv["BEST_PY"]).exists(), f"{fname} failed to find Python: {kv}"
        assert int(kv.get("BEST_SCORE", "0")) >= 31000, f"{fname} score too low: {kv}"


def test_live_dreadwing_wings_and_horus_titan(tmp_path):
    """Verify Dreadwing recovers all 3 dynamic Bat_wings membranes and Horus (Titan) assembles with titan rig & shared mesh instancing."""
    from hfw_toolkit.config import ToolkitConfig

    cfg = ToolkitConfig.load()
    if not cfg.package_dir.exists() or not cfg.index_db_path.exists():
        pytest.skip("Live HFW game files / catalog not present")

    from hfw_toolkit.blender.bundle import export_assembly_bundle
    from hfw_toolkit.decima import AssetCatalog, HFWGame, ObjectId
    from hfw_toolkit.extract.machine_assembler import assemble_machine, resolve_machine_entity_id

    game = HFWGame(cfg)
    cat = AssetCatalog(cfg.index_db_path)
    try:
        # 1. Dreadwing recovers Left, Right & Tail wing membranes (`Bat_wings_CLR`) on Standard & Apex
        dw_oid, dw_code, dw_disp = resolve_machine_entity_id(game, cat, "Dreadwing")
        dw_asm = assemble_machine(game, dw_oid, codename=dw_code, display_name=dw_disp, variant_index=0)
        dw_wings = {p.name: p for p in dw_asm.parts if p.name.startswith("Wing_Membrane_")}
        assert {"Wing_Membrane_L", "Wing_Membrane_R", "Wing_Membrane_Tail"} <= set(dw_wings)
        assert all(p.enabled_by_default and p.is_skinned and p.collection == "Body" for p in dw_wings.values())

        # 2. Horus (`14110:7066`) is cataloged under Machines with all 3 Burning Shores variants
        horus_rows = cat.list_machines("Horus")
        assert horus_rows, "Horus should be indexed in the Machines catalog on Burning Shores installs"
        h_oid, h_code, h_disp = resolve_machine_entity_id(game, cat, "Horus")
        assert str(h_oid) == "14110:7066"

        # 3. Horus Complete Boss (`v0`, LOD 2) assembles cleanly with 1,229 joints, titan rig (4 legs + 6 arms + 7 splines), and shared-mesh NPZ dedup
        h_asm = assemble_machine(game, h_oid, codename=h_code, display_name=h_disp, variant_index=0, lod_index=2)
        assert len(h_asm.available_variants) >= 3
        assert len(h_asm.skeleton.joints) == 1229
        assert len(h_asm.parts) >= 1800
        jspecs = [
            {
                "name": j.name,
                "parent_name": h_asm.skeleton.joints[j.parent_index].name if 0 <= j.parent_index < len(h_asm.skeleton.joints) else None,
                "head": j.world_matrix[:3, 3].tolist(),
            }
            for j in h_asm.skeleton.joints
        ]
        spec = analyze_rig_chains(jspecs)
        assert spec["archetype"] == "titan"
        assert len(spec["legs"]) == 4
        assert len(spec["arms"]) == 6
        assert len(spec["spline_chains"]) >= 6

        # 4. Horus Drill Tentacles (`v2`, 254 joints, 3 Spline IK tentacles + drill spinners) exports with shared_mesh_id dedup
        hd_asm = assemble_machine(game, h_oid, codename=h_code, display_name=h_disp, variant_index=2, lod_index=2)
        assert len(hd_asm.skeleton.joints) == 254
        hd_dir = tmp_path / "Horus_Drills"
        export_assembly_bundle(game, hd_asm, hd_dir, max_texture_size=256)
        hd_manifest = json.loads((hd_dir / "assembly.json").read_text(encoding="utf-8"))
        assert hd_manifest["rig_spec"]["archetype"] == "titan"
        assert len(hd_manifest["rig_spec"]["spline_chains"]) == 3
        assert len(hd_manifest["rig_spec"]["spinners"]) >= 18
        shared_ids = [p.get("shared_mesh_id") for p in hd_manifest["parts"] if p.get("shared_mesh_id")]
        assert len(shared_ids) > len(set(shared_ids)), "Expected shared static mesh instancing in bundle"

        # 5. Horus DXIL 26-TB layered hull shaders, crimson eyes, foliage LUTs, zero StarMoss_clr misnaming, and UE5 AST!
        from hfw_toolkit.blender.bundle import infer_machine_variant_profile
        from hfw_toolkit.shaders.titan_dxil import extract_titan_hull_spec, is_titan_layered_material
        from hfw_toolkit.shaders.unreal_export import generate_ue5_machine_script

        horus_vprof = infer_machine_variant_profile("Titan", "Horus")
        assert horus_vprof["eye_color"][0] > 0.9 and horus_vprof["eye_color"][2] < 0.05, horus_vprof

        # All 250+ hull materials on Boss v0 are recognized & parsed via DXIL; zero misnamed StarMoss_clr!
        titan_boss_mats = [m for m in h_asm.materials.values() if is_titan_layered_material(m)]
        assert len(titan_boss_mats) >= 240, f"Expected >=240 Titan layered hull materials, got {len(titan_boss_mats)}"
        assert not any(m.name.lower() == "starmoss_clr" for m in h_asm.materials.values()), "No Horus material should be misnamed StarMoss_clr"
        sample_spec = extract_titan_hull_spec(game, titan_boss_mats[0])
        assert sample_spec is not None and sample_spec["dxil_parsed"] is True
        assert len(sample_spec["corners"]) == 8
        assert sample_spec["corners"][0]["color_lut_idx"] in (4, 5, 1)  # Faro dark gunmetal charcoal / climbing grip

        # Drill Tentacles bundle exports titan_layered slices on disk, molten Drill_03 heat glow, and valid UE5 Python!
        hd_mats = hd_manifest["materials"]
        assert all(m.get("titan_layered") for m in hd_mats.values())
        assert all((m["titan_layered"] or {}).get("dxil_parsed") for m in hd_mats.values())
        assert any(((m["titan_layered"] or {}).get("heat_glow_default", 0.0) or 0.0) > 0.5 for m in hd_mats.values())
        assert (hd_dir / "textures" / "HFW_Titan_CleanCLR_s11.png").is_file()
        assert (hd_dir / "textures" / "HFW_Titan_DmgCLR_s11.png").is_file()
        ue_src = generate_ue5_machine_script(hd_manifest, hd_dir)
        ast.parse(ue_src)
    finally:
        cat.close()
        game.close()


def test_rig_ui_embedded_blender5_compatibility(tmp_path: Path):
    """Ensure embedded Rig UI, control rig, and add-on are 100% Blender 5.0/5.3+ compatible (no removed Bone.select)."""
    import re
    import subprocess

    root = Path(__file__).resolve().parent.parent
    rig_ui_path = root / "hfw_toolkit" / "blender" / "rig_ui_embedded.py"
    ctrl_rig_path = root / "hfw_toolkit" / "blender" / "control_rig.py"
    addon_path = root / "hfw_toolkit" / "blender" / "addon" / "__init__.py"

    rig_ui_src = rig_ui_path.read_text(encoding="utf-8")
    ctrl_rig_src = ctrl_rig_path.read_text(encoding="utf-8")
    addon_src = addon_path.read_text(encoding="utf-8")

    # 1. Valid Python AST for all Blender modules
    for p, src in ((rig_ui_path, rig_ui_src), (ctrl_rig_path, ctrl_rig_src), (addon_path, addon_src)):
        ast.parse(src, filename=str(p))

    # 2. No direct unguarded `pb.bone.select = ...` anywhere in embedded UI or control_rig
    assert "pb.bone.select" not in rig_ui_src
    assert "pb.bone.select" not in ctrl_rig_src
    assert 'hasattr(bone, "select")' in rig_ui_src
    assert 'hasattr(b, "select")' in ctrl_rig_src

    # 3. Operator properties use SKIP_SAVE so Jaw Saw clicks never leak `bone_names_csv` into Chest/Head/Spine/Tail/Curls
    assert 'bone_names_csv: bpy.props.StringProperty(default="", options={"SKIP_SAVE"})' in rig_ui_src
    assert 'group: bpy.props.StringProperty(default="", options={"SKIP_SAVE"})' in rig_ui_src
    assert 'op_d.group = ""' in rig_ui_src
    assert 'op.bone_names_csv = ""' in rig_ui_src
    assert '("Spine", "spine",' in rig_ui_src
    assert "class HFW_OT_RefreshEmbeddedRigUI" in addon_src

    # 4. Live Blender headless check (runs whenever Blender 4.2+/5.x is installed locally)
    blender_exe = None
    for cand in sorted(Path(r"C:\Program Files\Blender Foundation").glob("Blender */blender.exe"), reverse=True):
        if cand.is_file():
            blender_exe = cand
            break
    if blender_exe is None:
        return

    probe = tmp_path / "probe_rig_ui_b5.py"
    probe.write_text(
        f"""
import json, pathlib, sys, bpy

src = pathlib.Path(r"{rig_ui_path}").read_text(encoding="utf-8")
ns = {{"__name__": "hfw_rig_ui"}}
exec(compile(src, "hfw_rig_ui.py", "exec"), ns)
ns["register"]()
# Re-registering must be idempotent and clean
ns["register"]()

bpy.ops.wm.read_factory_settings(use_empty=True)
arm_data = bpy.data.armatures.new("TestArm")
arm = bpy.data.objects.new("TestArm", arm_data)
bpy.context.scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
arm.select_set(True)

bpy.ops.object.mode_set(mode="EDIT")
ctrl_names = [
    "CTRL_Chest", "CTRL_FK_Chest", "CTRL_Head", "CTRL_IK_Head",
    "CTRL_FK_Spine_00", "CTRL_FK_Spine_01",
    "CTRL_Tail_00", "CTRL_Tail_01",
    "CTRL_Curl_Finger_L", "CTRL_Curl_Finger_R",
    "CTRL_Spline_Tail_00", "CTRL_Spline_Tail_01", "CTRL_Spline_Tail_Slide",
    "CTRL_Saw_Spin", "CTRL_Saw_saw_L", "CTRL_Saw_saw_R",
]
for i, nm in enumerate(ctrl_names):
    eb = arm_data.edit_bones.new(nm)
    eb.head = (0.0, float(i) * 0.2, 0.0)
    eb.tail = (0.0, float(i) * 0.2, 0.3)
bpy.ops.object.mode_set(mode="OBJECT")

# Put Saw & Tail in nested hidden BoneCollections to verify ancestor unhiding!
root_c = arm_data.collections.new("Control Rig")
saw_c = arm_data.collections.new("Chainsaws", parent=root_c)
tail_c = arm_data.collections.new("Tail FK", parent=root_c)
for nm in ("CTRL_Saw_Spin", "CTRL_Saw_saw_L", "CTRL_Saw_saw_R"):
    saw_c.assign(arm_data.bones[nm])
for nm in ("CTRL_Tail_00", "CTRL_Tail_01"):
    tail_c.assign(arm_data.bones[nm])
root_c.is_visible = False
saw_c.is_visible = False
tail_c.is_visible = False

arm["hfw_has_control_rig"] = 1
arm["hfw_rig_master"] = 1.0
arm["hfw_ik_fk_torso"] = 1.0
arm["hfw_ik_fk_head"] = 0.0
arm["hfw_ctrl_rig_meta"] = json.dumps({{
    "chest_ctrl": "CTRL_Chest",
    "torso_ik": {{"chest_ctrl": "CTRL_Chest"}},
    "head_ik": {{"head_ctrl": "CTRL_IK_Head"}},
    "spine_ctrls": ["CTRL_FK_Spine_00", "CTRL_FK_Spine_01", "CTRL_FK_Chest"],
    "tail_ctrls": ["CTRL_Tail_00", "CTRL_Tail_01"],
    "curl_ctrls": ["CTRL_Curl_Finger_L", "CTRL_Curl_Finger_R"],
    "spline_ik": [{{"name": "Tail", "kind": "tail", "slide_ctrl": "CTRL_Spline_Tail_Slide", "knots": [{{"ctrl": "CTRL_Spline_Tail_00"}}, {{"ctrl": "CTRL_Spline_Tail_01"}}]}}],
    "chainsaw_groups": [
        {{"name": "saw_L", "label": "Left Jaw Saw", "dial_ctrl": "CTRL_Saw_saw_L", "speed_prop": "hfw_saw_saw_l_speed"}},
        {{"name": "saw_R", "label": "Right Jaw Saw", "dial_ctrl": "CTRL_Saw_saw_R", "speed_prop": "hfw_saw_saw_r_speed"}},
    ],
}})

def _sel():
    return {{pb.name for pb in arm.pose.bones if getattr(pb, "select", False) or getattr(pb.bone, "select", False)}}

# Click Left Jaw Saw -> Right Jaw Saw -> Head -> Chest (IK & FK) -> Spine -> Tail -> Curls -> Spline -> Slide
assert bpy.ops.hfw_rig.select_bones(bone_names_csv="CTRL_Saw_saw_L", group="") == {{"FINISHED"}}
assert _sel() == {{"CTRL_Saw_saw_L"}} and root_c.is_visible and saw_c.is_visible

assert bpy.ops.hfw_rig.select_bones(bone_names_csv="CTRL_Saw_saw_R", group="") == {{"FINISHED"}}
assert _sel() == {{"CTRL_Saw_saw_R"}}

# Omit bone_names_csv to prove SKIP_SAVE prevents cross-button leakage!
assert bpy.ops.hfw_rig.select_bones(group="head") == {{"FINISHED"}}
assert _sel() == {{"CTRL_Head"}}

assert bpy.ops.hfw_rig.select_bones(group="chest") == {{"FINISHED"}}
assert _sel() == {{"CTRL_Chest"}}

arm["hfw_ik_fk_torso"] = 0.0
assert bpy.ops.hfw_rig.select_bones(group="chest") == {{"FINISHED"}}
assert _sel() == {{"CTRL_FK_Chest"}}

assert bpy.ops.hfw_rig.select_bones(group="spine") == {{"FINISHED"}}
assert _sel() == {{"CTRL_FK_Spine_00", "CTRL_FK_Spine_01", "CTRL_FK_Chest"}}

assert bpy.ops.hfw_rig.select_bones(group="tail") == {{"FINISHED"}}
assert _sel() == {{"CTRL_Tail_00", "CTRL_Tail_01"}} and tail_c.is_visible

assert bpy.ops.hfw_rig.select_bones(group="curls") == {{"FINISHED"}}
assert _sel() == {{"CTRL_Curl_Finger_L", "CTRL_Curl_Finger_R"}}

assert bpy.ops.hfw_rig.select_bones(group="spline") == {{"FINISHED"}}
assert _sel() == {{"CTRL_Spline_Tail_00", "CTRL_Spline_Tail_01"}}

assert bpy.ops.hfw_rig.select_bones(group="slide") == {{"FINISHED"}}
assert _sel() == {{"CTRL_Spline_Tail_Slide"}}
print("BLENDER_RIG_UI_PROBE_OK")
""",
        encoding="utf-8",
    )
    res = subprocess.run(
        [str(blender_exe), "--background", "--factory-startup", "--python", str(probe)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Blender probe failed:\n{res.stdout}\n{res.stderr}"
    assert "BLENDER_RIG_UI_PROBE_OK" in res.stdout, f"Probe did not finish cleanly:\n{res.stdout}\n{res.stderr}"
    assert "AttributeError" not in (res.stdout + res.stderr)


def test_horus_dynamic_discovery_and_shifted_patch_self_heal(tmp_path: Path):
    """Horus must discover all 3 variants dynamically and auto-heal stale v1.0.37 IDs (`14110:7066`) on newer patches."""
    from dataclasses import dataclass
    from hfw_toolkit.decima import AssetCatalog, ObjectId
    from hfw_toolkit.extract.machine_assembler import (
        discover_horus_variants_dynamic,
        discover_machine_variants,
        resolve_machine_entity_id,
    )

    @dataclass
    class _GM:
        group_id: int
        num_objects: int
        type_start: int
        type_count: int

    class _ShiftedGraph:
        def __init__(self):
            self.type_names_by_hash = [
                "Skeleton",
                "SkinnedModelResource",
                "EntityResource",
                "DestructibilityResource",
                "ControlledEntityResource",
                "TextureSet",
            ]
            self.type_table_indices: list[int] = []
            self.groups: dict[int, _GM] = {}
            self.group_list: list[_GM] = []
            self.supergroups: dict[int, list[int]] = {}
            self._subgroups: dict[int, tuple[int, ...]] = {}
            self.root_uuids_flat = ["u1", "u2"]
            self.spans = [1, 2, 3]

        def add_group(self, gid: int, types: list[int], subgroups: list[int] = ()):
            ts = len(self.type_table_indices)
            self.type_table_indices.extend(types)
            gm = _GM(gid, len(types), ts, len(types))
            self.groups[gid] = gm
            self.group_list.append(gm)
            self._subgroups[gid] = tuple(subgroups)
            for sg in subgroups:
                self.supergroups.setdefault(sg, []).append(gid)

        def group(self, gid: int):
            return self.groups[gid]

        def group_subgroups(self, gid: int):
            return self._subgroups.get(gid, ())

        def group_types(self, gid: int):
            gm = self.groups[gid]
            return [self.type_names_by_hash[self.type_table_indices[gm.type_start + i]] for i in range(gm.type_count)]

    class _Ref:
        def __init__(self, gid: int, idx: int):
            self.target_id = ObjectId(gid, idx)

    class _ShiftedGame:
        def __init__(self):
            self.graph = _ShiftedGraph()
            self._objs: dict[int, list[dict]] = {}
            # Group 14110 on a newer HFW patch has only 5 unrelated objects -> index 7066 would raise IndexError!
            self.graph.add_group(14110, [5, 5, 5, 5, 5])
            self._objs[14110] = [{"_type": "TextureSet", "_id": ObjectId(14110, i)} for i in range(5)]

            self.graph.add_group(56719, [0])
            self._objs[56719] = [{
                "_type": "Skeleton",
                "_id": ObjectId(56719, 0),
                "Joints": [{"Name": "C_gyro_sjnt_0"}, {"Name": "C_pelvisLeftSideSkirtA_sjnt_0"}]
                + [{"Name": f"j_{i}"} for i in range(898)],
            }]
            self.graph.add_group(51624, [5] * 4 + [1], subgroups=[56719])
            self._objs[51624] = [{"_type": "TextureSet", "_id": ObjectId(51624, i)} for i in range(4)] + [{
                "_type": "SkinnedModelResource",
                "_id": ObjectId(51624, 4),
                "Skeleton": _Ref(56719, 0),
                "ModelPartResources": [object()] * 1864,
            }]
            self.graph.add_group(54110, [5, 3, 2], subgroups=[51624, 56719, 55854])
            self._objs[54110] = [
                {"_type": "TextureSet", "_id": ObjectId(54110, 0)},
                {"_type": "DestructibilityResource", "_id": ObjectId(54110, 1), "ConvertedParts": [object()]},
                {"_type": "EntityResource", "_id": ObjectId(54110, 2), "EntityComponentResources": [_Ref(51624, 4), _Ref(54110, 1)]},
            ]
            self.graph.add_group(78784, [1, 2], subgroups=[56719])
            self._objs[78784] = [
                {"_type": "SkinnedModelResource", "_id": ObjectId(78784, 0), "Skeleton": _Ref(56719, 0), "ModelPartResources": [object()] * 1812},
                {"_type": "EntityResource", "_id": ObjectId(78784, 1), "EntityComponentResources": [_Ref(78784, 0)]},
            ]
            self.graph.add_group(55854, [0])
            self._objs[55854] = [{
                "_type": "Skeleton",
                "_id": ObjectId(55854, 0),
                "Joints": [{"Name": "C_aTentacle_sjnt_0"}, {"Name": "C_bTentacle_sjnt_0"}]
                + [{"Name": f"dj_{i}"} for i in range(252)],
            }]
            self.graph.add_group(63470, [1, 3, 2], subgroups=[55854])
            self._objs[63470] = [
                {"_type": "SkinnedModelResource", "_id": ObjectId(63470, 0), "Skeleton": _Ref(55854, 0), "ModelPartResources": [object()] * 258},
                {"_type": "DestructibilityResource", "_id": ObjectId(63470, 1), "ConvertedParts": [object(), object()]},
                {"_type": "EntityResource", "_id": ObjectId(63470, 2), "EntityComponentResources": [_Ref(63470, 0), _Ref(63470, 1)]},
            ]

        def read_group_local(self, gid: int, cache: bool = True):
            return self._objs[gid]

        def read_group(self, gid: int, read_subgroups: bool = True):
            return self._objs[gid]

        def read_object(self, oid: ObjectId, read_subgroups: bool = True):
            objs = self._objs[oid.group_id]
            if oid.object_index < 0 or oid.object_index >= len(objs):
                raise IndexError(f"Object {oid} out of range (group {oid.group_id} has {len(objs)} objects)")
            return objs[oid.object_index]

        def resolve_ref(self, ref):
            tid = getattr(ref, "target_id", None)
            return self.read_object(tid) if tid is not None else None

    fake_game = _ShiftedGame()
    dyn = discover_horus_variants_dynamic(fake_game)
    assert [v.entity_id for v in dyn] == ["54110:2", "78784:1", "63470:2"]

    cat = AssetCatalog(tmp_path / "stale_horus.db")
    try:
        with cat.conn:
            cat.conn.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', '3')")
            cat.conn.execute(
                "INSERT INTO entities VALUES (14110, 7066, 'EntityResource', 'machine', 'titan', 'Horus', 1, 1, 1864, '[]')"
            )
            cat.conn.execute(
                "INSERT INTO entity_variants VALUES (14110, 7066, 0, 'Stale', '14110:1000', '1624:64', 1864)"
            )

        # Even if a client sends the legacy v1.0.37 ID `14110:7066`, it heals the catalog and resolves `54110:2`!
        oid, code, disp = resolve_machine_entity_id(fake_game, cat, "14110:7066")
        assert str(oid) == "54110:2" and code == "titan" and disp == "Horus"
        rows = cat.list_machines("horus")
        assert len(rows) == 1 and rows[0]["group_id"] == 54110 and rows[0]["object_index"] == 2
        ce, smr, variants = discover_machine_variants(fake_game, ObjectId.parse("14110:7066"))
        assert ce["_id"] == ObjectId(54110, 2) and smr is not None and len(variants) == 3

        # Out-of-range non-Horus ID raises a clear LookupError advising Rebuild Index
        with pytest.raises(LookupError, match="Rebuild Index"):
            resolve_machine_entity_id(fake_game, cat, "999999:999")
    finally:
        cat.close()




