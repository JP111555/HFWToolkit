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


def test_ue5_combined_anim_fbx_and_strip_root_motion(tmp_path: Path):
    """Verify in-place root-motion stripping, single combined multi-take FBX export, UE5 script, and Web UI wiring."""
    import subprocess
    import numpy as np

    from hfw_toolkit.extract.animations import DecodedAnimation, is_root_motion_bone, remap_animation_to_blender_basis
    from hfw_toolkit.extract.skeleton import JointInfo, SkeletonData
    from hfw_toolkit.shaders.unreal_export import generate_ue5_machine_script
    from hfw_toolkit.web.app import ExportBlendRequest, ExportCharacterRequest

    # 1. Root bone detector: rootBone/parentless root = True; hipsBone/pelvis/helper/child bones = False
    assert is_root_motion_bone("rootBone", -1) is True
    assert is_root_motion_bone("Root", -1) is True
    assert is_root_motion_bone("root_helper", -1) is False
    assert is_root_motion_bone("hipsBone", 1) is False
    assert is_root_motion_bone("hipsBone", -1) is False
    assert is_root_motion_bone("C_spine_sjnt_1", 2) is False

    # 2. Synthetic animation remap: strip_root_motion=True strips horizontal (X/Y) root translation while
    #    preserving vertical (Z) jump/pounce height, root rotation, and hips motion!
    eye = np.eye(4, dtype=np.float64)
    hips_w = np.eye(4, dtype=np.float64)
    hips_w[2, 3] = 1.2
    skel = SkeletonData(
        object_id="1:0",
        joints=[
            JointInfo(index=0, name="rootBone", parent_index=-1, uuid="u0", local_matrix=eye.copy(), world_matrix=eye.copy()),
            JointInfo(index=1, name="groundBone", parent_index=0, uuid="u1", local_matrix=eye.copy(), world_matrix=eye.copy()),
            JointInfo(index=2, name="hipsBone", parent_index=1, uuid="u2", local_matrix=hips_w.copy(), world_matrix=hips_w.copy()),
        ],
        helpers=[],
    )
    F = 10
    trans = np.zeros((F, 3, 3), dtype=np.float32)
    trans[:, 0, 1] = np.linspace(2.0, 18.0, F)  # rootBone traverses +16m forward (+2m offset at frame 0!)
    trans[:, 0, 2] = np.linspace(0.0, 3.0, F)   # rootBone jumps +3m up
    trans[:, 2, 2] = 1.2 + 0.35 * np.sin(np.linspace(0.0, np.pi, F))  # hipsBone local bounce
    rots = np.zeros((F, 3, 4), dtype=np.float32)
    rots[:, :, 3] = 1.0  # identity xyzw
    # Add 45-deg Z turn on rootBone
    ang = np.linspace(0.0, np.pi / 4.0, F)
    rots[:, 0, 2] = np.sin(ang / 2.0)
    rots[:, 0, 3] = np.cos(ang / 2.0)
    scales = np.ones((F, 3, 3), dtype=np.float32)
    dec = DecodedAnimation(
        anim_id="99:1",
        name="Charge_Test",
        category="combat",
        skeleton_id="1:0",
        duration=0.3,
        sample_rate=30.0,
        num_frames=F,
        joint_names=["rootBone", "groundBone", "hipsBone"],
        rotations_xyzw=rots,
        translations=trans,
        scales=scales,
        has_rot_track=[True, False, False],
        has_trans_track=[True, False, True],
        has_scale_track=[False, False, False],
        locomotion_delta_t=(0.0, 16.0, 3.0),
    )

    keep = remap_animation_to_blender_basis(dec, skel, strip_root_motion=False)
    stripped = remap_animation_to_blender_basis(dec, skel, strip_root_motion=True)

    root_i = stripped["joint_names"].index("rootBone")
    hips_i = stripped["joint_names"].index("hipsBone")
    assert float(np.max(np.abs(keep["loc"][:, root_i, :]))) > 15.0
    # Horizontal X/Y stripped to 0.0; vertical Z jump (+3.0m) MUST remain preserved!
    assert float(np.max(np.abs(stripped["loc"][:, root_i, :2]))) == 0.0
    assert np.allclose(stripped["loc"][:, root_i, 2], keep["loc"][:, root_i, 2], atol=1e-5)
    assert float(np.max(stripped["loc"][:, root_i, 2])) > 2.95
    assert bool(stripped["has_loc"][root_i]) is True
    assert stripped["locomotion_delta_t"] == [0.0, 0.0, 3.0]
    # Root rotation & hipsBone vertical bounce MUST remain intact!
    assert np.allclose(stripped["rot_wxyz"][:, root_i, :], keep["rot_wxyz"][:, root_i, :], atol=1e-5)
    assert np.allclose(stripped["loc"][:, hips_i, :], keep["loc"][:, hips_i, :], atol=1e-5)
    assert float(np.max(np.abs(stripped["loc"][:, hips_i, 2]))) > 0.30

    # 2b. Verify armature-space XY strip + Z preservation on a 90°-X rotated rootBone!
    rot_x90 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    skel_rot = SkeletonData(
        object_id="1:1",
        joints=[
            JointInfo(index=0, name="rootBone", parent_index=-1, uuid="u0", local_matrix=rot_x90.copy(), world_matrix=rot_x90.copy()),
            JointInfo(index=1, name="groundBone", parent_index=0, uuid="u1", local_matrix=eye.copy(), world_matrix=rot_x90.copy()),
            JointInfo(index=2, name="hipsBone", parent_index=1, uuid="u2", local_matrix=hips_w.copy(), world_matrix=rot_x90 @ hips_w),
        ],
        helpers=[],
    )
    stripped_rot = remap_animation_to_blender_basis(dec, skel_rot, strip_root_motion=True)
    r_arm = stripped_rot["loc"][:, stripped_rot["joint_names"].index("rootBone"), :].astype(np.float64) @ rot_x90[:3, :3].T
    assert float(np.max(np.abs(r_arm[:, :2]))) < 1e-5
    assert abs(float(np.max(r_arm[:, 2])) - 3.0) < 1e-4

    # 3. UE5 script generation + Web API Pydantic schemas + Web UI HTML/JS wiring
    ue_script = generate_ue5_machine_script(
        {
            "display_name": "Clawstrider",
            "asset_kind": "machine",
            "joints": [{"name": "rootBone"}],
            "materials": {},
            "animations": [{"name": "Charge_Test", "fbx_filename": "HFW_Charge_Test.fbx", "duration": 0.3, "num_frames": 10}],
            "combine_animations_fbx": True,
            "all_in_one_fbx": True,
            "strip_root_motion": True,
        },
        tmp_path,
        fbx_filename="Clawstrider.fbx",
    )
    ast.parse(ue_script)
    assert "ALL_IN_ONE_FBX = True" in ue_script
    assert "STRIP_ROOT_MOTION = True" in ue_script
    assert "opts.import_animations = bool(IS_SKELETAL and ALL_IN_ONE_FBX and ANIMATIONS_META)" in ue_script

    req_m = ExportBlendRequest(machine="Clawstrider", export_fbx=True, combine_animations_fbx=True, strip_root_motion=True)
    req_c = ExportCharacterRequest(char_id="aloy", export_fbx=True, combine_animations_fbx=True, strip_root_motion=True)
    assert req_m.combine_animations_fbx and req_m.strip_root_motion
    assert req_c.combine_animations_fbx and req_c.strip_root_motion

    root = Path(__file__).resolve().parent.parent
    html_src = (root / "hfw_toolkit" / "web" / "static" / "index.html").read_text(encoding="utf-8")
    js_src = (root / "hfw_toolkit" / "web" / "static" / "app.js").read_text(encoding="utf-8")
    assert "chk-combine-anims-fbx" in html_src and "chk-strip-root-motion" in html_src
    assert "ch-chk-combine-anims-fbx" in html_src and "ch-chk-strip-root-motion" in html_src
    assert "combine_animations_fbx" in js_src and "strip_root_motion" in js_src

    # 4. Live end-to-end headless Blender 5.3 export (All-in-One FBX: Rig + Embedded PBR Textures + 3 Takes, In-Place!)
    cfg = ToolkitConfig.load()
    if not (cfg.streaming_graph_path.is_file() and cfg.blender_exe.is_file()):
        return

    import shutil
    from hfw_toolkit.blender import build_blend_headless
    from hfw_toolkit.decima import AssetCatalog, HFWGame
    from hfw_toolkit.extract import assemble_machine, resolve_machine_entity_id

    game = HFWGame(cfg)
    cat = AssetCatalog(cfg.index_db_path)
    try:
        oid, code, disp = resolve_machine_entity_id(game, cat, "Clawstrider")
        asm = assemble_machine(game, oid, codename=code, display_name=disp, variant_index=0, lod_index=2, include_broken_states=False)
        bdir = tmp_path / "cw_ue5"
        export_assembly_bundle(
            game,
            asm,
            bdir,
            max_texture_size=128,
            # Include 1587:401 (Melee_Attack: normally traverses 36.37m across the scene!) + 2 more locomotion clips
            animations="1587:401,1587:1006,1587:1134",
            strip_root_motion=True,
            combine_animations_fbx=True,
        )
        fbx_out = bdir / "Clawstrider.fbx"
        blend_out = bdir / "Clawstrider.blend"
        build_blend_headless(
            bdir,
            blend_out,
            config=cfg,
            export_fbx=fbx_out,
            build_control_rig=True,
            combine_animations_fbx=True,
            strip_root_motion=True,
        )
        assert fbx_out.is_file()
        anim_fbxs = list((bdir / "animations").glob("*.fbx")) if (bdir / "animations").exists() else []
        assert len(anim_fbxs) == 0, f"All-in-One mode must emit ZERO separate animations/*.fbx files, got {anim_fbxs}"

        # Copy ONLY Clawstrider.fbx into an isolated empty folder (zero external textures!) and re-import in Blender 5.3!
        iso_dir = tmp_path / "isolated_fbx"
        iso_dir.mkdir()
        iso_fbx = iso_dir / "Clawstrider.fbx"
        shutil.copy2(fbx_out, iso_fbx)

        verify_py = tmp_path / "verify_aio.py"
        verify_py.write_text(
            f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=r"{iso_fbx}", anim_offset=0.0)
arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
packed_imgs = [im for im in bpy.data.images if im.packed_file is not None]
acts = list(bpy.data.actions)
assert len(arms) == 1 and len(meshes) > 0, f"Expected 1 armature & meshes, got {{len(arms)}}, {{len(meshes)}}"
assert len(packed_imgs) >= 15, f"Expected embedded textures inside All-in-One FBX, got {{len(packed_imgs)}}"
assert len(acts) == 3, f"Expected 3 takes in All-in-One FBX, got {{len(acts)}}: {{[a.name for a in acts]}}"
arm = arms[0]
hips_max_any = 0.0
jump_z_max = 0.0
for act in acts:
    ad = arm.animation_data_create()
    ad.action = act
    if hasattr(ad, "action_slot") and hasattr(act, "slots") and len(act.slots) > 0:
        ad.action_slot = act.slots[0]
    f0, f1 = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
    hips_pts = []
    step = max(1, (f1 - f0) // 10)
    for fr in list(range(f0, f1 + 1, step)) + [f1]:
        bpy.context.scene.frame_set(fr)
        if "rootBone" in arm.pose.bones:
            rt = arm.pose.bones["rootBone"].matrix.to_translation()
            xy_len = (rt.x * rt.x + rt.y * rt.y) ** 0.5
            assert xy_len < 1e-4, f"rootBone moved horizontally {{xy_len}}m in {{act.name}} frame {{fr}}"
            jump_z_max = max(jump_z_max, float(rt.z))
        if "hipsBone" in arm.pose.bones:
            hips_pts.append(arm.pose.bones["hipsBone"].matrix.to_translation().copy())
    if len(hips_pts) >= 2:
        hips_max_any = max(hips_max_any, max((p - hips_pts[0]).length for p in hips_pts))
assert hips_max_any > 0.25, f"hipsBone should still animate dynamically in-place, got {{hips_max_any}}m"
assert jump_z_max > 1.8, f"Jump_Leap 1587:1006 should preserve ~2.0m vertical Z root height, got {{jump_z_max}}m"
print("UE5_ALL_IN_ONE_INPLACE_OK", len(acts), len(packed_imgs), round(jump_z_max, 3))
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(cfg.blender_exe), "--background", "--factory-startup", "--python", str(verify_py)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert res.returncode == 0 and "UE5_ALL_IN_ONE_INPLACE_OK 3 " in res.stdout, f"{res.stdout}\n{res.stderr}"
    finally:
        cat.close()
        game.close()


def test_python315_wheel_deps_lz4_cramjam_and_venv_self_healing(tmp_path: Path):
    """Verify cramjam LZ4 backend + pure-Python fallback, pyproject binary-wheel deps, CLI guard, and .bat .venv self-healing."""
    import subprocess
    import sys
    import tomllib

    from hfw_toolkit.decima.dsar import LZ4_BACKEND, _lz4_block_decompress_py, decompress_lz4_block

    root = Path(__file__).resolve().parent.parent

    # 1. pyproject.toml uses cramjam (has prebuilt Windows cp311-cp315 wheels) instead of C-build-requiring lz4
    pp = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pp["project"]["dependencies"]
    assert any(d.startswith("cramjam") for d in deps), deps
    assert not any(d == "lz4" or d.startswith("lz4 ") or d.startswith("lz4>") or d.startswith("lz4=") for d in deps), deps

    # 2. cramjam backend + pure-Python fallback both match bit-exact (including overlapping RLE matches & long literals)
    assert LZ4_BACKEND in ("cramjam", "lz4")
    import cramjam

    payload = (b"A" * 400) + (b"HorizonForbiddenWest_" * 300) + bytes(range(256)) * 8 + (b"\x00\xff" * 200)
    comp = bytes(cramjam.lz4.compress_block(payload))
    # Strip 4-byte prepended uncompressed size header written by cramjam.lz4.compress_block
    raw_block = comp[4:]
    assert decompress_lz4_block(raw_block, len(payload)) == payload
    assert _lz4_block_decompress_py(raw_block, len(payload)) == payload

    # 3. Live DSAR verification if HFW game files are present
    cfg = ToolkitConfig.load()
    if cfg.package_dir.is_dir():
        from hfw_toolkit.decima.dsar import BinaryStorageFile

        core = next(cfg.package_dir.glob("*.core"), None)
        if core is not None:
            bf = BinaryStorageFile(core)
            try:
                tested = 0
                for _off, coff, sz, csz, ctype in bf.chunks:
                    if ctype != 0:
                        bf._fp.seek(coff)
                        cbytes = bf._fp.read(csz)
                        d_fast = decompress_lz4_block(cbytes, sz)
                        d_py = _lz4_block_decompress_py(cbytes, sz)
                        assert len(d_fast) == sz and d_fast == d_py
                        tested += 1
                        if tested >= 8:
                            break
                assert tested >= 1
            finally:
                bf.close()

    # 4. CLI friendly missing-dependency guard (simulates missing numpy without ugly "Did you mean: 'runpy'?" traceback)
    guard_probe = tmp_path / "probe_cli_guard.py"
    guard_probe.write_text(
        f"""
import importlib.util, sys
sys.path.insert(0, r"{root}")
_orig = importlib.util.find_spec
def _fake(name, *a, **kw):
    if name == "numpy":
        return None
    return _orig(name, *a, **kw)
importlib.util.find_spec = _fake
import hfw_toolkit.cli
""",
        encoding="utf-8",
    )
    r_guard = subprocess.run([sys.executable, str(guard_probe)], capture_output=True, text=True, timeout=15)
    assert r_guard.returncode == 1
    assert "Missing required Python packages" in r_guard.stderr
    assert "numpy" in r_guard.stderr
    assert "Setup_And_Doctor.bat --repair" in r_guard.stderr
    assert "Did you mean: 'runpy'" not in r_guard.stderr

    # 5. Windows .bat launcher health-check detects BOTH healthy .venv AND broken/empty .venv!
    if sys.platform == "win32":
        for fname in ("Setup_And_Doctor.bat", "Launch_HFW_Studio.bat"):
            txt = (root / fname).read_text(encoding="ascii")
            assert "[!]" not in txt, f"{fname} contains unescaped [!] under EnableDelayedExpansion"
            assert ":CHECK_VENV_HEALTH" in txt and "--prefer-binary" in txt and "--repair" in txt
            idx = txt.rfind(":ENSURE_VENV")
            assert idx > 0

            # Test :ENSURE_VENV end-to-end on the REAL healthy workspace -> returns exit code 0 AND VENV_READY=1!
            p_ok = tmp_path / f"chk_ok_{fname}"
            p_ok.write_bytes(
                (
                    "@echo off\r\nsetlocal EnableDelayedExpansion\r\n"
                    f'cd /d "{root}"\r\n'
                    'set "REBUILD_VENV=0"\r\n'
                    "call :ENSURE_VENV\r\nset EC=!errorlevel!\r\necho ENSURE_EC=!EC!\r\necho VENV_READY=!VENV_READY!\r\necho VENV_OK=!VENV_OK!\r\nexit /b 0\r\n"
                    + txt[idx:]
                ).encode("ascii")
            )
            res_ok = subprocess.run(["cmd", "/c", str(p_ok)], capture_output=True, text=True, timeout=15)
            assert res_ok.returncode == 0, f"{res_ok.stdout}\n{res_ok.stderr}"
            assert "ENSURE_EC=0" in res_ok.stdout, f":ENSURE_VENV leaked non-zero errorlevel: {res_ok.stdout}"
            assert "VENV_READY=1" in res_ok.stdout and "VENV_OK=1" in res_ok.stdout, f"{res_ok.stdout}\n{res_ok.stderr}"

            # Test :CHECK_VENV_HEALTH on a 0-byte corrupted .venv/Scripts/python.exe -> VENV_OK=0 instantly (no Windows GUI popup!)
            corrupt_dir = tmp_path / f"corrupt_{fname.replace('.', '_')}"
            (corrupt_dir / ".venv" / "Scripts").mkdir(parents=True, exist_ok=True)
            (corrupt_dir / ".venv" / "Scripts" / "python.exe").write_bytes(b"")
            p_cor = tmp_path / f"chk_cor_{fname}"
            p_cor.write_bytes(
                (
                    "@echo off\r\nsetlocal EnableDelayedExpansion\r\n"
                    f'cd /d "{corrupt_dir}"\r\n'
                    "call :CHECK_VENV_HEALTH\r\necho VENV_OK=!VENV_OK!\r\nexit /b 0\r\n"
                    + txt[idx:]
                ).encode("ascii")
            )
            res_cor = subprocess.run(["cmd", "/c", str(p_cor)], capture_output=True, text=True, timeout=10)
            assert res_cor.returncode == 0 and "VENV_OK=0" in res_cor.stdout, f"{res_cor.stdout}\n{res_cor.stderr}"

            # Test :CHECK_VENV_HEALTH on a REAL empty Python .venv (no numpy — exact failed-install state!) -> VENV_OK=0!
            empty_dir = tmp_path / f"empty_{fname.replace('.', '_')}"
            subprocess.run(
                [sys.executable, "-m", "venv", "--without-pip", str(empty_dir / ".venv")],
                check=True,
                capture_output=True,
                timeout=20,
            )
            p_bad = tmp_path / f"chk_bad_{fname}"
            p_bad.write_bytes(
                (
                    "@echo off\r\nsetlocal EnableDelayedExpansion\r\n"
                    f'cd /d "{empty_dir}"\r\n'
                    "call :CHECK_VENV_HEALTH\r\necho VENV_OK=!VENV_OK!\r\nexit /b 0\r\n"
                    + txt[idx:]
                ).encode("ascii")
            )
            res_bad = subprocess.run(["cmd", "/c", str(p_bad)], capture_output=True, text=True, timeout=15)
            assert res_bad.returncode == 0 and "VENV_OK=0" in res_bad.stdout, f"{res_bad.stdout}\n{res_bad.stderr}"


def test_horus_animations_reorigin_variants_and_vectorized_remap():
    """Verify Horus baked world-map root anchors (~4.8 km) auto-reorigin to (0,0,0) and all 3 variants discover matching clips."""
    import time
    import numpy as np

    from hfw_toolkit.extract.animations import DecodedAnimation, remap_animation_to_blender_basis
    from hfw_toolkit.extract.skeleton import JointInfo, SkeletonData

    # 1. Synthetic unit test: 4.8 km world-baked rootBone anchor auto-reorigins to (0,0,0) while preserving relative traversal!
    eye = np.eye(4, dtype=np.float64)
    hips_w = np.eye(4, dtype=np.float64)
    hips_w[2, 3] = 34.8
    skel = SkeletonData(
        object_id="6719:0",
        joints=[
            JointInfo(index=0, name="rootBone", parent_index=-1, uuid="u0", local_matrix=eye.copy(), world_matrix=eye.copy()),
            JointInfo(index=1, name="groundBone", parent_index=0, uuid="u1", local_matrix=eye.copy(), world_matrix=eye.copy()),
            JointInfo(index=2, name="hipsBone", parent_index=1, uuid="u2", local_matrix=hips_w.copy(), world_matrix=hips_w.copy()),
        ],
        helpers=[],
    )
    F = 8
    trans = np.zeros((F, 3, 3), dtype=np.float32)
    # Baked Burning Shores beach coordinate + 40m relative walk along Y
    trans[:, 0, 0] = -310.4
    trans[:, 0, 1] = np.linspace(-4833.2, -4793.2, F)
    trans[:, 0, 2] = 242.8
    trans[:, 2, :] = np.array([-1.5, 29.0, 50.5], dtype=np.float32)
    rots = np.zeros((F, 3, 4), dtype=np.float32)
    rots[:, :, 3] = 1.0
    scales = np.ones((F, 3, 3), dtype=np.float32)
    dec = DecodedAnimation(
        anim_id="14110:1012",
        name="Horus_Walk_Test",
        category="combat",
        skeleton_id="6719:0",
        duration=0.25,
        sample_rate=30.0,
        num_frames=F,
        joint_names=["rootBone", "groundBone", "hipsBone"],
        rotations_xyzw=rots,
        translations=trans,
        scales=scales,
        has_rot_track=np.array([True, False, True]),
        has_trans_track=np.array([True, False, True]),
        has_scale_track=np.array([False, False, False]),
    )
    rem_norm = remap_animation_to_blender_basis(dec, skel, strip_root_motion=False)
    rem_ip = remap_animation_to_blender_basis(dec, skel, strip_root_motion=True)
    rk = rem_norm["joint_names"].index("rootBone")
    assert float(np.linalg.norm(rem_norm["loc"][0, rk])) < 1e-4
    assert abs(float(rem_norm["loc"][-1, rk, 1]) - 40.0) < 1e-3
    assert float(np.max(np.abs(rem_ip["loc"][:, rk]))) == 0.0

    # 2. Live Horus archive check: all 3 variants discover >=100 matching clips & 14110:1012 remaps in <0.8s centered at origin!
    cfg = ToolkitConfig.load()
    if not (cfg.streaming_graph_path.is_file() and cfg.index_db_path.is_file()):
        return

    from hfw_toolkit.decima import AssetCatalog, HFWGame
    from hfw_toolkit.extract import (
        discover_entity_animations,
        resolve_machine_entity_id,
        resolve_machine_variant_skeleton,
    )
    from hfw_toolkit.extract.animations import decode_animation_resource

    game = HFWGame(cfg)
    cat = AssetCatalog(cfg.index_db_path)
    try:
        oid, _code, _disp = resolve_machine_entity_id(game, cat, "Horus")
        v0_oid, sk0_id, sk0 = resolve_machine_variant_skeleton(game, oid, variant_index=0, extract_skel=True)
        v1_oid, sk1_id, _ = resolve_machine_variant_skeleton(game, oid, variant_index=1, extract_skel=False)
        v2_oid, sk2_id, _ = resolve_machine_variant_skeleton(game, oid, variant_index=2, extract_skel=False)
        assert sk0_id == sk1_id and sk2_id and sk2_id != sk0_id and sk0 is not None

        c1 = discover_entity_animations(game, entity_group_id=v1_oid.group_id, asset_kind="machine", target_skeleton_id=sk1_id)
        c2 = discover_entity_animations(game, entity_group_id=v2_oid.group_id, asset_kind="machine", target_skeleton_id=sk2_id)
        assert len(c1) >= 100, f"Horus v1 should inherit all >=100 skeleton clips, got {len(c1)}"
        assert len(c2) >= 100, f"Horus v2 Drill Tentacles should discover >=100 clips, got {len(c2)}"

        dec_live = decode_animation_resource(game, c1[0].anim_id)
        t0 = time.perf_counter()
        rem_live = remap_animation_to_blender_basis(dec_live, sk0)
        assert (time.perf_counter() - t0) < 1.5
        lk = rem_live["joint_names"].index("rootBone")
        assert float(np.linalg.norm(rem_live["loc"][0, lk])) < 1.0
    finally:
        cat.close()
        game.close()


def test_root_motion_bind_pose_jaws_and_vertical_z(tmp_path: Path):
    """Regression test for the 3 animation/root-motion fixes:
    1. `resolve_machine_variant_skeleton(extract_skel=True)` resolves full 4-tier bind pose on `HasBindPose=False`
       machines (Behemoth, Shell-Walker, Longleg) so `export-pack` never explodes models into detached parts.
    2. Clawstrider showcase selects active combat clips (not BreakFree_Struggle), jaw animations animate dynamically,
       `overwrite_existing=True` refreshes stale Actions on toggle, and unkeyed bones reset cleanly between Actions.
    3. `strip_root_motion=True` strips ONLY horizontal X/Y root displacement while preserving vertical Z jumps/pounces.
    """
    import subprocess
    import numpy as np

    cfg = ToolkitConfig.load()
    if not (cfg.streaming_graph_path.is_file() and cfg.index_db_path.is_file() and cfg.blender_exe.is_file()):
        return

    from hfw_toolkit.blender import build_blend_headless
    from hfw_toolkit.decima import AssetCatalog, HFWGame
    from hfw_toolkit.extract import (
        assemble_machine,
        discover_entity_animations,
        export_animation_pack,
        resolve_machine_entity_id,
        resolve_machine_variant_skeleton,
    )
    from hfw_toolkit.extract.animations import select_diverse_animations

    game = HFWGame(cfg)
    cat = AssetCatalog(cfg.index_db_path)
    try:
        # 1. Exact bind-pose parity on HasBindPose=False machines (Behemoth, Shell-Walker, Longleg)
        for mname in ("Behemoth", "Shell-Walker", "Longleg"):
            oid, code, disp = resolve_machine_entity_id(game, cat, mname)
            v_oid, _sid, fast_skel = resolve_machine_variant_skeleton(game, oid, variant_index=0, extract_skel=True)
            asm = assemble_machine(
                game, oid, codename=code, display_name=disp, variant_index=0, lod_index=2, include_broken_states=False
            )
            assert fast_skel is not None and len(asm.skeleton.joints) >= len(fast_skel.joints)
            # Original SMR.Skeleton indices 0..N-1 must stay 1:1 (extra mesh_skel deformer joints append at N..)
            n_base = len(fast_skel.joints)
            assert [j.name for j in asm.skeleton.joints[:n_base]] == [j.name for j in fast_skel.joints]
            max_diff = max(
                float(np.max(np.abs(fj.world_matrix - aj.world_matrix)))
                for fj, aj in zip(fast_skel.joints, asm.skeleton.joints[:n_base])
            )
            assert max_diff < 1e-4, f"{mname}: fast_skel world_matrix drifted {max_diff} from assemble_machine"

        # 2. Clawstrider showcase picks real offensive combat clip (not BreakFree_Struggle)
        cw_oid, cw_code, cw_disp = resolve_machine_entity_id(game, cat, "Clawstrider")
        cw_v_oid, cw_sid, cw_skel = resolve_machine_variant_skeleton(game, cw_oid, variant_index=0, extract_skel=True)
        cw_clips = discover_entity_animations(
            game, entity_group_id=cw_v_oid.group_id, asset_kind="machine", target_skeleton_id=cw_sid or None, limit=None
        )
        showcase5 = select_diverse_animations(cw_clips, 5)
        combat_picks = [c.name for c in showcase5 if c.category == "combat"]
        assert combat_picks and "BreakFree" not in combat_picks[0], f"Unexpected combat showcase pick: {combat_picks}"

        # 3. End-to-end Blender 5.3 test on Behemoth (HasBindPose=False export-pack + overwrite toggle)
        #    and Clawstrider (jaws animate in Scream_Roar, reset cleanly in Idle_Stance, Jump_Leap keeps +2m Z!)
        bh_oid, bh_code, bh_disp = resolve_machine_entity_id(game, cat, "Behemoth")
        bh_asm = assemble_machine(
            game, bh_oid, codename=bh_code, display_name=bh_disp, variant_index=0, lod_index=2, include_broken_states=False
        )
        bh_bundle = tmp_path / "behemoth_bundle"
        export_assembly_bundle(game, bh_asm, bh_bundle, max_texture_size=64, animations=None)
        bh_blend = tmp_path / "behemoth.blend"
        build_blend_headless(bh_bundle, bh_blend, config=cfg, build_control_rig=True)

        bh_v_oid, _bh_sid, bh_fast_skel = resolve_machine_variant_skeleton(game, bh_oid, variant_index=0, extract_skel=True)
        bh_pack_raw = tmp_path / "behemoth_pack_raw"
        bh_pack_ip = tmp_path / "behemoth_pack_ip"
        export_animation_pack(
            game, bh_fast_skel, bh_pack_raw, entity_group_id=bh_v_oid.group_id,
            asset_kind="machine", animations_spec="3", strip_root_motion=False,
        )
        export_animation_pack(
            game, bh_fast_skel, bh_pack_ip, entity_group_id=bh_v_oid.group_id,
            asset_kind="machine", animations_spec="3", strip_root_motion=True,
        )

        cw_asm = assemble_machine(
            game, cw_oid, codename=cw_code, display_name=cw_disp, variant_index=0, lod_index=2, include_broken_states=False
        )
        cw_bundle = tmp_path / "claw_bundle"
        export_assembly_bundle(game, cw_asm, cw_bundle, max_texture_size=64, animations=None)
        cw_blend = tmp_path / "claw.blend"
        build_blend_headless(cw_bundle, cw_blend, config=cfg, build_control_rig=True)

        cw_pack = tmp_path / "claw_pack_ip"
        export_animation_pack(
            game, cw_skel, cw_pack, entity_group_id=cw_v_oid.group_id,
            asset_kind="machine", animations_spec="1587:1212,1587:1070,1587:1006", strip_root_motion=True,
        )

        root_dir = Path(__file__).resolve().parent.parent
        cr_py = root_dir / "hfw_toolkit" / "blender" / "control_rig.py"
        verify_py = tmp_path / "verify_all3.py"
        verify_py.write_text(
            f"""
import importlib.util, math
import bpy
from mathutils import Vector

spec = importlib.util.spec_from_file_location("cr_mod", r"{cr_py}")
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)

# --- A. Behemoth export-pack integrity + overwrite_existing refresh ---
bpy.ops.wm.open_mainfile(filepath=r"{bh_blend}")
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
bpy.context.scene.frame_set(1)
rest_radii = [
    (arm.pose.bones[b.name].matrix.to_translation() - arm.pose.bones["hipsBone"].matrix.to_translation()).length
    for b in arm.data.bones
    if not b.name.startswith(("CTRL_", "MCH_", "ORG_")) and b.name not in ("rootBone", "groundBone")
] if "hipsBone" in arm.pose.bones else []
rest_max_r = max(rest_radii) if rest_radii else 6.0

# Import raw pack, then overwrite with in-place pack!
acts_raw = cr.import_animations_into_armature(arm, r"{bh_pack_raw}", activate_first=True, overwrite_existing=True)
assert len(acts_raw) == 3
acts_ip = cr.import_animations_into_armature(arm, r"{bh_pack_ip}", activate_first=True, overwrite_existing=True)
assert len(acts_ip) == 3
assert all(bool(a.get("hfw_strip_root_motion")) for a in acts_ip), "overwrite_existing failed to refresh Actions"

# Verify zero exploded bones (no bone flies > 2.2x rest radius away from hipsBone)
for act in acts_ip:
    cr.assign_action_to_armature(arm, act)
    f0, f1 = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
    for fr in (f0, (f0 + f1) // 2, f1):
        bpy.context.scene.frame_set(fr)
        if "rootBone" in arm.pose.bones:
            rt = arm.pose.bones["rootBone"].matrix.to_translation()
            assert math.hypot(rt.x, rt.y) < 1e-4, f"Behemoth rootBone XY drifted {{rt}} in {{act.name}}"
        if "hipsBone" in arm.pose.bones:
            hp = arm.pose.bones["hipsBone"].matrix.to_translation()
            max_r = max(
                (arm.pose.bones[b.name].matrix.to_translation() - hp).length
                for b in arm.data.bones
                if not b.name.startswith(("CTRL_", "MCH_", "ORG_")) and b.name not in ("rootBone", "groundBone")
            )
            assert max_r < rest_max_r * 2.2, f"Behemoth exploded! max bone radius={{max_r:.2f}}m vs rest={{rest_max_r:.2f}}m"

# --- B. Clawstrider jaws (Scream_Roar opens, Idle_Stance resets cleanly) + Jump_Leap preserves +2m Z ---
bpy.ops.wm.open_mainfile(filepath=r"{cw_blend}")
carm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
cacts = cr.import_animations_into_armature(carm, r"{cw_pack}", activate_first=True, overwrite_existing=True)
by_id = {{str(a.get("hfw_anim_id", "")): a for a in cacts}}
assert "1587:1212" in by_id and "1587:1070" in by_id and "1587:1006" in by_id

# Check Scream_Roar opens L_jaw_sjnt_0 dynamically (>= 30 deg)
cr.assign_action_to_armature(carm, by_id["1587:1212"])
max_jaw_deg = 0.0
f0, f1 = int(round(by_id["1587:1212"].frame_range[0])), int(round(by_id["1587:1212"].frame_range[1]))
for fr in range(f0, f1 + 1, 2):
    bpy.context.scene.frame_set(fr)
    ang = math.degrees(carm.pose.bones["L_jaw_sjnt_0"].matrix_basis.to_quaternion().angle)
    max_jaw_deg = max(max_jaw_deg, ang)
assert max_jaw_deg >= 30.0, f"Expected Clawstrider jaw opening >= 30 deg in Scream_Roar, got {{max_jaw_deg:.1f}}"

# Switch to Idle_Stance (which has NO Decima jaw track) -> frame-1 rest padding MUST reset jaw to ~0 deg!
bpy.context.scene.frame_set(17)  # peak roar frame first
cr.assign_action_to_armature(carm, by_id["1587:1070"])
bpy.context.scene.frame_set(5)
idle_jaw_deg = math.degrees(carm.pose.bones["L_jaw_sjnt_0"].matrix_basis.to_quaternion().angle)
assert idle_jaw_deg < 0.5, f"Stale jaw pose bled into Idle_Stance: {{idle_jaw_deg:.2f}} deg"

# Check Jump_Leap 1587:1006 keeps vertical Z (~2.0m) while locking horizontal XY to 0!
cr.assign_action_to_armature(carm, by_id["1587:1006"])
f0, f1 = int(round(by_id["1587:1006"].frame_range[0])), int(round(by_id["1587:1006"].frame_range[1]))
max_z = 0.0
for fr in range(f0, f1 + 1):
    bpy.context.scene.frame_set(fr)
    rt = carm.pose.bones["rootBone"].matrix.to_translation()
    assert math.hypot(rt.x, rt.y) < 1e-4, f"Clawstrider Jump_Leap XY drifted {{rt}}"
    max_z = max(max_z, float(rt.z))
assert max_z > 1.85, f"Clawstrider Jump_Leap vertical Z lost! max_z={{max_z:.3f}}m"
print("ALL3_REGRESSION_OK", round(max_jaw_deg, 1), round(idle_jaw_deg, 3), round(max_z, 3))
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(cfg.blender_exe), "--background", "--factory-startup", "--python", str(verify_py)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert res.returncode == 0 and "ALL3_REGRESSION_OK " in res.stdout, f"{res.stdout}\n{res.stderr}"
    finally:
        cat.close()
        game.close()


def test_shellwalker_cargo_crate_and_skin_weights_rigging(tmp_path: Path):
    """Verify Shell-Walker cargo crate assembly, skin-weight/helper integrity, procedural twin parenting, and Control Rig limb coverage."""
    import subprocess
    import numpy as np

    cfg = ToolkitConfig.load()
    if not cfg.streaming_graph_path.is_file():
        pytest.skip("HFW game data not available")

    from hfw_toolkit.blender import build_blend_headless
    from hfw_toolkit.blender.bundle import export_assembly_bundle
    from hfw_toolkit.blender.control_rig import analyze_rig_chains
    from hfw_toolkit.decima import AssetCatalog, HFWGame
    from hfw_toolkit.extract import assemble_machine, resolve_machine_entity_id

    game = HFWGame(cfg)
    cat = AssetCatalog(cfg.index_db_path)
    try:
        # 1. Shell-Walker Standard (v0) & Apex (v1): hexagonal CargoCrate attached to C_box_0_jnt / Box_Lx_helper
        sw_oid, sw_code, sw_disp = resolve_machine_entity_id(game, cat, "Shell-Walker")
        for v_idx in (0, 1):
            sw_asm = assemble_machine(
                game,
                sw_oid,
                codename=sw_code,
                display_name=sw_disp,
                variant_index=v_idx,
                lod_index=0,
                include_broken_states=(v_idx == 0),
            )
            intact_crates = [
                p for p in sw_asm.parts if "cargocrate" in p.name.lower() and p.enabled_by_default
            ]
            assert len(intact_crates) >= 1, f"Shell-Walker v{v_idx} missing enabled CargoCrate!"
            crate = intact_crates[0]
            crate_verts = sum(len(pr.positions) for pr in crate.mesh.primitives)
            assert crate_verts >= 10_000, f"Unexpectedly small CargoCrate mesh: {crate_verts} verts"
            assert crate.parent_joint_name == "C_box_0_jnt"
            assert crate.helper_name == "Box_Lx_helper"
            box_j = sw_asm.skeleton.joint_by_name["C_box_0_jnt"]
            all_v = np.concatenate([pr.positions for pr in crate.mesh.primitives if len(pr.positions)], axis=0)
            v_world = (crate.world_matrix[:3, :3] @ all_v.T).T + crate.world_matrix[:3, 3]
            crate_center = v_world.mean(axis=0)
            assert float(np.linalg.norm(crate_center - box_j.world_matrix[:3, 3])) < 0.25
            if v_idx == 0:
                dmg_crates = [
                    p for p in sw_asm.parts if "cargocrate" in p.name.lower() and not p.enabled_by_default
                ]
                assert len(dmg_crates) >= 1, "Shell-Walker missing damaged CargoCrate state"

        # 2. Skin weight, helper deduplication, procedural twin & Control Rig limb-coverage audit
        audit_targets = [
            ("Redeye Watcher", 0),
            ("Burrower", 0),
            ("Rockbreaker", 0),
            ("Rockbreaker", 2),
            ("Snapmaw", 0),
            ("Longleg", 0),
            ("Bellowback", 0),
            ("Bilegut", 0),
        ]
        assemblies = {}
        for mname, lod in audit_targets:
            oid, code, disp = resolve_machine_entity_id(game, cat, mname)
            asm = assemble_machine(
                game, oid, codename=code, display_name=disp, variant_index=0, lod_index=lod, include_broken_states=False
            )
            assemblies[(mname, lod)] = asm
            sk = asm.skeleton

            # Zero duplicate named helpers
            seen_h: set[str] = set()
            for h in sk.helpers:
                if h.name:
                    assert h.name not in seen_h, f"{mname} duplicate helper {h.name}"
                    seen_h.add(h.name)

            hips_idx = next(
                (j.index for j in sk.joints if j.name.lower() in ("hipsbone", "c_hips_sjnt_0", "pelvis")),
                None,
            )
            assert hips_idx is not None

            def _is_desc(ji: int, anc: int) -> bool:
                cur, seen = ji, set()
                while 0 <= cur < len(sk.joints) and cur not in seen:
                    if cur == anc:
                        return True
                    seen.add(cur)
                    cur = sk.joints[cur].parent_index
                return False

            for p in asm.parts:
                if not p.is_skinned or not p.enabled_by_default:
                    continue
                for pr in p.mesh.primitives:
                    if len(pr.positions) == 0:
                        continue
                    assert pr.bone_indices is not None and pr.bone_weights is not None
                    bi, bw = pr.bone_indices, pr.bone_weights
                    assert int(np.sum(bw.sum(axis=1) < 0.01)) == 0, f"{mname} LOD{lod} {p.name} has zero-weight verts"
                    assert int(np.sum((bi >= len(sk.joints)) & (bw > 1e-5))) == 0, f"{mname} LOD{lod} {p.name} OOB bone"
                    assert int(np.sum((bi == 0) & (bw > 0.05))) == 0, f"{mname} LOD{lod} {p.name} weighted to rootBone!"
                    for ji in np.unique(bi[bw > 0.05]):
                        assert _is_desc(int(ji), hips_idx), (
                            f"{mname} LOD{lod} {p.name} weighted to non-hips bone {sk.joints[int(ji)].name}"
                        )

            if lod == 0:
                by_name = {j.name: j for j in sk.joints}
                jspecs = [
                    {
                        "name": j.name,
                        "parent_name": sk.joints[j.parent_index].name if 0 <= j.parent_index < len(sk.joints) else None,
                        "head": j.world_matrix[:3, 3].tolist(),
                    }
                    for j in sk.joints
                ]
                spec = analyze_rig_chains(jspecs)
                spine_set = (
                    set(spec.get("spine") or ())
                    | set(spec.get("neck") or ())
                    | {spec.get("hips"), spec.get("chest"), spec.get("root"), spec.get("ground")}
                )
                for kind in ("legs", "arms"):
                    for limb in spec.get(kind) or ():
                        ik_b = list(limb.get("ik_bones") or ())
                        if not ik_b:
                            continue
                        upper = list(limb.get("upper_bones") or ())
                        clav = limb.get("clavicle")
                        used = set(ik_b) | set(upper) | ({clav} if clav else set())
                        cur_nm = ik_b[0]
                        while cur_nm and cur_nm in by_name:
                            j = by_name[cur_nm]
                            p_nm = sk.joints[j.parent_index].name if 0 <= j.parent_index < len(sk.joints) else None
                            if p_nm is None or p_nm in spine_set:
                                break
                            assert p_nm in used, f"{mname} {limb['name']} skipped upper limb bone {p_nm}!"
                            cur_nm = p_nm

        # Specific key parent checks
        rw_sk = assemblies[("Redeye Watcher", 0)].skeleton
        assert rw_sk.joints[rw_sk.joint_by_name["R_DwlegProc_jnt_0"].parent_index].name == "R_Dwleg_jnt_0"
        assert rw_sk.joints[rw_sk.joint_by_name["L_DwlegProc_jnt_0"].parent_index].name == "L_Dwleg_jnt_0"

        bb_sk = assemblies[("Bellowback", 0)].skeleton
        assert bb_sk.joints[bb_sk.joint_by_name["SacSacleJnt0_proc"].parent_index].name == "SacSacleJnt0"
        assert bb_sk.joints[bb_sk.joint_by_name["SacSacleJnt1_proc"].parent_index].name == "SacSacleJnt1"

        bw_sk = assemblies[("Burrower", 0)].skeleton
        assert "L_Ear_djnt_0" in bw_sk.joint_by_name and "R_Ear_djnt_0" in bw_sk.joint_by_name

        # 3. End-to-end Blender 5.3 verification (Shell-Walker crate + Burrower + Redeye Watcher IK shin lock)
        if not cfg.blender_exe.is_file():
            return

        sw_asm_l2 = assemble_machine(
            game, sw_oid, codename=sw_code, display_name=sw_disp, variant_index=0, lod_index=2, include_broken_states=False
        )
        blends: dict[str, Path] = {}
        for slug, asm_obj in [
            ("shell_walker", sw_asm_l2),
            ("burrower", assemblies[("Burrower", 0)]),
            ("redeye_watcher", assemblies[("Redeye Watcher", 0)]),
        ]:
            bdir = tmp_path / f"b_{slug}"
            export_assembly_bundle(game, asm_obj, bdir, max_texture_size=64, animations=None)
            bpath = tmp_path / f"{slug}.blend"
            build_blend_headless(bdir, bpath, config=cfg, build_control_rig=True)
            blends[slug] = bpath

        verify_py = tmp_path / "verify_weights_crate.py"
        verify_py.write_text(
            f"""
import bpy, numpy as np

def check_hips_shift(blend_path, expect_crate=False):
    bpy.ops.wm.open_mainfile(filepath=blend_path)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    arm["hfw_rig_master"] = 0.0
    bpy.context.view_layer.update()

    if expect_crate:
        crates = [o for o in bpy.data.objects if o.type == "MESH" and "cargocrate" in o.name.lower() and not o.hide_viewport]
        assert len(crates) >= 1, "Shell-Walker blend missing visible CargoCrate object!"
        assert crates[0].parent_bone == "Box_Lx_helper", f"Unexpected crate parent_bone={{crates[0].parent_bone}}"

    def snap():
        dg = bpy.context.evaluated_depsgraph_get()
        out = {{}}
        for o in bpy.data.objects:
            if o.type != "MESH" or o.hide_viewport:
                continue
            ev = o.evaluated_get(dg)
            em = ev.to_mesh()
            if len(em.vertices):
                co = np.empty(len(em.vertices) * 3, dtype=np.float64)
                em.vertices.foreach_get("co", co)
                co = co.reshape(-1, 3)
                M = np.array(ev.matrix_world, dtype=np.float64)
                out[o.name] = (M[:3, :3] @ co.T).T + M[:3, 3]
            ev.to_mesh_clear()
        return out

    p0 = snap()
    hips_pb = arm.pose.bones["hipsBone"]
    R_inv = np.array(hips_pb.bone.matrix_local.to_3x3().inverted(), dtype=np.float64)
    delta_local = R_inv @ np.array([0.0, 0.0, 1.5], dtype=np.float64)
    hips_pb.location = tuple(delta_local.tolist())
    bpy.context.view_layer.update()
    p1 = snap()

    for name, a0 in p0.items():
        disp = np.linalg.norm(p1[name] - a0, axis=1)
        stuck = int(np.sum(disp < 0.20))
        partial = int(np.sum((disp >= 0.20) & (disp < 1.35)))
        assert stuck == 0 and partial == 0, f"{{blend_path}} {{name}}: stuck={{stuck}} partial={{partial}}"

check_hips_shift(r"{blends['shell_walker']}", expect_crate=True)
check_hips_shift(r"{blends['burrower']}")
check_hips_shift(r"{blends['redeye_watcher']}")

# Verify Redeye Watcher IK leg lift keeps shin (R_DwlegProc_jnt_0) locked to foot (R_Ftleg_jnt_0)
bpy.ops.wm.open_mainfile(filepath=r"{blends['redeye_watcher']}")
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
arm["hfw_rig_master"] = 1.0
arm["hfw_ik_fk_legs"] = 1.0
bpy.context.view_layer.update()

def shin_foot_gap():
    dg = bpy.context.evaluated_depsgraph_get()
    body = next(o for o in bpy.data.objects if o.type == "MESH" and "BodyMesh" in o.name)
    ev = body.evaluated_get(dg)
    em = ev.to_mesh()
    vp = body.vertex_groups["R_DwlegProc_jnt_0"].index
    vf = body.vertex_groups["R_Ftleg_jnt_0"].index
    ap = np.array([list(ev.matrix_world @ v.co) for v in em.vertices if any(g.group == vp and g.weight > 0.5 for g in v.groups)])
    af = np.array([list(ev.matrix_world @ v.co) for v in em.vertices if any(g.group == vf and g.weight > 0.5 for g in v.groups)])
    ev.to_mesh_clear()
    return float(np.min(np.linalg.norm(ap[:, None, :] - af[None, :, :], axis=-1)))

gap_rest = shin_foot_gap()
arm.pose.bones["CTRL_IK_Leg_R"].location = (0.0, 0.25, 0.35)
bpy.context.view_layer.update()
gap_lifted = shin_foot_gap()
ft_z = float(arm.pose.bones["R_Ftleg_jnt_0"].matrix.to_translation().z)
assert ft_z > 0.50, f"Watcher IK leg did not lift: ft_z={{ft_z}}"
assert abs(gap_lifted - gap_rest) < 0.002, f"Watcher shin detached from foot! rest={{gap_rest}} lifted={{gap_lifted}}"
print("WEIGHTS_AND_CRATE_BLENDER_OK", round(gap_rest * 1000, 2), round(gap_lifted * 1000, 2), round(ft_z, 3))
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            [str(cfg.blender_exe), "--background", "--factory-startup", "--python", str(verify_py)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert res.returncode == 0 and "WEIGHTS_AND_CRATE_BLENDER_OK " in res.stdout, f"{res.stdout}\n{res.stderr}"
    finally:
        cat.close()
        game.close()








