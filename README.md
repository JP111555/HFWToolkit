# HFWToolkit

A read-only asset extraction and research toolkit for **Horizon Forbidden West Complete Edition (PC)** (`Decima Engine`), built for **Blender 4.2+ / 5.x** and **Unreal Engine 5**.

Reads directly from your local HFW installation (no game injectors or external RTTI dumps required) and auto-detects Steam/Epic install paths and Blender.

## DISCLAIMER

HFW Toolkit is a project entirely managed by me who is using AI to program the entire tool, which is not a great programmer at times to say the least. So more than likely you WILL run into a bug later down the line or right as you boot up the tool. Please report any issues or bugs you face to the github repo's issues section and I'll try to fix them when I get the time. As since it's just me working on this, many of the bugs will slip under my radar and only can really be picked up from people using the tool so report as many as you can so I can hopefully make this tool a bug free experince down the line. 

Hope you enjoy using the tool!
- JP
---

## Core Features

- **Machines (Base Game & *Burning Shores*):** Export rigged machines (including the Horus/Titan, variants, destructible armor plates, and materials/shaders) to Blender and Unreal Engine 5.
- **Characters & Outfits:** Assemble Aloy (all Base + DLC outfits), companions, and modular tribal NPCs into a unified rigged model via the browser UI or a text prompt (e.g. `"Aloy Carja Blazon no headgear"`).
- **In-Game Animations & In-Place Mode:** Decode and export native animations for machines and characters, with an optional **In-Place (No Root Move)** mode (`--strip-root-motion`) that removes root-bone traversal while keeping body and limb motion intact.
- **Blender & Unreal Engine 5 Export:**
  - **Blender:** Exports ready-to-open `.blend` files with packed textures, plus an optional Blender N-Panel add-on (`hfw-toolkit install-blender-addon`).
  - **Unreal Engine 5:** Export either via the standard UE5 script pipeline (`ue5_import_*.py` + separate animation FBXs) or as a single **All-in-One `.fbx`** (`--combine-anims-fbx`) containing the rig, meshes, embedded PBR textures, and all animations in one file.
- **Runtime-Generated Control Rigs:** Optionally generates basic IK/FK control rigs at export time (with an embedded Blender Rig UI panel and a UE5 Control Rig asset).
  > **Note:** These rigs are generated procedurally at runtime as a quick starting point for posing and previews. They work out of the box, but they are **not** studio-grade and do not replace manually rigging, refining constraints, and building custom controls by hand.

## Extra Features

- **General Asset Browser:** Browse and export weapons, wildlife, foliage, props, and environment assets using Guerrilla's original developer folder layout.
- **Local Web Studio & Shader Viewer:** Interactive web UI (`http://127.0.0.1:8420`) for exporting machines/characters/assets, inspecting packed textures & DXIL shaders, and previewing audio.
- **Audio Extractor (Music, SFX & Voicelines):** Native in-process Sony ATRAC9/PCM decoding to `wav`, `flac`, `mp3`, `ogg`, or raw `at9`, including multi-stem song mixdowns and dialogue subtitle CSVs.
- **Built-In Updater:** Opt-in GitHub updates via `hfw-toolkit update --apply`, `Launch_HFW_Studio.bat --update`, or the Web Studio update banner.

---

## Requirements

- **OS:** Windows 10/11 (64-bit)
- **Game:** A legally purchased PC installation of **Horizon Forbidden West Complete Edition**
- **Python:** Python **3.11 – 3.15 (64-bit)** (uses 100% prebuilt binary wheels — **no Microsoft C++ Build Tools required**)
- **Optional:**
  - **Blender 4.2+ / 5.x** (required for `.blend` / `.fbx` builds and the Blender add-on)
  - **`dxcompiler.dll`** in `bin/` (optional, for DXIL shader disassembly — see [`bin/README.md`](bin/README.md))

---

## Setup & Quick Start (Windows)

### Option A: Double-Click Launchers (Recommended)
1. Clone or download this repository.
2. Double-click **`Setup_And_Doctor.bat`** once. It finds your 64-bit Python 3.11–3.15 installation, creates a private `.venv` folder inside this directory, installs all dependencies, locates your HFW & Blender paths, builds the asset index, and installs the Blender add-on.
3. Double-click **`Launch_HFW_Studio.bat`** to start the Web Studio at `http://127.0.0.1:8420`.

> **Python / `.venv` Note:** HFWToolkit runs inside its own private `.venv` folder so it doesn't clutter your system Python. Both `.bat` launchers automatically check `.venv` on startup and repair missing packages if anything is broken or the folder was moved. Pass `--repair` (e.g. `Setup_And_Doctor.bat --repair`) to rebuild `.venv` cleanly from scratch, or `--update` on `Launch_HFW_Studio.bat` to pull the latest changes first.

### Option B: Command Line (`hfw-toolkit`)

```powershell
git clone https://github.com/JP111555/HFWToolkit.git
cd HFWToolkit
python -m venv .venv
.\.venv\Scripts\activate
pip install --prefer-binary -e .

# Verify installation & auto-configure HFW + Blender paths (or pass --game-dir explicitly)
hfw-toolkit setup
hfw-toolkit doctor

# Launch the Web Studio
hfw-toolkit web
```

---

## Common CLI Commands

```powershell
# Machines (Blender & UE5)
hfw-toolkit machines
hfw-toolkit export-blend --machine Slaughterspine
hfw-toolkit export-blend --machine Horus
hfw-toolkit export-ue5 --machine Clawstrider --animations all --combine-anims-fbx --strip-root-motion

# Animations
hfw-toolkit animations list --machine Clawstrider --category combat
hfw-toolkit animations export-pack --machine Clawstrider --animations all --strip-root-motion

# Characters & Outfits
hfw-toolkit characters outfits --char aloy
hfw-toolkit characters export-blend --prompt "Aloy Carja Blazon no headgear"
hfw-toolkit characters export-ue5 --prompt "Seyka" --animations category:movement --combine-anims-fbx --strip-root-motion

# General Assets
hfw-toolkit assets tree models/weapons
hfw-toolkit assets export-blend --asset DLC/models/weapons/Bow_Heavy_Quen_SE

# Audio (Music, SFX, Voicelines)
hfw-toolkit audio stats
hfw-toolkit audio extract --category music --no-stems --format mp3 --out exports/Audio/Music
hfw-toolkit audio extract --category sfx --query slaughterspine --format wav --out exports/Audio/SlaughterspineSFX
hfw-toolkit audio extract --category voicelines --query MQ18 --speaker Aloy --lang en --format wav --out exports/Audio/Aloy_MQ18

# Updates
hfw-toolkit update --check
hfw-toolkit update --apply
```

---

## Running Tests

```powershell
pip install -e ".[dev]"
pytest -v
```
*(Integration tests require a local Horizon Forbidden West PC installation; Blender tests require Blender 4.2+/5.x.)*

---

## Disclaimer

This repository contains **source code only** — no copyrighted game files, textures, meshes, shaders, or audio from *Horizon Forbidden West* are included. All *Horizon Forbidden West* assets and the Decima Engine belong to **Guerrilla Games** and **Sony Interactive Entertainment**. This tool reads your local game installation strictly in read-only mode.
