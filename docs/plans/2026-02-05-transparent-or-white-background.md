# Transparent-or-White Background Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** When displaying and saving the stitched image, replace areas outside the stitched region with either transparent or white, configurable by the user.

**Architecture:** Compute a stitched-region mask from the blend denominator, then apply a background policy (white fill or alpha channel). Expose a UI option for background mode, and ensure saving uses the correct format (PNG for transparency; JPG falls back to white).

**Tech Stack:** Python, OpenCV, NumPy, Tkinter, PyTorch (optional GPU path)

### Task 1: Add a background mode option to the UI

**Files:**
- Modify: `single_frame_tool.py`

**Step 1: Define background options**
Add a `self.bg_mode_var` with options `white` and `transparent` (and optionally `auto`) near other UI vars.

**Step 2: Add a UI control**
Add a `ttk.Combobox` or radio buttons under the projection mode or mask options:
- Label: `Background Mode`
- Options: `white`, `transparent`
- Default: `white`

**Step 3: Wire the option into render/save paths**
Pass `background_mode=self.bg_mode_var.get()` into render and save methods.

**Step 4: Manual verification**
Run the app, confirm the control appears and selection changes are preserved.

### Task 2: Compute stitched-region mask and apply background

**Files:**
- Modify: `single_frame_tool.py`

**Step 1: Add an apply-background helper**
Create a helper (inside `GpuStitcher` or module-level) that takes:
- `canvas_bgr` (uint8)
- `denominator` (float) or boolean mask
- `mode` (`white` or `transparent`)
Returns:
- For `white`: BGR image with outside region set to white
- For `transparent`: BGRA image with alpha 0 outside, 255 inside

**Step 2: Compute mask**
In `GpuStitcher.process_frame`, before converting to uint8, compute:
- `mask = (denominator > 1e-6)`
Keep it as a CPU numpy boolean mask for post-processing.

**Step 3: Apply background**
After generating `res_np`, apply the helper:
- If `mode == white`: fill outside region to white
- If `mode == transparent`: create BGRA output

**Step 4: Return both BGR and (optionally) BGRA**
Adjust return values so display path uses BGR (white fallback), and save path can use BGRA if transparent.

### Task 3: Display logic (transparent fallback to white)

**Files:**
- Modify: `single_frame_tool.py`

**Step 1: Render path uses white background for display**
If mode is transparent, create a white-display copy for Tkinter preview (Tk does not support alpha reliably).

**Step 2: Confirm preview**
Render a frame and confirm background is white in the preview.

### Task 4: Save logic for transparency

**Files:**
- Modify: `single_frame_tool.py`

**Step 1: Quick save (stitched-only)**
When mode is `transparent`, save PNG with alpha (BGRA). If output extension is JPG, convert to white BGR.

**Step 2: Quick save (full set)**
Use the same background policy for the stitched image. Warps/raw frames remain unchanged.

**Step 3: Manual verification**
- Save with background set to `transparent`
- Confirm PNG has alpha (outside region transparent)
- Save with background `white` and verify background is white

### Task 5: Minimal tests (optional but recommended)

**Files:**
- Create: `tests/test_background_mask.py`

**Step 1: Write a small unit test**
Test that `apply_background`:
- Sets outside region to white for `white`
- Sets alpha to 0 outside for `transparent`

**Step 2: Run tests**
Run: `pytest -q`
Expected: PASS

### Task 6: Update help text / labels

**Files:**
- Modify: `single_frame_tool.py`

**Step 1: Update status messages**
When saving, include background mode in the status line.

**Step 2: Manual verification**
Trigger each save mode and confirm the status message is accurate.

---

**Execution Options**
Plan complete and saved to `docs/plans/2026-02-05-transparent-or-white-background.md`. Two execution options:

1. Subagent-Driven (this session) — I dispatch a fresh subagent per task, review between tasks.
2. Parallel Session (separate) — Open a new session with `superpowers:executing-plans` and batch execution.

Which approach do you want?
