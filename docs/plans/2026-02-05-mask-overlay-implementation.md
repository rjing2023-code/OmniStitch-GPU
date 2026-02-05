# Mask Overlay Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Decouple NPY and detection boxes from the render flow and implement an independent per-camera mask overlay system with color and opacity controls.

**Architecture:** Keep high/low quality control unchanged, add a separate mask overlay map that only affects display/saved stitched output. Remove NPY-driven logic and box rendering. Add UI for mask controls, color chooser, and opacity slider.

**Tech Stack:** Python, Tkinter, OpenCV, NumPy, PyTorch

### Task 1: Remove NPY influence and detection boxes

**Files:**
- Modify: `single_frame_tool.py`

**Step 1: Disable external NPY config**
Set `ENABLE_EXTERNAL_QUALITY_CONFIG = False` and/or remove calls to `load_external_quality_config` and usages of `quality_map` in render decisions.

**Step 2: Remove detection box drawing**
Ensure `draw_detection_boxes` is unused and detection boxes are not computed or drawn.

**Step 3: Run syntax check**
Run: `python -m py_compile single_frame_tool.py`
Expected: no errors.

**Step 4: Commit**
```
git add single_frame_tool.py
git commit -m "refactor: remove npy and detection boxes"
```

### Task 2: Add mask overlay state + UI

**Files:**
- Modify: `single_frame_tool.py`

**Step 1: Add state variables**
Add in `StitcherApp.__init__`:
- `self.manual_mask_map = {}`
- `self.mask_color = (0, 0, 255)`
- `self.mask_alpha_var = tk.DoubleVar(value=0.3)`
- `self.mask_enabled_var = tk.BooleanVar(value=True)`

**Step 2: Add "Mask Settings" button**
Add a button to open a new mask settings window.

**Step 3: Implement `open_mask_settings()`**
Window contains:
- 5x5 grid buttons to toggle per-camera mask ON/OFF
- Color picker (`tkinter.colorchooser.askcolor`) to set `mask_color`
- Opacity slider (0–100) bound to `mask_alpha_var`

**Step 4: Add "Show Mask" checkbox**
Place in main UI panel, independent of low-res settings.

**Step 5: Run syntax check**
Run: `python -m py_compile single_frame_tool.py`
Expected: no errors.

**Step 6: Commit**
```
git add single_frame_tool.py
git commit -m "feat: add mask overlay UI"
```

### Task 3: Integrate mask overlay into render pipeline

**Files:**
- Modify: `single_frame_tool.py`

**Step 1: Add mask parameters to `process_frame`**
Add: `manual_mask_map`, `mask_color`, `mask_alpha`, `mask_enabled`.

**Step 2: Compute `mask_accum`**
Initialize a mask accumulation tensor and add weight for each camera with mask enabled.

**Step 3: Apply overlay**
After stitched result, apply overlay:
```
alpha = mask_alpha * clip(mask_accum, 0, 1)
res = res * (1 - alpha) + mask_color * alpha
```

**Step 4: Wire through `render_frame` and UI**
Pass `manual_mask_map`, `mask_color`, `mask_alpha_var.get()/100.0`, and `mask_enabled_var` from `StitcherApp`.

**Step 5: Run syntax check**
Run: `python -m py_compile single_frame_tool.py`
Expected: no errors.

**Step 6: Commit**
```
git add single_frame_tool.py
git commit -m "feat: apply mask overlay in rendering"
```

### Task 4: Preserve transparent save behavior with mask overlay

**Files:**
- Modify: `single_frame_tool.py`

**Step 1: Ensure mask overlay is applied before background handling**
Mask overlay should be applied on the stitched BGR image before transparency/background conversion.

**Step 2: Verify save flows**
Quick-save and stitched-only save should still respect transparency logic while including mask overlay.

**Step 3: Run syntax check**
Run: `python -m py_compile single_frame_tool.py`
Expected: no errors.

**Step 4: Commit**
```
git add single_frame_tool.py
git commit -m "feat: mask overlay with transparent save"
```

---

**Execution Options**
Plan complete and saved to `docs/plans/2026-02-05-mask-overlay-implementation.md`. Two execution options:

1. Subagent-Driven (this session) — I dispatch a fresh subagent per task, review between tasks.
2. Parallel Session (separate) — Open a new session with `superpowers:executing-plans` and batch execution.

Which approach do you want?
