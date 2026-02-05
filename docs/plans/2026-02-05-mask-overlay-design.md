# Mask Overlay Decoupling Design

**Goal:** Decouple camera quality control (high/low) from an independent mask overlay system, remove NPY-driven behavior and detection boxes, and allow users to choose mask color and opacity while preserving all other rendering logic and transparent-save behavior.

**Context:** `single_frame_tool.py` currently couples low-res status with detection data from NPY and box drawing. The user wants manual control: one setting for high/low per camera, another setting for mask overlay per camera, with adjustable mask color and opacity. Mask overlay is visual only and must not affect actual blending. NPY logic must be removed from both decisions and drawing.

## Architecture

- **Quality Control (unchanged):** Manual high/low selection remains as-is and continues to affect downsampling only.
- **Mask Overlay (new, independent):** A separate per-camera on/off mask overlay map with global color and opacity. The overlay is applied after blending as a display layer; it does not alter the stitched result or weight maps.
- **No NPY involvement:** Disable external quality config and remove detection box drawing. No dependency on NPY for high/low or mask logic.

## UI/UX

- Add a **Mask Settings** window with:
  - 5x5 grid of toggle buttons (per camera) controlling mask overlay ON/OFF.
  - **Color chooser** for mask overlay color (global, applies to all masked cameras).
  - **Opacity slider** (0–100%), mapped to `mask_alpha` (0.0–1.0).
- Add a **“Show Mask”** checkbox in the main panel to enable/disable overlay globally.
- Existing camera settings window continues to manage high/low only.

## Data Flow

1. User selects high/low per camera → stored in `manual_lowres_mask` (existing).
2. User selects mask per camera → stored in `manual_mask_map` (new).
3. During rendering, compute mask accumulation based on `manual_mask_map`.
4. Apply mask overlay to the already-blended stitched image, using `mask_color` and `mask_alpha`.
5. Transparent background save flow remains intact.

## Implementation Steps (single file)

### 1) Remove NPY influence
- Set `ENABLE_EXTERNAL_QUALITY_CONFIG = False` (or remove usage entirely).
- Remove detection box drawing paths.

### 2) Add mask state + UI
- In `StitcherApp.__init__`:
  - `self.manual_mask_map = {}`
  - `self.mask_color = (0, 0, 255)` (BGR default red)
  - `self.mask_alpha_var = tk.DoubleVar(value=0.3)`
  - `self.mask_enabled_var = tk.BooleanVar(value=True)`
- Add **Mask Settings** button in main panel.
- Implement `open_mask_settings()`:
  - 25 buttons toggle mask ON/OFF per camera.
  - Color chooser using `tkinter.colorchooser.askcolor`.
  - Slider from 0–100 that updates `mask_alpha_var`.

### 3) Overlay pipeline
- In `GpuStitcher.process_frame`:
  - Add arguments: `manual_mask_map`, `mask_color`, `mask_alpha`, `mask_enabled`.
  - Create `mask_accum` initialized to zeros.
  - For each camera: if `manual_mask_map[(r,c)] is True` and `mask_enabled` is True, accumulate into `mask_accum` using that camera’s stitched weights.
  - After blending, compute overlay: 
    - `alpha = mask_alpha * clip(mask_accum, 0, 1)`
    - `res = res * (1-alpha) + mask_color * alpha`
  - Ensure overlay is applied to both preview and save output, without affecting blending weights.

### 4) Integrate into render/save flow
- Pass `mask_*` parameters from `render_frame` into `process_frame`.
- Keep transparent background save logic unchanged.

## Edge Cases
- If no mask is enabled, `mask_accum` stays zero and overlay has no effect.
- If user disables “Show Mask”, overlay is skipped without clearing per-camera settings.

## Testing (manual)
- Toggle masks for a few cameras; verify only those regions show overlay.
- Change color and opacity; verify effect immediately after render.
- Confirm high/low selection still works independently of mask.
- Confirm no detection boxes or NPY-driven behavior.

## Files
- Modify: `single_frame_tool.py`

