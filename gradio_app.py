"""
gradio_app.py — Gradio UI for AdaIN + MicroAST Style Transfer
---------------------------------------------------------------
Imports AdaINStyleTransfer from adain.py, MicroASTStyleTransfer from microast.py,
and style presets from styles.py. No model code lives here — this file is purely UI.

Tabs:
    1. Static Image  — upload content + style, get stylized output
                       (backend selector: AdaIN ↔ MicroAST)
    2. Live Webcam   — real-time style transfer on webcam feed
                       (backend selector, defaults to MicroAST for speed)
    3. Region-Based  — user selects regions via SAM2 clicks, each gets its own style
                       (backend selector, applies to all regions)

Each tab has its own backend radio, so you can A/B compare in real time without
restarting. Both models expose the same public API (`transfer`,
`transfer_masked`), so the UI dispatches via a shared `get_model(name)` helper.

Run:
    python main.py
"""

import gradio as gr
from PIL import Image
import os

from adain    import AdaINStyleTransfer
from microast import MicroASTStyleTransfer
from styles   import STYLE_PRESETS

# ─────────────────────────────────────────────────────────────────────────────
# MODEL PATHS
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))

# AdaIN checkpoints (existing)
ADAIN_DECODER_PATH = os.path.join(SCRIPT_DIR, "models/decoder.pth")
ADAIN_VGG_PATH     = os.path.join(SCRIPT_DIR, "models/vgg_normalised.pth")

# MicroAST checkpoints (4 small files, ship in the official repo under models/)
MICROAST_DIR                  = os.path.join(SCRIPT_DIR, "models/microast")
MICROAST_CONTENT_ENCODER_PATH = os.path.join(MICROAST_DIR, "content_encoder_iter_160000.pth.tar")
MICROAST_STYLE_ENCODER_PATH   = os.path.join(MICROAST_DIR, "style_encoder_iter_160000.pth.tar")
MICROAST_MODULATOR_PATH       = os.path.join(MICROAST_DIR, "modulator_iter_160000.pth.tar")
MICROAST_DECODER_PATH         = os.path.join(MICROAST_DIR, "decoder_iter_160000.pth.tar")

# SAM2 paths
SAM2_CHECKPOINT = os.path.join(SCRIPT_DIR, "models/sam2/sam2.1_hiera_small.pt")
SAM2_CONFIG     = "configs/sam2.1/sam2.1_hiera_s.yaml"   # relative to sam2 package


# ─────────────────────────────────────────────────────────────────────────────
# MODELS — load both backends once at startup, share across all tabs.
# If a backend's checkpoints are missing, it's skipped and the UI falls back
# gracefully to whichever backend(s) are available.
# ─────────────────────────────────────────────────────────────────────────────
MODELS = {}

# AdaIN
try:
    MODELS["AdaIN"] = AdaINStyleTransfer(
        decoder_path = ADAIN_DECODER_PATH,
        vgg_path     = ADAIN_VGG_PATH,
    )
    print("[App] AdaIN backend ready.")
except Exception as e:
    print(f"[App] AdaIN load failed: {e}")

# MicroAST
_microast_files_exist = all(os.path.exists(p) for p in [
    MICROAST_CONTENT_ENCODER_PATH, MICROAST_STYLE_ENCODER_PATH,
    MICROAST_MODULATOR_PATH,       MICROAST_DECODER_PATH,
])
if _microast_files_exist:
    try:
        MODELS["MicroAST"] = MicroASTStyleTransfer(
            content_encoder_path = MICROAST_CONTENT_ENCODER_PATH,
            style_encoder_path   = MICROAST_STYLE_ENCODER_PATH,
            modulator_path       = MICROAST_MODULATOR_PATH,
            decoder_path         = MICROAST_DECODER_PATH,
        )
        print("[App] MicroAST backend ready.")
    except Exception as e:
        print(f"[App] MicroAST load failed: {e}")
else:
    print(f"[App] MicroAST checkpoints not found in {MICROAST_DIR} — see SETUP.md.")

if not MODELS:
    raise RuntimeError(
        "No style-transfer backends loaded. Download checkpoints per SETUP.md."
    )

# Available backend names (for Radio choices) — order matters; first is default.
BACKENDS     = list(MODELS.keys())
DEFAULT_BACKEND         = "MicroAST" if "MicroAST" in BACKENDS else BACKENDS[0]
DEFAULT_WEBCAM_BACKEND  = "MicroAST" if "MicroAST" in BACKENDS else BACKENDS[0]
DEFAULT_STATIC_BACKEND  = "AdaIN"    if "AdaIN"    in BACKENDS else BACKENDS[0]


def get_model(backend_name: str):
    """Look up the active backend by name, falling back gracefully if missing."""
    return MODELS.get(backend_name) or MODELS[BACKENDS[0]]


# ─────────────────────────────────────────────────────────────────────────────
# SAM2 — unchanged from previous version
# ─────────────────────────────────────────────────────────────────────────────
from sam2_helper import SAM2_AVAILABLE, SAM2RegionSelector
from sam2_helper import composite_regions, mask_to_rgba_overlay, feather_mask

sam2_selector = None

if SAM2_AVAILABLE and os.path.exists(SAM2_CHECKPOINT):
    try:
        sam2_selector = SAM2RegionSelector(SAM2_CHECKPOINT, SAM2_CONFIG)
        print("[App] SAM2 image selector loaded.")
    except Exception as e:
        print(f"[App] SAM2 load failed: {e}")
elif SAM2_AVAILABLE:
    print(f"[App] SAM2 installed but checkpoint not found at: {SAM2_CHECKPOINT}")


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE CALLBACKS — Tabs 1 & 2
# Each callback now takes a `backend` string and dispatches to the right model.
# ─────────────────────────────────────────────────────────────────────────────

def run_transfer(content_pil, style_pil, alpha, size, backend):
    """Tab 1 — static image style transfer."""
    model = get_model(backend)
    return model.transfer(content_pil, style_pil, alpha=alpha, size=int(size))


def run_transfer_stream(frame_pil, style_pil, alpha, size, backend, enabled, mirror):
    """
    Tab 2 — called on every webcam frame Gradio delivers.

    Frame-rate is controlled at the component level via `stream_every` (set to
    1/15 in build_tab_webcam — a compromise good across the full resolution
    range from 128 px to 1080 p on both backends). No in-callback throttling.

    - `enabled` gates whether we run style transfer. When False we pass the
      (optionally mirrored) frame through, so the camera preview keeps updating
      but no expensive inference runs.
    - `mirror` horizontally flips the frame so the webcam looks natural.
    """
    if frame_pil is None:
        return None

    if mirror:
        frame_pil = frame_pil.transpose(Image.FLIP_LEFT_RIGHT)

    if not enabled or style_pil is None:
        return frame_pil

    model = get_model(backend)
    return model.transfer(frame_pil, style_pil, alpha=alpha, size=int(size))


# ─────────────────────────────────────────────────────────────────────────────
# BACKEND SELECTOR — a small reusable Radio component builder.
# ─────────────────────────────────────────────────────────────────────────────

def make_backend_selector(default: str, label: str = "🧠 Model Backend") -> gr.Radio:
    """
    Radio widget for picking AdaIN vs MicroAST. If only one backend is loaded,
    the Radio is still shown but with that single option.
    """
    return gr.Radio(
        choices     = BACKENDS,
        value       = default if default in BACKENDS else BACKENDS[0],
        label       = label,
        info        = "AdaIN = original pipeline (VGG-19 encoder). "
                      "MicroAST = faster, lighter model — use for webcam.",
        interactive = len(BACKENDS) > 1,
    )


# ─────────────────────────────────────────────────────────────────────────────
# PRESET BUTTONS BUILDER (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def make_preset_buttons(style_target: gr.Image):
    gr.Markdown("**Quick Style Presets:**")

    grouped = {}
    for preset in STYLE_PRESETS:
        grouped.setdefault(preset["category"], []).append(preset)

    with gr.Row():
        for category, presets in grouped.items():
            with gr.Column():
                gr.Markdown(f"**{category}**")
                for i in range(0, len(presets), 2):
                    pair = presets[i : i + 2]
                    with gr.Row():
                        for preset in pair:
                            btn  = gr.Button(preset["label"])
                            path = preset["path"]
                            btn.click(
                                fn      = lambda p=path: Image.open(os.path.join(SCRIPT_DIR, p)),
                                outputs = style_target,
                            )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Static Image Style Transfer
# ─────────────────────────────────────────────────────────────────────────────

def build_tab_static():
    with gr.Tab("🖼️ Static Image"):
        gr.Markdown(
            "Upload a **content image** and a **style image** (or pick a preset below). "
            "Adjust alpha and resolution, then click **Stylize**. "
            "Use the backend selector below to compare AdaIN and MicroAST results."
        )

        backend_radio = make_backend_selector(DEFAULT_STATIC_BACKEND)

        with gr.Row():
            content_input = gr.Image(type="pil", label="Content Image",   sources=["upload"], height=480)
            style_input   = gr.Image(type="pil", label="Style Image",     sources=["upload"], height=480)
            output_img    = gr.Image(type="pil", label="Stylized Output",                     height=480)

        with gr.Row():
            alpha_slider = gr.Slider(minimum=0.0, maximum=1.0, value=1.0, step=0.05,
                                     label="Alpha — Style Strength  (0 = content only, 1 = full style)")
            size_slider  = gr.Slider(minimum=128, maximum=512, value=256, step=10,
                                     label="Resolution  (lower = faster)")

        stylize_btn = gr.Button("Stylize", variant="primary")
        make_preset_buttons(style_input)

        inputs = [content_input, style_input, alpha_slider, size_slider, backend_radio]
        stylize_btn.click  (fn=run_transfer, inputs=inputs, outputs=output_img)
        alpha_slider.release(fn=run_transfer, inputs=inputs, outputs=output_img)
        backend_radio.change(fn=run_transfer, inputs=inputs, outputs=output_img)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Live Webcam Style Transfer
# ─────────────────────────────────────────────────────────────────────────────

def build_tab_webcam():
    with gr.Tab("📹 Live Webcam"):
        gr.Markdown(
            "### How to use this tab\n"
            "1. Pick a **style preset** (or upload your own) on the right.\n"
            "2. Click **▶️ Start Webcam** below to show the webcam panel, then "
            "click the built-in **Record** button (red circle inside the panel) "
            "so your browser starts capturing. _(Browsers don't allow auto-start — "
            "the record-button click is the required user gesture.)_\n"
            "3. The stylized output appears in its own wide panel below so you can "
            "compare AdaIN vs MicroAST at high resolutions (switch the backend "
            "radio and watch the frame-rate drop vs stay steady).\n"
            "4. Click **⏹️ Stop Webcam** to release the camera — the panel hides, "
            "the browser drops the `MediaStream`, and the OS camera indicator "
            "(green light) turns off.\n"
            "\n"
            "**MicroAST is strongly recommended for this tab** — AdaIN's VGG-19 "
            "encoder is the dominant bottleneck at 720p+ and will drop you to 1–2 "
            "FPS at 1080p, while MicroAST stays interactive."
        )

        backend_radio = make_backend_selector(DEFAULT_WEBCAM_BACKEND)

        # ── Row 0: Start / Stop buttons ──────────────────────────────────────
        # There is no official Gradio API for closing a webcam programmatically
        # (tracked in facebookresearch-unrelated issues #1492 and #3642 on
        # gradio-app/gradio). Toggling the Image component's visibility is the
        # workaround: when visible=False, Gradio removes the <video> element
        # from the DOM, which causes the browser to garbage-collect the
        # MediaStream's tracks. The webcam's OS-level "active" light then
        # turns off, which is what users actually want when clicking "stop".
        #
        # Stop also clears the stylized-output panel since a stale frame from
        # just before the stop would otherwise sit there looking like the
        # camera is still running.
        with gr.Row():
            start_btn = gr.Button("▶️ Start Webcam", variant="primary")
            stop_btn  = gr.Button("⏹️ Stop Webcam",  variant="stop")

        # ── Row 1: webcam capture + style reference ──────────────────────────
        # Starts hidden so the user has to press Start to surface it — this
        # prevents the browser from prompting for camera permission as soon as
        # the tab loads (if we did visible=True here with sources=["webcam"],
        # some browsers pre-flight the permission dialog on page load, which
        # is rude for a page the user may not even intend to use the camera on).
        with gr.Row():
            webcam_input = gr.Image(
                type    = "pil",
                label   = "📷 Webcam Feed  (click record button inside this panel)",
                sources = ["webcam"],
                streaming = True,
                height    = 480,
                visible   = False,
                webcam_options = gr.WebcamOptions(
                    mirror      = False,
                    constraints = {
                        "width":     {"ideal": 1920},
                        "height":    {"ideal": 1080},
                        "frameRate": {"ideal": 30},
                    },
                ),
            )
            live_style_input = gr.Image(
                type="pil", label="Style Image", sources=["upload"], height=480,
            )

        # ── Row 2: stylized output gets its own wide row for 1080p preview ──
        with gr.Row():
            live_output = gr.Image(
                type        = "pil",
                label       = "🎨 Stylized Output  (wide preview — up to 1080p)",
                interactive = False,
                height      = 720,
            )

        # ── Row 3: toggles ───────────────────────────────────────────────────
        with gr.Row():
            styling_toggle = gr.Checkbox(value=True, label="🎬 Styling enabled")
            mirror_toggle  = gr.Checkbox(value=True, label="🪞 Mirror camera (flip horizontally)")

        # ── Row 4: sliders (FPS is fixed at 15 in the stream event below) ──
        with gr.Row():
            live_alpha = gr.Slider(
                minimum = 0.0, maximum = 1.0, value = 1.0, step = 0.05,
                label   = "Alpha — Style Strength",
            )
            live_size = gr.Slider(
                minimum = 128, maximum = 1080, value = 256, step = 10,
                label   = "Processing Resolution  "
                          "(256–384 fast on MicroAST/MPS; 720–1080 stresses both models)",
            )

        make_preset_buttons(live_style_input)

        # ── Start / Stop wiring ──────────────────────────────────────────────
        # Start: show the webcam component (user still has to click the
        # built-in Record button inside it — browser requirement).
        start_btn.click(
            fn      = lambda: gr.update(visible=True),
            outputs = webcam_input,
        )
        # Stop: hide the webcam component (releases the MediaStream) AND
        # clear the stylized output + the component's own cached frame so a
        # subsequent Start begins from a clean slate.
        stop_btn.click(
            fn      = lambda: (
                gr.update(visible=False, value=None),   # webcam_input
                gr.update(value=None),                  # live_output
            ),
            outputs = [webcam_input, live_output],
        )

        # ── Streaming event ──────────────────────────────────────────────────
        # stream_every = 1/15 — a single fixed target that works acceptably
        # across the whole resolution range (128-1080). The real delivered FPS
        # is min(15, 1/inference_time); on MicroAST at 256px you'll see 15
        # steady, on AdaIN at 1080p you'll see 1-2 (inference-bound).
        stream_evt = webcam_input.stream(
            fn             = run_transfer_stream,
            inputs         = [webcam_input, live_style_input, live_alpha, live_size,
                              backend_radio, styling_toggle, mirror_toggle],
            outputs        = live_output,
            stream_every   = 1 / 15,     # fixed 15 FPS target
            time_limit     = 60,         # seconds per session
            concurrency_limit = 1,       # drop frames rather than queue them
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Region-Based Style Transfer (SAM2)
# ─────────────────────────────────────────────────────────────────────────────

def _sam2_unavailable_tab(tab_name: str):
    """Shown in place of Tab 3 when SAM2 is not available."""
    with gr.Tab(tab_name):
        gr.Markdown(
            "### SAM2 Not Available\n"
            "Install SAM2 and download a checkpoint to enable this tab. "
            "See **SETUP.md** in the project root for full instructions.\n\n"
            "```bash\n"
            "pip install git+https://github.com/facebookresearch/sam2.git\n"
            "mkdir -p models/sam2\n"
            "wget -P models/sam2 https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt\n"
            "```\n\n"
            "Then restart the app."
        )


def _encode_image_for_sam2(content_pil):
    """Encode (or re-encode) the uploaded content image into SAM2's embedding."""
    if content_pil is None:
        return "Upload a content image to begin."
    if sam2_selector is None:
        return "SAM2 not loaded."
    sam2_selector.encode_image(content_pil)
    return "Image encoded. Click a region on it to select."


# Fixed palette for committed region overlays. Cycles if you add more than 6 regions.
_REGION_PALETTE = [
    (255,  80,   0),    # orange    (Region 1)
    ( 80, 200, 255),    # cyan-blue (Region 2)
    (140, 255,  80),    # green     (Region 3)
    (255,  80, 200),    # pink      (Region 4)
    (255, 220,  40),    # yellow    (Region 5)
    (180, 100, 255),    # purple    (Region 6)
]
_PENDING_COLOR = (255, 255, 255)   # white, obviously different from committed


def _build_region_preview(content_pil, committed_regions, pending_mask):
    """
    Render the region preview panel. Composites:
      - the raw content image as the base,
      - each committed region as a tinted overlay in its palette color,
      - the pending (just-clicked, not-yet-added) region in white on top,
        if provided.

    Pure function — no global state, safe to call from any callback.
    """
    if content_pil is None:
        return None

    preview = content_pil.convert("RGB").copy()

    # Committed regions, oldest first (so later overlays paint on top).
    for idx, region in enumerate(committed_regions or []):
        color       = _REGION_PALETTE[idx % len(_REGION_PALETTE)]
        mask_scaled = region["mask_pil"].convert("L").resize(preview.size, Image.NEAREST)
        overlay     = mask_to_rgba_overlay(mask_scaled, color=color, alpha=130)
        preview.paste(overlay, mask=overlay.split()[3])

    # Pending region on top — brighter so it stands out as "about to be added".
    if pending_mask is not None:
        mask_scaled = pending_mask.convert("L").resize(preview.size, Image.NEAREST)
        overlay     = mask_to_rgba_overlay(mask_scaled, color=_PENDING_COLOR, alpha=160)
        preview.paste(overlay, mask=overlay.split()[3])

    return preview


def _on_content_change(content_pil, regions_state):
    """
    Fires whenever the content Image component changes — including when the
    user drops in a new image AND when they clear it with the × button.

    - New image: auto-encode for SAM2, reset committed regions + pending mask,
      reset preview and output.
    - Cleared: reset everything, no encode.
    """
    # Image cleared
    if content_pil is None:
        if sam2_selector:
            sam2_selector.reset()
        return (
            [],                                      # regions_state
            None,                                    # current_mask (pending)
            None,                                    # mask_preview
            None,                                    # output_img
            "Upload a content image to begin.",      # status
        )

    # New image — encode and start fresh
    status = _encode_image_for_sam2(content_pil)
    return (
        [],                                          # regions_state (fresh image, fresh regions)
        None,                                        # current_mask
        _build_region_preview(content_pil, [], None),   # mask_preview (just the content)
        None,                                        # output_img (clear previous result)
        status,
    )


def _click_region(content_pil, evt: gr.SelectData, regions_state):
    """Run SAM2 on the clicked point and return a preview showing all regions + pending."""
    if content_pil is None:
        return None, None, "Upload a content image first."
    if sam2_selector is None or not sam2_selector.is_ready:
        # Defensive: if somehow the image is loaded but SAM2 wasn't encoded
        # (e.g. SAM2 reset mid-session), re-encode now.
        if sam2_selector is not None:
            sam2_selector.encode_image(content_pil)
        else:
            return content_pil, None, "SAM2 not loaded."

    x, y     = evt.index[0], evt.index[1]
    mask_pil = sam2_selector.predict_mask(x, y)
    if mask_pil is None:
        preview = _build_region_preview(content_pil, regions_state, None)
        return preview, None, "SAM2 prediction failed. Try clicking a more distinct region."

    preview = _build_region_preview(content_pil, regions_state, mask_pil)
    n_committed = len(regions_state or [])
    return (
        preview,
        mask_pil,
        f"Region selected at ({x}, {y}). Pick a style and click **Add Region** "
        f"({n_committed} region(s) already added).",
    )


def _add_region(content_pil, mask_pil, style_pil, regions_state):
    """Commit the pending mask + chosen style to the list. Preview now shows it as a committed region."""
    if mask_pil is None:
        return regions_state, None, gr.update(), "Click a region on the image first."
    if style_pil is None:
        return regions_state, mask_pil, gr.update(), "Choose a style for this region first."

    regions = list(regions_state or [])
    idx     = len(regions) + 1
    regions.append({
        "mask_pil":  mask_pil,
        "style_pil": style_pil,
        "label":     f"Region {idx}",
    })

    # Rebuild preview with the new region committed, no pending overlay.
    preview = _build_region_preview(content_pil, regions, None)
    return (
        regions,
        None,                 # clear pending mask — user must click again for next region
        preview,
        f"✅ Region {idx} added. Total regions: {len(regions)}. Click another area to add more, "
        f"or click **Stylize All Regions** to render the result.",
    )


def _clear_regions(content_pil, regions_state):
    """
    Clear committed regions AND the stylized output, but KEEP the SAM2
    embedding alive so the user can click regions again without re-uploading
    or re-encoding. The embedding only gets reset when the content image
    itself changes (handled by `_on_content_change`).
    """
    preview = _build_region_preview(content_pil, [], None) if content_pil is not None else None
    return (
        [],             # regions_state
        None,           # current_mask
        preview,        # mask_preview (back to plain content image)
        None,           # output_img
        "🗑️ All regions cleared. You can click again to add new regions — no need to re-upload.",
    )


def _stylize_all_regions(content_pil, regions_state, alpha, size, backend):
    """
    Apply the chosen backend to each region using its mask, then composite.
    Same code path for AdaIN and MicroAST because both expose transfer_masked().
    """
    if content_pil is None:
        return None, "Upload a content image."

    regions = regions_state or []
    if not regions:
        return None, "Add at least one region first."

    model = get_model(backend)

    styled_pairs = []
    for region in regions:
        styled = model.transfer_masked(
            content_pil = content_pil,
            style_pil   = region["style_pil"],
            mask_pil    = region["mask_pil"],
            alpha       = alpha,
            size        = int(size),
        )
        styled_pairs.append((styled, region["mask_pil"]))

    result = composite_regions(content_pil, styled_pairs, feather_radius=4)
    return result, f"🎨 Stylized {len(regions)} region(s) using {backend}."


def build_tab_region():
    if not SAM2_AVAILABLE or sam2_selector is None:
        _sam2_unavailable_tab("✂️ Region-Based")
        return

    with gr.Tab("✂️ Region-Based"):
        regions_state   = gr.State([])
        current_mask    = gr.State(None)

        gr.Markdown(
            "### Region-Based Style Transfer\n"
            "1. Upload a content image — it's **auto-encoded** for SAM2 as soon as it arrives.\n"
            "2. **Click on a region** in the content image to select it (SAM2 segments it).\n"
            "3. Pick a **style** for that region and click **Add Region**.\n"
            "4. Repeat 2–3 for more regions — each added region persists in the preview in its own color.\n"
            "5. Pick a backend and click **Stylize All Regions** to render the composite.\n"
            "\n"
            "💡 _Clearing regions keeps the image loaded — you don't need to re-upload. "
            "Removing the image with × resets everything._"
        )

        backend_radio = make_backend_selector(DEFAULT_STATIC_BACKEND)
        status_box    = gr.Textbox(label="Status", interactive=False,
                                   value="Upload an image to begin.")

        # ── Row 1: Images ────────────────────────────────────────────────────
        with gr.Row():
            content_input = gr.Image(
                type="pil", label="📷 Content Image  (click inside to select a region)",
                sources=["upload"], height=480,
            )
            mask_preview  = gr.Image(
                type="pil", label="🎭 Region Preview  (white = pending, colors = added)",
                interactive=False, height=480,
            )
            output_img    = gr.Image(
                type="pil", label="🎨 Stylized Output",
                interactive=False, height=480,
            )

        # ── Row 2: Style + controls ──────────────────────────────────────────
        with gr.Row():
            region_style = gr.Image(
                type="pil", label="Style for this Region",
                sources=["upload"], height=240,
            )
            with gr.Column():
                alpha_slider = gr.Slider(minimum=0.0, maximum=1.0, value=1.0, step=0.05,
                                         label="Alpha — Style Strength")
                size_slider  = gr.Slider(minimum=128, maximum=512, value=256, step=10,
                                         label="Resolution")

        # ── Row 3: Action buttons ─────────────────────────────────────────────
        # Note: no "Encode Image" button — encoding happens automatically when
        # the user uploads an image (wired via content_input.change below).
        with gr.Row():
            add_btn       = gr.Button("➕ Add Region",           variant="primary")
            clear_btn     = gr.Button("🗑️ Clear All Regions",   variant="stop")
            stylize_btn   = gr.Button("🎨 Stylize All Regions", variant="primary")

        # ── Presets ───────────────────────────────────────────────────────────
        make_preset_buttons(region_style)

        # ── Wiring ────────────────────────────────────────────────────────────
        # 1. Auto-encode on image upload (or reset on clear)
        content_input.change(
            fn      = _on_content_change,
            inputs  = [content_input, regions_state],
            outputs = [regions_state, current_mask, mask_preview, output_img, status_box],
        )

        # 2. Click on the content image → SAM2 segments → preview updates
        content_input.select(
            fn      = _click_region,
            inputs  = [content_input, regions_state],
            outputs = [mask_preview, current_mask, status_box],
        )

        # 3. Add the pending mask+style as a committed region
        add_btn.click(
            fn      = _add_region,
            inputs  = [content_input, current_mask, region_style, regions_state],
            outputs = [regions_state, current_mask, mask_preview, status_box],
        )

        # 4. Clear committed regions (keeps image and SAM2 embedding)
        clear_btn.click(
            fn      = _clear_regions,
            inputs  = [content_input, regions_state],
            outputs = [regions_state, current_mask, mask_preview, output_img, status_box],
        )

        # 5. Stylize
        stylize_btn.click(
            fn      = _stylize_all_regions,
            inputs  = [content_input, regions_state, alpha_slider, size_slider, backend_radio],
            outputs = [output_img, status_box],
        )


# ─────────────────────────────────────────────────────────────────────────────
# APP BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_app() -> gr.Blocks:
    with gr.Blocks(title="Neural Style Transfer — AdaIN & MicroAST") as demo:
        gr.Markdown("# 🎨 Neural Style Transfer")
        gr.Markdown(
            "Arbitrary style transfer with two backends:\n"
            "- **AdaIN** — [Huang & Belongie, ICCV 2017](https://arxiv.org/abs/1703.06868) "
            "(VGG-19 encoder, higher quality but slower)\n"
            "- **MicroAST** — [Wang et al., AAAI 2023](https://arxiv.org/abs/2211.15313) "
            "(lightweight dual-encoder, ~15× smaller, 6–18× faster — recommended for webcam)"
        )
        backends_loaded = ", ".join(BACKENDS) or "none"
        gr.Markdown(f"_Backends loaded: **{backends_loaded}**_")

        with gr.Tabs():
            build_tab_static()
            build_tab_webcam()
            build_tab_region()

    return demo
