"""
styless.py — style Preset Definitions
--------------------------------------
All style presets are defined here as a single data structure.
To add a new style, just append an entry to styles_PRESETS.

Each entry:
    {
        "label":    button label shown in UI (with emoji),
        "path":     path to the style image file,
        "category": grouping label shown as section header,
    }

Folder structure:
    images/style/indian/    — Indian art styless
    images/style/western/   — Western art styless

Ordering: strongest / most visually distinctive styless are listed first
within each category. This is the order buttons appear in the UI.

To add a new style: append an entry below. No other file needs changing.
"""

STYLE_PRESETS = [

    # ── Indian (all strong, kept as-is) ──────────────────────────────────────
    {
        "label":    "🪷 Shakuntala",
        "path":     "images/style/indian/indian_1_shakuntala.jpg",
        "category": "🇮🇳 Indian",
    },
    {
        "label":    "👁️ Bani Thani",
        "path":     "images/style/indian/indian_2_bani_thani.jpg",
        "category": "🇮🇳 Indian",
    },
    {
        "label":    "🌺 Madhubani",
        "path":     "images/style/indian/indian_3_madhubani_mahavidyas.jpg",
        "category": "🇮🇳 Indian",
    },
    {
        "label":    "🎭 Pattichitra",
        "path":     "images/style/indian/indian_4_pattichitra.jpg",
        "category": "🇮🇳 Indian",
    },
    {
        "label":    "🦚 Kalamkari",
        "path":     "images/style/indian/indian_5_kalamkari.jpg",
        "category": "🇮🇳 Indian",
    },

    # ── Western — Tier 1: Most distinctive, best demo results ─────────────────
    {
        "label":    "🌟 Van Gogh",
        "path":     "images/style/western/van_gogh.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "😱 The Scream",
        "path":     "images/style/western/the_scream.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "🔵 Composition VII",
        "path":     "images/style/western/composition_vii.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "🧩 Mondrian",
        "path":     "images/style/western/mondrian.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "🎨 La Muse",
        "path":     "images/style/western/la_muse.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "🎨 Golden Muse",
        "path":     "images/style/western/golden_muse.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "💧 Antimonocromatismo",
        "path":     "images/style/western/antimonocromatismo.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "🏛️ Trial",
        "path":     "images/style/western/trial.jpg",
        "category": "🌍 Western",
    },

    # ── Western — Tier 2: Strong, slightly less visually distinctive ──────────
    {
        "label":    "🌸 Monet",
        "path":     "images/style/western/monet.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "✝️ Last Supper",
        "path":     "images/style/western/last_supper.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "👩 Mona Lisa",
        "path":     "images/style/western/mona_lisa.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "🪞 Picasso Portrait",
        "path":     "images/style/western/picasso_self_portrait.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "👒 Woman w/ Hat",
        "path":     "images/style/western/woman_with_hat_matisse.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "🖌️ Brushstrokes",
        "path":     "images/style/western/brushstrokes.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "🌀 Flower of Life",
        "path":     "images/style/western/flower_of_life.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "🔺 Contrast of Forms",
        "path":     "images/style/western/contrast_of_forms.jpg",
        "category": "🌍 Western",
    },

    # ── Western — Tier 3: Valid but more subdued results ──────────────────────
    {
        "label":    "🏞️ Reservoir at Poitiers",
        "path":     "images/style/western/the_resevoir_at_poitiers.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "✍️ Woman in Peasant Dress",
        "path":     "images/style/western/woman_in_peasant_dress.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "🌆 Asheville",
        "path":     "images/style/western/asheville.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "🏙️ Scene de Rue",
        "path":     "images/style/western/scene_de_rue.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "⚫ En Campo Gris",
        "path":     "images/style/western/en_campo_gris.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "🔲 Goeritz",
        "path":     "images/style/western/goeritz.jpg",
        "category": "🌍 Western",
    },
    {
        "label":    "👣 Impronte d'Artista",
        "path":     "images/style/western/impronte_d_artista.jpg",
        "category": "🌍 Western",
    },

    # ── Add new styless below ──────────────────────────────────────────────────
    # {
    #     "label":    "🖼️ My New style",
    #     "path":     "images/style/western/my_new_styles.jpg",
    #     "category": "🌍 Western",
    # },
]
