"""Tests for the LLM scene seed renderer and spec parsing."""

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image

from generators import MAX_SHAPES, extract_scene_json, render_scene

VALID_SPEC = {
    "bg": ["#0a0a2e", "#ff6600"],
    "shapes": [
        {"type": "circle", "cx": 256, "cy": 170, "r": 90, "color": "#ffd700", "glow": True},
        {"type": "rect", "x": 40, "y": 300, "w": 430, "h": 212, "color": "#1a1a4e"},
        {"type": "poly", "points": [[0, 512], [160, 260], [320, 512]], "color": "#2d1b69"},
    ],
}


def _decode(jpeg: bytes) -> Image.Image:
    return Image.open(io.BytesIO(jpeg))


def test_render_scene_returns_valid_jpeg():
    data = render_scene(VALID_SPEC)
    img = _decode(data)
    assert img.format == "JPEG"
    assert img.size == (512, 512)


def test_render_scene_scales_to_size():
    img = _decode(render_scene(VALID_SPEC, size=256))
    assert img.size == (256, 256)


def test_render_scene_tolerates_junk():
    junk = {
        "bg": ["nope"],
        "shapes": [
            {"type": "circle", "cx": "x", "cy": 1, "r": 2, "color": "#123456"},
            {"type": "rect", "color": "not-a-color"},
            {"type": "poly", "points": [[1, 2]], "color": "#abcdef"},
            {"type": "unknown"},
            "not-a-dict",
            {"type": "circle", "cx": 100, "cy": 100, "r": 50, "color": "#ff0000"},
        ],
    }
    img = _decode(render_scene(junk))
    assert img.size == (512, 512)


def test_render_scene_caps_shape_count():
    many = {
        "bg": ["#000000", "#ffffff"],
        "shapes": [
            {"type": "circle", "cx": i * 10, "cy": 100, "r": 5, "color": "#00ff00"}
            for i in range(MAX_SHAPES + 20)
        ],
    }
    img = _decode(render_scene(many))
    assert img.size == (512, 512)


def test_extract_scene_json_from_noisy_output():
    noisy = (
        "Sure! Here is the scene:\n```json\n"
        '{"bg":["#000011","#ff2200"],"shapes":[{"type":"circle","cx":1,"cy":2,"r":3,'
        '"color":"#ffffff"}]}\n```\nHope you like it.'
    )
    spec = extract_scene_json(noisy)
    assert spec is not None
    assert spec["shapes"][0]["type"] == "circle"


def test_extract_scene_json_prefers_last_valid_spec():
    text = '{"shapes": []} and later {"bg":["#111111","#222222"],"shapes":[{"type":"rect"}]}'
    spec = extract_scene_json(text)
    assert spec == {"bg": ["#111111", "#222222"], "shapes": [{"type": "rect"}]}


def test_extract_scene_json_rejects_specless_text():
    assert extract_scene_json("no json here {broken") is None
    assert extract_scene_json('{"foo": 1}') is None
