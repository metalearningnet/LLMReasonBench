"""Unit tests for ARC-AGI-3 support (dataset.arc3).

The arc-agi / scipy dependencies are stubbed out so the pure-logic parts
(observation rendering, manifest filtering, action parsing, success
detection, inert guard, official score) run in the CI environment.
"""

import sys
import types
import enum
import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest


class GameAction(enum.Enum):
    RESET = 0
    ACTION1 = 1
    ACTION2 = 2
    ACTION3 = 3
    ACTION4 = 4
    ACTION5 = 5
    ACTION6 = 6
    ACTION7 = 7

    @classmethod
    def from_id(cls, action_id):
        for a in cls:
            if a.value == action_id:
                return a
        raise ValueError(f"No GameAction with id {action_id}")


class FrameDataRaw:
    def __init__(self, state="NOT_FINISHED", levels_completed=0, win_levels=0,
                 available_actions=None, frame=None):
        self.state = state
        self.levels_completed = levels_completed
        self.win_levels = win_levels
        self.available_actions = list(available_actions or [])
        self._frame = list(frame or [])

    @property
    def frame(self):
        return self._frame


class ArcadeStub:
    environments = []

    def make(self, game_id, seed=0):
        return None

    def get_environments(self):
        return list(type(self).environments)


_arc_agi = types.ModuleType("arc_agi")
_arc_agi.Arcade = ArcadeStub
_wrapper = types.ModuleType("arc_agi.wrapper")
_wrapper.GameAction = GameAction
_wrapper.FrameDataRaw = FrameDataRaw
_arc_agi.wrapper = _wrapper
sys.modules["arc_agi"] = _arc_agi
sys.modules["arc_agi.wrapper"] = _wrapper


def _fake_label(arr, structure=None):
    arr = np.asarray(arr)
    labeled = np.zeros(arr.shape, dtype=int)
    visited = np.zeros(arr.shape, dtype=bool)
    n = 0
    for color in np.unique(arr):
        if color == 0:
            continue
        for start in np.argwhere(arr == color):
            r, c = int(start[0]), int(start[1])
            if visited[r, c]:
                continue
            n += 1
            stack = [(r, c)]
            while stack:
                rr, cc = stack.pop()
                if rr < 0 or cc < 0 or rr >= arr.shape[0] or cc >= arr.shape[1]:
                    continue
                if visited[rr, cc] or arr[rr, cc] != color:
                    continue
                visited[rr, cc] = True
                labeled[rr, cc] = n
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    stack.append((rr + dr, cc + dc))
    return labeled, n


try:
    import scipy.ndimage as _real_ndimage  # noqa: F401
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


if not _HAS_SCIPY:
    _scipy = types.ModuleType("scipy")
    _scipy.__spec__ = importlib.util.spec_from_loader("scipy", loader=None)
    _ndimage = types.ModuleType("scipy.ndimage")
    _ndimage.__spec__ = importlib.util.spec_from_loader("scipy.ndimage", loader=None)
    _ndimage.label = _fake_label
    _scipy.ndimage = _ndimage
    sys.modules["scipy"] = _scipy
    sys.modules["scipy.ndimage"] = _ndimage

from dataset.arc3 import ARC3Env, ARC3Generator, ARC3  # noqa: E402


def sprite(name, color, h, w, x, y, layer, tags=None):
    s = SimpleNamespace()
    s._name = name
    s.pixels = np.full((h, w), color)
    s._x = x
    s._y = y
    s._layer = layer
    s._rotation = 0
    s._tags = tags or []
    return s


def make_bare_env():
    env = ARC3Env.__new__(ARC3Env)
    env.task_id = "fake"
    env._arcade = None
    env.official_env = None
    env._last_frame = None
    env._game = None
    env._last_grid = None
    env._inert_actions = {}
    env._actions_this_level = 0
    env._prev_levels_completed = 0
    return env


def make_temp_generator(dataset_config=None):
    g = ARC3Generator.__new__(ARC3Generator)
    g.config = {}
    g.dataset_config = dataset_config or {}
    g.dataset_name = "arc3"
    g.mode = "test"
    g.use_cot_tokens = False
    return g


def test_render_grid_compact_with_legend():
    grid = np.array([[0, 11, 0], [12, 5, 0]])
    text = ARC3Env._render_grid(grid)
    assert "Legend: B=11, C=12" in text
    rows = text.split("\n")
    assert rows[0].startswith("Legend:")
    assert rows[1] == ".B."
    assert rows[2] == "C5."


def test_render_grid_wide_palette_fallback():
    grid = np.array([[0, 40], [1, 0]])
    text = ARC3Env._render_grid(grid)
    assert "40" in text  # spaced two-char fallback
    assert "Legend" not in text


def test_manifest_filters_background_and_decorative():
    sprites = [
        sprite("canvas", 4, 64, 64, 0, 0, 0),
        *[sprite("tile", 4, 5, 5, i, 0, -5) for i in range(8)],
        sprite("piece", 3, 7, 7, 10, 10, -3),
    ]
    manifest = ARC3Env._manifest_from_sprites(sprites)
    assert "#1: c=3 s=7x7" in manifest
    assert "tile" not in manifest
    assert "canvas" not in manifest


def test_manifest_caps_objects():
    sprites = [sprite(f"p{i}", i % 9 + 1, 3, 3, i, 0, 0) for i in range(50)]
    manifest = ARC3Env._manifest_from_sprites(sprites)
    lines = [l for l in manifest.split("\n") if l.startswith("#")]
    assert len(lines) <= 40
    assert "+10 more objects omitted" in manifest


def test_format_changes():
    changes = [(3, 4, 5, 9), (7, 1, 0, 2)]
    text = ARC3Generator._format_changes(changes)
    assert text == "(3,4):5->9 (7,1):0->2"
    assert ARC3Generator._format_changes(None) == ""
    assert ARC3Generator._format_changes([]) == ""


def test_parse_action_valid_and_missing():
    g = make_temp_generator()
    assert g.parse_action_from_response("Think: x\nAct: 2", ["1", "2"]) == "2"
    assert g.parse_action_from_response("noise only", ["1", "2"]) is None
    assert g.parse_action_from_response("Act: 9", ["1", "2"]) is None


def test_string_to_action_mapping():
    g = make_temp_generator()
    env = make_bare_env()
    assert g._string_to_action(env, "1") is GameAction.ACTION1
    assert g._string_to_action(env, "reset") is GameAction.RESET
    assert g._string_to_action(env, "9") == 9  # unknown id → int passthrough
    assert g._string_to_action(env, "foo") == "foo"


def test_success_detection_win_vs_game_over():
    env = make_bare_env()
    env._sprite_grid = lambda: np.zeros((2, 2), dtype=int)

    _, reward, done, info = env._process_frame(FrameDataRaw(state="WIN"))
    assert done and info["success"] and reward == 1.0

    _, reward, done, info = env._process_frame(FrameDataRaw(state="GAME_OVER"))
    assert done and not info["success"] and reward == 0.0

    _, reward, done, info = env._process_frame(FrameDataRaw(state="NOT_FINISHED"))
    assert not done and not info["success"]


def test_inert_action_guard():
    env = make_bare_env()
    env.official_env = SimpleNamespace(
        step=lambda a: FrameDataRaw(available_actions=[1, 2]),
        reset=lambda: FrameDataRaw(available_actions=[1, 2]),
        info=None,
    )
    env._sprite_grid = lambda: np.array([[0, 1], [1, 0]])

    env.reset()
    for _ in range(3):
        _, _, _, info = env.step(GameAction.from_id(1))
    assert info["inert_actions"] == ["1"]
    assert info["available_commands"] == ["2"]


def test_official_score_on_level_completion():
    env = make_bare_env()
    env.official_env = SimpleNamespace(
        step=lambda a: FrameDataRaw(levels_completed=1, available_actions=[1]),
        reset=lambda: FrameDataRaw(),
        info=SimpleNamespace(baseline_actions=[1] * 8),
    )
    env._sprite_grid = lambda: None

    env.reset()
    _, _, _, info = env.step(GameAction.from_id(1))
    # ((8 / 1) ** 2) * 100 = 6400 → capped at 115.
    assert info["official_score"] == 115.0
    assert info["actions_taken"] == 0  # reset after level completion


def test_registry_task_config():
    ArcadeStub.environments = [
        SimpleNamespace(game_id="ls20-abc123", title="LS20",
                        tags=["keyboard_click"], baseline_actions=[1, 2, 3]),
        SimpleNamespace(game_id="ft09-def456", title="FT09",
                        tags=["click"], baseline_actions=[4, 5]),
    ]
    try:
        g = make_temp_generator({"game_ids": "all"})
        tasks = g.load_builtin_tasks()
        assert [t["game_id"] for t in tasks] == ["ls20-abc123", "ft09-def456"]
        assert tasks[0]["baseline_actions"] == [1, 2, 3]
        assert tasks[0]["tags"] == ["keyboard_click"]

        g = make_temp_generator({"game_ids": "all", "tags": ["click"], "max_tasks": 1})
        tasks = g.load_builtin_tasks()
        assert [t["game_id"] for t in tasks] == ["ft09-def456"]

        g = make_temp_generator({"game_ids": ["ls20"]})
        tasks = g.load_builtin_tasks()
        assert tasks[0]["game_id"] == "ls20-abc123"  # bare id → instance id
    finally:
        ArcadeStub.environments = []


def test_safe_generate_fallback():
    eval_mod = pytest.importorskip("eval")

    class KwargsRejectingModel:
        def __init__(self):
            self.calls = []

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            if "attention_mask" in kwargs:
                raise TypeError("unexpected keyword argument 'attention_mask'")
            return {"minimal": True}

    model = KwargsRejectingModel()
    inputs = {"input_ids": "IDS", "attention_mask": "MASK"}
    out = eval_mod._safe_generate(model, inputs, {"max_new_tokens": 64})
    assert out == {"minimal": True}
    assert model.calls[-1] == {"input_ids": "IDS", "max_new_tokens": 64}


def test_safe_generate_full_kwargs_path():
    eval_mod = pytest.importorskip("eval")

    class FullKwargsModel:
        def generate(self, **kwargs):
            return {"full": True, "n_kwargs": len(kwargs)}

    model = FullKwargsModel()
    out = eval_mod._safe_generate(model, {"input_ids": "IDS", "attention_mask": "MASK"},
                                  {"max_new_tokens": 64})
    assert out == {"full": True, "n_kwargs": 3}
