import re
import random
import arc_agi
import numpy as np
from scipy.ndimage import label
from preprocess import TrajectoryDataset
from config import COT_TOKENS, END_MARK, logger
from typing import Any, Dict, List, Optional, Tuple
from generator import InteractiveGenerator, format_trajectory
from arc_agi.wrapper import FrameDataRaw, GameAction

class ARC3Env:
    """ARC-AGI-3 environment wrapper.

    Wraps ``arc_agi``'s EnvironmentWrapper and consumes the official
    ``FrameDataRaw`` returned by ``reset()``/``step()`` (state, levels_completed,
    win_levels, available_actions, frame) instead of introspecting the engine
    internals. The text observation is built from the game's sprite levels when
    accessible (exact objects), falling back to the official rendered frame.

    Contract (gym-like)::
        reset() -> (obs_text, reward, done, info)
        step(action) -> (obs_text, reward, done, info)
    ``info`` carries: state (NOT_PLAYED/NOT_FINISHED/WIN/GAME_OVER), success,
    levels_completed, win_levels, available_commands.
    """

    def __init__(self, task_id: str, seed: int = 0):
        self.task_id = task_id
        self._arcade = arc_agi.Arcade()
        self.official_env = self._arcade.make(task_id, seed=seed)
        if self.official_env is None:
            available = [e.game_id for e in self._arcade.get_environments()]
            raise RuntimeError(
                f"Could not create environment for '{task_id}'. "
                f"Registered environments: {available[:10]}{'...' if len(available) > 10 else ''}"
            )
        self._last_frame: Optional[FrameDataRaw] = None
        self._game = getattr(self.official_env, "_game", None)
        self._last_grid: Optional[np.ndarray] = None
        self._inert_actions: Dict[str, int] = {}
        self._actions_this_level = 0
        self._prev_levels_completed = 0

    def _current_frame(self) -> Optional[FrameDataRaw]:
        frame = getattr(self.official_env, "observation_space", None)
        return frame if frame is not None else self._last_frame

    @staticmethod
    def _state_name(frame) -> str:
        state = getattr(frame, "state", None)
        if state is None:
            return "UNKNOWN"
        return str(getattr(state, "value", state))

    @staticmethod
    def _action_name(action_obj: Any) -> str:
        # Canonical id (GameAction.value) so it matches available_commands ids.
        return str(getattr(action_obj, "value", action_obj))

    def _grid_diff(self, grid: Optional[np.ndarray], limit: int = 30) -> Tuple[Optional[bool], List[Tuple[int, int, int, int]]]:
        """Compare the new grid with the previous one.

        Returns (grid_same, changed_cells). ``grid_same`` is None when no
        previous grid exists (first observation).
        """
        if self._last_grid is None or grid is None:
            return None, []
        prev, cur = self._last_grid, grid
        if prev.shape != cur.shape:
            return False, []
        mask = prev != cur
        if not mask.any():
            return True, []
        coords = np.argwhere(mask)[:limit]
        changed = [
            (int(r), int(c), int(prev[r, c]), int(cur[r, c]))
            for r, c in coords
        ]
        return False, changed

    def _process_frame(self, frame) -> Tuple[str, float, bool, Dict[str, Any]]:
        self._last_frame = frame
        if frame is None:
            return "Grid:\nNo observation available.", 0.0, False, {}
        state_name = self._state_name(frame)
        done = state_name in ("WIN", "GAME_OVER")
        success = state_name == "WIN"
        grid = self._sprite_grid()
        grid_same, changed_cells = self._grid_diff(grid)
        self._last_grid = grid
        info = {
            "state": state_name,
            "success": success,
            "levels_completed": int(getattr(frame, "levels_completed", 0) or 0),
            "win_levels": int(getattr(frame, "win_levels", 0) or 0),
            "available_commands": [str(a) for a in (getattr(frame, "available_actions", None) or [])],
            "grid_same": grid_same,
            "changed_cells": changed_cells,
        }
        return self._format_observation(frame, grid), 1.0 if success else 0.0, done, info

    def reset(self) -> Tuple[str, float, bool, Dict[str, Any]]:
        self._last_grid = None
        self._inert_actions = {}
        self._actions_this_level = 0
        self._prev_levels_completed = 0
        frame = self.official_env.reset()
        return self._process_frame(frame)

    def _baseline_count(self) -> int:
        env_info = getattr(self.official_env, "info", None)
        baseline = getattr(env_info, "baseline_actions", None) or []
        return len(baseline)

    def step(self, action_obj: Any) -> Tuple[str, float, bool, Dict[str, Any]]:
        try:
            frame = self.official_env.step(action_obj)
        except Exception as e:
            logger.warning(f"Official env rejected action {action_obj}: {e}")
            return self._format_observation(self._current_frame(), self._last_grid), 0.0, False, {}

        obs, reward, done, info = self._process_frame(frame)

        # Official-style level score, mirroring
        # arc_agi.scorecard.EnvironmentScoreCalculator.add_level:
        #   score = ((baseline_actions / actions_taken) ** 2) * 100, capped at 115.
        self._actions_this_level += 1
        levels = int(info.get("levels_completed", 0) or 0)
        if levels > self._prev_levels_completed:
            baseline = self._baseline_count()
            actions = max(1, self._actions_this_level)
            info["official_score"] = round(min(115.0, ((baseline / actions) ** 2) * 100.0), 2)
            self._prev_levels_completed = levels
            self._actions_this_level = 0
        info["actions_taken"] = self._actions_this_level

        # Inert-action guard: an action that repeatedly leaves the grid
        # unchanged is dropped from the admissible list for this episode.
        name = self._action_name(action_obj)
        if info.get("grid_same"):
            self._inert_actions[name] = self._inert_actions.get(name, 0) + 1
        else:
            self._inert_actions.pop(name, None)
        inert = {a for a, c in self._inert_actions.items() if c >= 2}
        info["inert_actions"] = sorted(inert)
        info["available_commands"] = [c for c in info["available_commands"] if c not in inert]
        return obs, reward, done, info

    def _format_observation(self, frame: Optional[FrameDataRaw], grid: Optional[np.ndarray] = None) -> str:
        goal_text = self._goal_text()
        if grid is not None and grid.size:
            parts = [f"Grid:\n{self._render_grid(grid)}", self._manifest_from_sprites(self._sprite_list())]
        else:
            grid = self._frame_grid(frame)
            if grid is not None and grid.size:
                parts = [f"Grid:\n{self._render_grid(grid)}", self._manifest_from_grid(grid)]
            else:
                parts = ["Grid:\nEmpty Grid", "=== OBJECT MANIFEST ===\nNo objects detected."]
        if goal_text:
            parts.insert(0, goal_text)
        return "\n\n".join(parts)

    def _sprite_list(self) -> List[Any]:
        game = self._game
        if game is None:
            return []
        levels = getattr(game, "_levels", None)
        idx = int(getattr(game, "_current_level_index", 0))
        if not levels or idx >= len(levels):
            return []
        return list(getattr(levels[idx], "_sprites", None) or [])

    def _sprite_grid(self) -> Optional[np.ndarray]:
        sprites = self._sprite_list()
        if not sprites:
            return None
        level = self._game._levels[int(getattr(self._game, "_current_level_index", 0))]
        return self._compose_sprites(sprites, level)

    def _goal_text(self) -> Optional[str]:
        game = self._game
        if game is None:
            return None
        levels = getattr(game, "_levels", None)
        idx = int(getattr(game, "_current_level_index", 0))
        if not levels or idx >= len(levels):
            return None
        level = levels[idx]
        data = getattr(level, "_data", None) or {}
        for key in ("target", "output", "expected", "expected_output", "goal", "solution"):
            val = data.get(key)
            if val is None:
                continue
            if isinstance(val, (list, np.ndarray)):
                arr = np.array(val)
                if arr.ndim == 2:
                    return f"Expected output:\n{self._render_grid(arr)}"
                return f"Expected output: {arr.tolist()}"
            if isinstance(val, str):
                return f"Expected output: {val}"
        return None

    @staticmethod
    def _compose_sprites(sprites, level) -> np.ndarray:
        size = getattr(level, "_grid_size", None)
        if size and size[0] and size[1]:
            rows, cols = int(size[0]), int(size[1])
        else:
            rows = cols = 0
            for s in sprites:
                px = getattr(s, "pixels", None)
                if px is None or not getattr(px, "size", 0):
                    continue
                h, w = np.asarray(px).shape
                rows = max(rows, int(getattr(s, "_y", 0)) + h)
                cols = max(cols, int(getattr(s, "_x", 0)) + w)
            rows, cols = max(rows, 1), max(cols, 1)

        canvas = np.zeros((rows, cols), dtype=int)
        for s in sorted(sprites, key=lambda s: int(getattr(s, "_layer", 0))):
            px = getattr(s, "pixels", None)
            if px is None or not getattr(px, "size", 0):
                continue
            arr = np.asarray(px)
            x, y = int(getattr(s, "_x", 0)), int(getattr(s, "_y", 0))
            if y < 0:
                arr = arr[-y:]
                y = 0
            if x < 0:
                arr = arr[:, -x:]
                x = 0
            if y >= rows or x >= cols or arr.size == 0:
                continue
            h, w = arr.shape
            h, w = min(h, rows - y), min(w, cols - x)
            if h <= 0 or w <= 0:
                continue
            sub = arr[:h, :w]
            mask = sub > 0
            canvas[y:y + h, x:x + w][mask] = sub[mask]
        return np.clip(canvas, 0, None)

    @staticmethod
    def _render_grid(grid: np.ndarray) -> str:
        g = np.asarray(grid).clip(min=0)
        bg = int(np.argmax(np.bincount(g.flatten())))
        max_val = int(g.max())

        def enc(v: int) -> str:
            if v == bg:
                return "."
            if v < 10:
                return str(v)
            return chr(55 + v)  # A=10, B=11, ...

        if max_val <= 35:
            text = "\n".join("".join(enc(int(v)) for v in row) for row in g)
            letters = sorted({enc(v) for v in np.unique(g) if int(v) > 9 and int(v) != bg})
            if letters:
                legend = ", ".join(f"{l}={10 + ord(l) - 65}" for l in letters)
                text = f"Legend: {legend}\n{text}"
            return text
        # Fallback for very large palettes: spaced two-char cells.
        return "\n".join(
            " ".join(".." if int(v) == bg else f"{int(v):2d}" for v in row)
            for row in g
        )

    @staticmethod
    def _manifest_from_sprites(sprites) -> str:
        MAX_OBJECTS = 40
        lines = ["=== OBJECT MANIFEST ==="]

        # Filter background/decorative sprites:
        #  - full-canvas fills (shape covers the whole grid) are not objects;
        #  - high-cardinality decorative tiles (same name+shape repeated many
        #    times on negative layers) are UI chrome, not puzzle content.
        keyed = {}
        for s in sprites:
            px = np.asarray(getattr(s, "pixels", []))
            if px.size == 0:
                continue
            key = (getattr(s, "_name", None), px.shape)
            keyed.setdefault(key, []).append(s)

        def is_full_canvas(s: Any) -> bool:
            px = np.asarray(getattr(s, "pixels", []))
            if px.size == 0:
                return False
            # A sprite covering a large uniform region: shape ≥ 32×32 and
            # single non-zero color with high coverage.
            if px.shape[0] < 32 or px.shape[1] < 32:
                return False
            vals = {int(v) for v in px.flatten() if int(v) > 0}
            return len(vals) <= 1

        def is_decorative(s: Any) -> bool:
            if int(getattr(s, "_layer", 0)) >= 0:
                return False
            px = np.asarray(getattr(s, "pixels", []))
            key = (getattr(s, "_name", None), px.shape)
            return len(keyed.get(key, [])) >= 6

        kept = [s for s in sorted(sprites, key=lambda s: int(getattr(s, "_layer", 0)))
                if not is_full_canvas(s) and not is_decorative(s)]
        for i, s in enumerate(kept[:MAX_OBJECTS], start=1):
            px = np.asarray(getattr(s, "pixels", []))
            colors = sorted({int(v) for v in px.flatten() if int(v) > 0})
            color = colors[0] if colors else "?"
            rot = int(getattr(s, "_rotation", 0))
            extra = f" rot={rot}" if rot else ""
            lines.append(
                f"#{i}: c={color} s={px.shape[0]}x{px.shape[1]} "
                f"@(x={getattr(s, '_x', 0)},y={getattr(s, '_y', 0)}) "
                f"L={getattr(s, '_layer', 0)}{extra}"
            )
        if len(kept) > MAX_OBJECTS:
            lines.append(f"... +{len(kept) - MAX_OBJECTS} more objects omitted")
        if len(lines) == 1:
            return "=== OBJECT MANIFEST ===\nNo distinct objects detected."
        return "\n".join(lines)

    @staticmethod
    def _frame_grid(frame) -> Optional[np.ndarray]:
        if frame is None:
            return None
        try:
            fr = frame.frame
        except Exception:
            fr = getattr(frame, "_frame", None)
        if not fr:
            return None
        arr = np.asarray(fr[-1] if isinstance(fr, (list, tuple)) else fr)
        if arr.ndim == 3:
            arr = arr[0] if arr.shape[0] == 1 else arr
        if arr.ndim != 2 or arr.size == 0:
            return None
        arr = np.clip(arr, 0, None)
        bg = int(np.argmax(np.bincount(arr.flatten())))
        mask = arr != bg
        if mask.any():
            coords = np.argwhere(mask)
            r0, c0 = coords.min(axis=0)
            r1, c1 = coords.max(axis=0)
            arr = arr[r0:r1 + 1, c0:c1 + 1]
        return arr

    @staticmethod
    def _manifest_from_grid(grid: List[List[int]]) -> str:
        np_grid = np.array(grid).clip(min=0)
        bg_color = int(np.argmax(np.bincount(np_grid.flatten())))
        unique_colors = np.unique(np_grid)

        manifest_lines = ["=== OBJECT MANIFEST ==="]
        structure = np.ones((3, 3), dtype=int)
        global_obj_idx = 1

        for color in unique_colors:
            if color == bg_color or color == 0:
                continue

            mask = (np_grid == color)
            labeled_array, num_features = label(mask, structure)

            for local_idx in range(1, num_features + 1):
                coords = np.argwhere(labeled_array == local_idx)
                mass = len(coords)
                min_r, min_c = coords.min(axis=0)
                max_r, max_c = coords.max(axis=0)

                manifest_lines.append(
                    f"Object_{global_obj_idx}: Color {color}, Mass {mass}, "
                    f"Bounds (R:{min_r}-{max_r}, C:{min_c}-{max_c})"
                )
                global_obj_idx += 1

        if global_obj_idx == 1:
            return "=== OBJECT MANIFEST ===\nNo distinct objects detected."

        return "\n".join(manifest_lines)

DEFAULT_FEW_SHOT_ARC3 = """You are an AI agent playing a puzzle game from the ARC-AGI-3 benchmark.
Your task is to observe the grid environment and its Object Manifest, infer the underlying logical rules, and take actions to complete the puzzle.

Example interaction:
Game: ls20
Observation:
Grid:
 .  .  1  .  .
 .  1  1  1  .
 .  .  1  .  .
 .  .  .  .  .
 .  .  2  2  .
 .  .  2  2  .

=== OBJECT MANIFEST ===
Object_1: Color 1, Mass 5, Bounds (R:0-2, C:1-3)
Object_2: Color 2, Mass 4, Bounds (R:4-5, C:2-3)

Available actions: 1, 2, 3, 4, 5

Think: I see two distinct objects. Action 1 might manipulate Object_1. Let's test it.
Act: 1

Observation:
Grid:
 .  .  .  .  .
 .  .  1  .  .
 .  .  .  .  .
 .  .  .  .  .
 .  .  2  2  .
 .  .  2  2  .

=== OBJECT MANIFEST ===
Object_1: Color 1, Mass 1, Bounds (R:1-1, C:2-2)
Object_2: Color 2, Mass 4, Bounds (R:4-5, C:2-3)

Available actions: 1, 2, 3, 4, 5

Think: Action 1 reduced Object_1's mass from 5 to 1. I need to continue manipulating the objects to reach the goal.
Act: 2
...
Goal achieved! The puzzle is complete.

Important: If you try an action and the state does not change, do NOT repeat it endlessly. Analyze the manifest and move on to another action.
"""

class ARC3Generator(InteractiveGenerator):
    def __init__(self, config: Dict[str, Any], dataset_config: Dict[str, Any], args=None):
        super().__init__(config, dataset_config, args)
        self._fallback_available = False

    def setup_environment(self, task: Dict[str, Any], split: str = "train") -> ARC3Env:
        game_id = task.get("game_id")
        if not game_id:
            raise ValueError("Task dictionary must contain 'game_id'")

        try:
            seed = int((self.dataset_config or {}).get("seed", 0))
            env = ARC3Env(task_id=game_id, seed=seed)
            logger.info(f"Successfully loaded ARC3Env for: {game_id}")
            return env
        except Exception as e:
            logger.error(f"Failed to load ARC3Env {game_id}: {e}")
            raise

    def load_builtin_tasks(self) -> List[Dict[str, Any]]:
        config = self.dataset_config or {}
        game_ids = config.get("game_ids", [])
        tag_filter = list(config.get("tags") or [])
        max_tasks = int(config.get("max_tasks") or 0)

        registry = None
        use_registry = (not game_ids) or game_ids == "all"
        need_registry = use_registry or bool(tag_filter) or bool(game_ids)
        if need_registry:
            try:
                registry = arc_agi.Arcade().get_environments()
            except Exception as e:
                logger.warning(f"Could not enumerate ARC-AGI-3 registry: {e}")

        selected: List[Any] = []
        if registry is not None:
            if use_registry:
                selected = list(registry)
            else:
                by_id = {}
                for e in registry:
                    by_id[e.game_id] = e
                    base = e.game_id.split("-", 1)[0]
                    by_id.setdefault(base, e)
                selected = [by_id[gid] for gid in game_ids if gid in by_id]
                missing = [gid for gid in game_ids if gid not in by_id]
                if missing:
                    logger.warning(f"Game ids not found in registry: {missing}")
            if tag_filter:
                selected = [e for e in selected if any(t in (e.tags or []) for t in tag_filter)]
            if max_tasks:
                selected = selected[:max_tasks]
        else:
            selected = list(game_ids) if game_ids and game_ids != "all" else []

        tasks = []
        for item in selected:
            if isinstance(item, str):
                gid, meta = item, {}
            else:
                gid = item.game_id
                meta = {
                    "baseline_actions": list(getattr(item, "baseline_actions", None) or []),
                    "tags": list(getattr(item, "tags", None) or []),
                    "title": getattr(item, "title", None),
                }
            tasks.append({
                "id": f"arc3_{gid}",
                "game_id": gid,
                "instruction": (
                    f"You are playing the ARC-AGI-3 puzzle '{gid}'. Observe the grid "
                    f"and object manifest, infer the logic, and solve the task."
                ),
                **meta,
            })

        if not tasks:
            default_id = "ls20"
            logger.warning(f"No game IDs; defaulting to '{default_id}'.")
            tasks.append({
                "id": f"arc3_{default_id}",
                "game_id": default_id,
                "instruction": f"You are playing the ARC-AGI-3 puzzle '{default_id}'. Observe the grid and object manifest, infer the logic, and solve the task."
            })
        return tasks

    def build_react_prompt(
        self,
        observation: str,
        goal: str,
        admissible_commands: List[str],
        history: List[Dict[str, str]],
        few_shot_example: str = ""
    ) -> str:
        if not few_shot_example:
            few_shot_example = DEFAULT_FEW_SHOT_ARC3

        base_prompt = super().build_react_prompt(
            observation, goal, admissible_commands, history, few_shot_example
        )

        goal_reminder = (
            "!!! REMINDER: Your ONLY task is:\n"
            f"Goal: {goal}\n"
            "Ignore any distracting information. Focus exclusively on the Goal above.\n\n"
        )

        planning_reminder = (
            "Before acting, form a simple plan:\n"
            "1. Take one action and observe how the Object Manifest changes to learn the rules.\n"
            "2. Use that knowledge to manipulate the objects toward the win state.\n"
            "3. If an action does nothing, do NOT repeat it endlessly. Move on to another action.\n\n"
        )

        prompt = base_prompt.replace(
            "You are an AI assistant playing a text-based game.",
            goal_reminder + planning_reminder + "\nYou are an AI assistant playing a text-based game."
        )

        if self.use_cot_tokens:
            token_descs = [
                f"<{n}> ... </{n}> : {c['description']}" if END_MARK else f"<{n}>: ... : {c['description']}"
                for n, c in COT_TOKENS.items()
            ]
            token_instructions = (
                "\n\nIMPORTANT: Structure your reasoning using the following special tokens:\n"
                + "\n".join(token_descs)
                + "\nWrap each reasoning step with the appropriate token. "
            )
            token_instructions += (
                "Use exactly <token> content </token> format." if END_MARK else "Use exactly <token>: content format."
            )
            token_instructions += "\nThe final action must still be preceded by 'Act:'.\nExample Think block: Think: \n"
            
            token_names = list(COT_TOKENS.keys())
            if len(token_names) >= 2:
                if END_MARK:
                    example = f"<{token_names[0]}> some content </{token_names[0]}>\n<{token_names[1]}> more content </{token_names[1]}>"
                else:
                    example = f"<{token_names[0]}>: some content\n<{token_names[1]}>: more content"
            else:
                example = "reasoning content"
            
            token_instructions += example
            
            prompt = prompt.replace(
                "Think: [Your reasoning]",
                "Think: [Your reasoning, using the special tokens as instructed]"
            ) + token_instructions

        return prompt

    def parse_action_from_response(self, response: str, admissible_commands: List[str]) -> Optional[str]:
        flat = list(admissible_commands)
        lines = response.split("\n")

        for line in reversed(lines):
            m = re.search(r'^(?:\*\*|__)?Act(?:\*\*|__)?:\s*(.+?)\s*$', line.strip(), re.IGNORECASE)
            if m:
                action = re.sub(r'[.!?,;:]$', '', m.group(1).strip())
                if action in flat:
                    return action

        non_empty = [l.strip() for l in lines if l.strip()]
        for line in reversed(non_empty[-3:]):
            clean = line.replace('`', '').strip()
            if clean in flat:
                return clean

        if non_empty:
            last = non_empty[-1].lower()
            for cmd in sorted(flat, key=len, reverse=True):
                if re.search(r'\b' + re.escape(cmd.lower()) + r'\b', last):
                    return cmd

        return None

    def _extract_think_metadata(self, response: str) -> Dict[str, Optional[str]]:
        m = re.search(
            r'(?:\*\*|__)?Think(?:\*\*|__)?:\s*(.+?)(?=\n\s*(?:\*\*|__)?Act|$)',
            response,
            re.IGNORECASE | re.DOTALL
        )
        think = m.group(1).strip() if m else None
        meta = {"think": think}
        if think:
            for token in COT_TOKENS:
                pat = rf'<{token}>(.*?)</{token}>' if END_MARK else rf'<{token}>:\s*(.*?)(?=\n<|$)'
                m2 = re.search(pat, think, re.IGNORECASE | re.DOTALL)
                if m2:
                    meta[token] = m2.group(1).strip()
        return meta

    @staticmethod
    def _format_changes(changed_cells: Optional[List[Tuple[int, int, int, int]]]) -> str:
        if not changed_cells:
            return ""
        return " ".join(f"({r},{c}):{old}->{new}" for r, c, old, new in changed_cells)

    def _get_admissible_commands(self, env: ARC3Env) -> List[str]:
        frame = env._current_frame()
        if frame is not None:
            acts = getattr(frame, "available_actions", None) or []
            if acts:
                return [str(a) for a in acts]

        if hasattr(env.official_env, "action_space"):
            try:
                if hasattr(env.official_env.action_space, "n"):
                    return [str(i) for i in range(env.official_env.action_space.n)]
                
                commands = []
                for a in env.official_env.action_space:
                    if hasattr(a, "value") and isinstance(a.value, int):
                        commands.append(str(a.value))
                    else:
                        commands.append(str(a).replace("GameAction.", ""))
                return commands
            except Exception:
                pass
        return ["1", "2", "3", "4", "5", "6"]

    def _string_to_action(self, env: ARC3Env, action_str: str) -> Any:
        clean = action_str.strip().lower()
        if clean in ("reset", "0"):
            return GameAction.RESET
        if clean.isdigit():
            try:
                return GameAction.from_id(int(clean))
            except (ValueError, TypeError):
                pass

        if hasattr(env.official_env, "action_space"):
            try:
                for act in env.official_env.action_space:
                    if hasattr(act, "value") and str(act.value) == action_str:
                        return act
                    if str(act).replace("GameAction.", "") == action_str:
                        return act
                    if str(act) == action_str:
                        return act
            except Exception:
                pass
        
        if action_str.isdigit():
            return int(action_str)
        return action_str

    def run_episode(self, task: Dict[str, Any], split: str = "train") -> Dict[str, Any]:
        env = self.setup_environment(task, split)
        history_obs_limit = getattr(self, "history_obs_limit", 1200)
        
        obs_text, _, _, reset_info = env.reset()

        step_count = 0
        parse_failures = 0
        steps = []
        history = []
        goal = task.get("instruction", f"Complete the puzzle {task.get('game_id')}")

        done = False
        success = False
        info: Dict[str, Any] = reset_info or {}

        while not done and step_count < self.max_steps:
            admissible_commands = self._get_admissible_commands(env)
            inert = set(info.get("inert_actions") or [])
            admissible_commands = [c for c in admissible_commands if c not in inert]
            
            observation_payload = f"{obs_text}\n\nAvailable actions: {', '.join(admissible_commands)}"

            if self.show_prompt:
                logger.info(f"Step {step_count+1} observation:\n{observation_payload}")

            prompt = self.build_react_prompt(observation_payload, goal, admissible_commands, history)
            
            if self.show_prompt:
                logger.info(f"Prompt:\n{prompt}")

            response = self.llm_client.get_response(prompt)
            action_str = self.parse_action_from_response(response, admissible_commands)
            think_meta = self._extract_think_metadata(response)
            used_fallback = False

            if action_str is None:
                # One retry with an explicit format reminder.
                reminder = (
                    "\n\nREMINDER: respond with exactly two lines:\n"
                    "Think: <your reasoning>\n"
                    f"Act: <one of: {', '.join(admissible_commands)}>"
                )
                retry_response = self.llm_client.get_response(prompt + reminder)
                action_str = self.parse_action_from_response(retry_response, admissible_commands)
                think_meta = self._extract_think_metadata(retry_response)
                if action_str is None:
                    fb = getattr(self, "fallback_policy", None)
                    if callable(fb):
                        fb_action = fb(observation_payload, goal, admissible_commands, history)
                        if fb_action in admissible_commands:
                            action_str = fb_action
                            think_meta = {"think": "Fallback policy action."}
                            used_fallback = True
                            logger.info(f"Using fallback policy action: {fb_action}")
                    if action_str is None:
                        parse_failures += 1
                        logger.warning(
                            f"Failed to parse an action twice; ending episode for task "
                            f"{task.get('id')} (no random fallback is taken)."
                        )
                        break

            if self.show_response:
                logger.info(f"Response:\n{response}")
            if self.show_action:
                logger.info(f"Action: {action_str}")

            action_obj = self._string_to_action(env, action_str)
            logger.debug(f"Sending action: {action_obj} (type: {type(action_obj)})")

            step_data = {
                "observation": observation_payload,
                "action": action_str,
                "admissible_commands": admissible_commands.copy(),
                "env_state": info.get("state", "") if step_count == 0 else None,
            }
            if used_fallback:
                step_data["fallback"] = True
            step_data.update(think_meta)
            steps.append(step_data)

            # Compact history: capped observation + change summary.
            changes = self._format_changes(info.get("changed_cells"))
            hist_obs = obs_text[:history_obs_limit]
            if len(obs_text) > history_obs_limit:
                hist_obs += f"\n... (observation truncated, {len(obs_text)} chars total)"
            if changes:
                hist_obs += f"\nChanges: {changes}"
            history.append({"observation": hist_obs, "action": action_str})

            next_obs_text, reward, is_done, info = env.step(action_obj)
            
            obs_text = next_obs_text
            done = is_done
            step_count += 1

            # Record official engine state per step.
            if info:
                last_step = steps[-1]
                last_step["env_state"] = info.get("state")
                last_step["levels_completed"] = info.get("levels_completed")
                last_step["win_levels"] = info.get("win_levels")
                last_step["grid_same"] = info.get("grid_same")

            if done or info.get("success") or reward > 0:
                success = bool(info.get("success", reward > 0))
                if done:
                    logger.info(
                        f"Puzzle finished (state: {info.get('state')}, win_levels: "
                        f"{info.get('win_levels')}/{info.get('levels_completed')}, success: {success})"
                    )
                else:
                    logger.info(f"Puzzle logic resolved! (Reward: {reward})")
                done = True

        result = {
            "task_id": task.get("id", task.get("game_id")),
            "goal": goal,
            "game_id": task.get("game_id"),
            "success": success,
            "total_steps": step_count,
            "metadata": {
                "max_steps_reached": step_count >= self.max_steps and not done,
                "parse_failures": parse_failures,
            }
        }

        if self.output_format == "messages":
            result["messages"] = self.convert_trajectory_to_messages(steps, goal)
        else:
            result["trajectory"] = steps

        if not success and self.show_trajectory_on_fail:
            logger.info(
                "Trajectory for failed task %s:\n%s",
                task.get("id"),
                format_trajectory(steps, goal)
            )

        return result

    def convert_trajectory_to_messages(
        self, steps: List[Dict[str, Any]], goal: str
    ) -> List[Dict[str, str]]:
        messages = []
        for i, step in enumerate(steps):
            user_content = step["observation"]
            if i == 0:
                user_content = f"Goal: {goal}\n\nObservation:\n{user_content}"
            messages.append({"role": "user", "content": user_content})

            think = step.get("think", "")
            if think:
                assistant_content = f"Think: {think}\nAct: {step['action']}"
            else:
                assistant_content = f"Act: {step['action']}"
            messages.append({"role": "assistant", "content": assistant_content})
        return messages

class ARC3(TrajectoryDataset):
    INSTRUCTION = (
        "You are an AI agent playing a puzzle game from the ARC-AGI-3 benchmark. "
        "Explore the grid, infer the logic, and take actions to reach the win state. "
        "Based on the current matrix, object manifest, and history, determine the best next action."
    )

    def __init__(self, name: str, split: str, config):
        super().__init__(name, split, config)
        if config is None:
            from config import load_datasets_config
            config = load_datasets_config().get(name, {})
        self.dataset_config = config if not hasattr(config, 'dataset') else config.dataset

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ep = self.data[idx]
        if self.output_format == "messages":
            msgs = ep.get("messages") or self.to_chat_format(idx)
            return {
                "id": ep.get("task_id", f"task_{idx}"),
                "task_id": ep.get("task_id", f"task_{idx}"),
                "goal": ep.get("goal", ""),
                "game_id": ep.get("game_id", ""),
                "messages": msgs,
                "success": ep.get("success", False)
            }
        return {
            "id": ep.get("task_id", f"task_{idx}"),
            "task_id": ep.get("task_id", f"task_{idx}"),
            "goal": ep.get("goal", ""),
            "game_id": ep.get("game_id", ""),
            "trajectory": ep.get("trajectory", []),
            "success": ep.get("success", False)
        }

    def to_chat_format(self, idx: int) -> List[Dict[str, str]]:
        ep = self.data[idx]
        if ep.get("messages"):
            return ep["messages"]
        msgs = []
        goal = ep.get("goal", "")
        for i, step in enumerate(ep.get("trajectory", [])):
            user = step["observation"]
            if i == 0:
                user = f"Goal: {goal}\n\nObservation:\n{user}"
            msgs.append({"role": "user", "content": user})
            think = step.get("think", "")
            assistant = f"Think: {think}\nAct: {step['action']}" if think else f"Act: {step['action']}"
            msgs.append({"role": "assistant", "content": assistant})
        return msgs

    def _create_temp_generator(self) -> ARC3Generator:
        g = ARC3Generator.__new__(ARC3Generator)
        g.config = {}
        g.dataset_config = self.dataset_config
        g.max_steps = self.max_steps
        g.mode = self.split
        g.use_cot_tokens = False
        return g

    def create_interactive_env(self, task: Dict[str, Any], split: str = "train") -> Any:
        return self._create_temp_generator().setup_environment(task, split)

    def parse_action(self, response: str, admissible_commands: List[str]) -> Optional[str]:
        return self._create_temp_generator().parse_action_from_response(response, admissible_commands)

    def string_to_action(self, env: Any, action_str: str) -> Any:
        return self._create_temp_generator()._string_to_action(env, action_str)

    def build_prompt(
        self,
        observation: str,
        goal: str,
        admissible_commands: List[str],
        history: List[Dict[str, str]]
    ) -> str:
        return self._create_temp_generator().build_react_prompt(
            observation, goal, admissible_commands, history
        )
