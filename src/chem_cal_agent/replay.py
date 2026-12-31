"""Deterministic Record/Replay cache for zero-cost regression and demo runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .config import get_config


class ReplayCache:
    """Hash-keyed JSON cache supporting record, replay, and auto modes."""

    def __init__(self, cache_path: Optional[str | Path] = None) -> None:
        self.path = Path(cache_path) if cache_path is not None else get_config().replay_cache_path
        self._data: Dict[str, Dict[str, Any]] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._data = {}
        self._loaded = True

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def make_key(tool_name: str, args: Dict[str, Any]) -> str:
        canonical = json.dumps(
            {"tool": tool_name, "args": args},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]

    def get(self, tool_name: str, args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        self._ensure_loaded()
        key = self.make_key(tool_name, args)
        val = self._data.get(key)
        if val is None:
            return None
        out = dict(val)
        out["replay_hit"] = True
        return out

    def put(self, tool_name: str, args: Dict[str, Any], result: Dict[str, Any]) -> str:
        self._ensure_loaded()
        key = self.make_key(tool_name, args)
        clean = {k: v for k, v in result.items() if k != "replay_hit"}
        self._data[key] = clean
        self._save()
        return key

    def execute(
        self,
        tool_name: str,
        args: Dict[str, Any],
        compute_fn: Callable[[], Dict[str, Any]],
        mode: str = "replay",
    ) -> Dict[str, Any]:
        """Execute a tool through the cache according to mode.

        - replay: return cached result if present; otherwise return structured cache_miss error.
        - record / auto: return cached hit if present; otherwise compute and persist.
        - real / mock: always call compute_fn and optionally store in cache when requested.
        """
        if mode in ("replay", "record", "auto"):
            hit = self.get(tool_name, args)
            if hit is not None:
                return hit
            if mode == "replay":
                return {
                    "status": "error",
                    "mode": "replay",
                    "error_code": "REPLAY_CACHE_MISS",
                    "message": f"No recorded result found for tool '{tool_name}'.",
                    "fix_hint": "Run in 'mock' or 'real' mode first to record the entry, or use mode='auto'.",
                    "replay_key": self.make_key(tool_name, args),
                }
        result = compute_fn()
        if mode in ("record", "auto"):
            self.put(tool_name, args, result)
        result.setdefault("replay_hit", False)
        return result
