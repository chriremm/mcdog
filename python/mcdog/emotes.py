"""Emotes: short keyframe animations played from the stand pose (bow, sit, wave, ...).

An emote is a YAML file::

    name: bow
    description: play bow, front down
    keyframes:                      # played in order, then back to the stand pose
      - duration: 0.8               # s to reach this pose
        hold: 0.5                   # s to stay (optional)
        pose_deg:                   # degrees; missing joints keep the stand pose
          HFE: 40                   # joint type: all four legs
          LF_KFE: -126              # full joint name wins over the type
    allow_contact: [LH_shank]       # optional: bodies that may touch the ground (sim check)

Built-in emotes live in ``config/emotes/`` (in the repository), emotes saved
from the web app in the user directory (``$MCDOG_EMOTES`` or
``~/.local/share/mcdog/emotes``). A user emote with the same name overrides the
built-in one.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import RobotConfig, repo_root

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
MAX_KEYFRAMES = 50
DURATION_RANGE = (0.1, 10.0)


class EmoteError(ValueError):
    pass


@dataclass
class Keyframe:
    pose_deg: dict[str, float]
    duration: float = 1.0
    hold: float = 0.0


@dataclass
class Emote:
    name: str
    keyframes: list[Keyframe]
    description: str = ""
    builtin: bool = False
    allow_contact: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, d: dict, builtin: bool = False) -> Emote:
        try:
            frames = [Keyframe({str(k): float(v) for k, v in (f.get("pose_deg") or {}).items()},
                               float(f.get("duration", 1.0)), float(f.get("hold", 0.0)))
                      for f in d.get("keyframes") or []]
        except (TypeError, ValueError, AttributeError) as e:
            raise EmoteError(f"invalid keyframes: {e}") from None
        return cls(name=str(d.get("name", "")), keyframes=frames, description=str(d.get("description", "")),
                   builtin=builtin, allow_contact=[str(b) for b in d.get("allow_contact") or []])

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            **({"allow_contact": self.allow_contact} if self.allow_contact else {}),
            "keyframes": [{"duration": f.duration, **({"hold": f.hold} if f.hold else {}),
                           "pose_deg": {k: round(v, 2) for k, v in f.pose_deg.items()}} for f in self.keyframes],
        }

    # ------------------------------------------------------------- checks
    def validate(self, cfg: RobotConfig) -> None:
        if not NAME_RE.match(self.name):
            raise EmoteError("name: 1-40 characters, lower case letters, digits, '-' and '_'")
        if not 1 <= len(self.keyframes) <= MAX_KEYFRAMES:
            raise EmoteError(f"1 to {MAX_KEYFRAMES} keyframes")
        names = set(cfg.joint_names)
        for i, f in enumerate(self.keyframes, 1):
            if not DURATION_RANGE[0] <= f.duration <= DURATION_RANGE[1]:
                raise EmoteError(f"keyframe {i}: duration {f.duration} s outside {DURATION_RANGE}")
            if not 0.0 <= f.hold <= DURATION_RANGE[1]:
                raise EmoteError(f"keyframe {i}: hold {f.hold} s outside 0..{DURATION_RANGE[1]}")
            for key in f.pose_deg:
                if key not in names and key not in ("HAA", "HFE", "KFE"):
                    raise EmoteError(f"keyframe {i}: unknown joint {key!r}")
            for name, q in self.poses(cfg)[i - 1].items():
                j = cfg.joint(name)
                if not j.lower <= q <= j.upper:
                    raise EmoteError(f"keyframe {i}: {name} = {math.degrees(q):.0f} deg outside its limits "
                                     f"{math.degrees(j.lower):.0f}..{math.degrees(j.upper):.0f} deg")

    def poses(self, cfg: RobotConfig) -> list[dict[str, float]]:
        """Full joint poses (rad) per keyframe; unspecified joints keep the stand pose."""
        stand = cfg.pose("stand")
        out = []
        for f in self.keyframes:
            pose = dict(stand)
            for name in pose:
                kind = name.split("_")[1]
                if name in f.pose_deg:
                    pose[name] = math.radians(f.pose_deg[name])
                elif kind in f.pose_deg:
                    pose[name] = math.radians(f.pose_deg[kind])
            out.append(pose)
        return out

    @property
    def length(self) -> float:
        return sum(f.duration + f.hold for f in self.keyframes)


def default_user_dir() -> Path:
    return Path(os.environ.get("MCDOG_EMOTES", Path.home() / ".local" / "share" / "mcdog" / "emotes"))


class EmoteLibrary:
    def __init__(self, cfg: RobotConfig, builtin_dir: Path | None = None, user_dir: Path | None = None):
        self.cfg = cfg
        self.builtin_dir = Path(builtin_dir or repo_root() / "config" / "emotes")
        self.user_dir = Path(user_dir or default_user_dir())

    def _files(self) -> dict[str, tuple[Path, bool]]:
        out: dict[str, tuple[Path, bool]] = {}
        for d, builtin in ((self.builtin_dir, True), (self.user_dir, False)):  # user overrides builtin
            if d.is_dir():
                for p in sorted(d.glob("*.yaml")):
                    out[p.stem] = (p, builtin)
        return out

    def names(self) -> list[str]:
        return sorted(self._files())

    def get(self, name: str) -> Emote:
        files = self._files()
        if name not in files:
            raise EmoteError(f"no emote {name!r}")
        path, builtin = files[name]
        e = Emote.from_dict(yaml.safe_load(path.read_text()) or {}, builtin=builtin)
        e.name = name
        return e

    def all(self) -> list[Emote]:
        out = []
        for n in self.names():
            try:
                out.append(self.get(n))
            except (EmoteError, yaml.YAMLError):
                continue
        return out

    def save(self, emote: Emote) -> Path:
        emote.validate(self.cfg)
        self.user_dir.mkdir(parents=True, exist_ok=True)
        path = self.user_dir / f"{emote.name}.yaml"
        path.write_text(yaml.safe_dump(emote.to_dict(), sort_keys=False))
        return path

    def delete(self, name: str) -> None:
        path = self.user_dir / f"{name}.yaml"
        if not NAME_RE.match(name) or not path.is_file():
            raise EmoteError(f"no saved emote {name!r} (built-in emotes cannot be deleted)")
        path.unlink()
