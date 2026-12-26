"""
Match-Wide OSNet Appearance Bank & Wave-2 Local Fragment Rescue (Milestone P2).

Maintains a persistent per-match bank of EMA-updated isolated-frame `OSNet` embeddings
for every `CERTAIN` player keyed by `(team_short, shirt_no)`. Before calling Pass 3
Vision (and after every camera cut), runs zero-token Wave-2 Local ReID Rescue on
remaining unnamed tracks (including short fragments like `ST194` / `ST162`):
  - Enforces `same_team` strictly (zero cross-team or REF rescues).
  - Enforces Active-XI time windows (never matches subbed-off / sent-off players).
  - Enforces hard same-frame mutual exclusion (`0` shared frames with any track
    already holding that player ID).
  - Calibrates confidence:
      * `CERTAIN` if `cos >= 0.88` AND unambiguous margin `>= 0.08` over 2nd-best player.
      * `PROBABLE` if `cos >= 0.80` (otherwise below threshold or tight margin).
  - Costs 0 API tokens.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


def _l2_normalize(vec: np.ndarray) -> Optional[np.ndarray]:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm < 1e-6:
        return None
    return arr / norm


def _mean_normalized_embedding(embs: Dict[int, np.ndarray] | List[np.ndarray]) -> Optional[np.ndarray]:
    vals = list(embs.values()) if isinstance(embs, dict) else list(embs)
    normed = []
    for v in vals:
        nv = _l2_normalize(v)
        if nv is not None:
            normed.append(nv)
    if not normed:
        return None
    return _l2_normalize(np.mean(np.stack(normed, axis=0), axis=0))


def _bank_key(team_short: str, shirt_no: Any) -> Tuple[str, str]:
    return (str(team_short).upper(), str(shirt_no).strip())


class PlayerAppearanceBank:
    """Persistent match-wide EMA-updated OSNet embedding bank keyed by `(team_short, shirt_no)`."""

    def __init__(self, ema_alpha: float = 0.25):
        self.ema_alpha = max(0.01, min(1.0, float(ema_alpha)))
        # (team_short, shirt_no_str) -> metadata + L2-normalized embedding
        self.entries: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def update(
        self,
        team_short: str,
        shirt_no: Any,
        name: str,
        embedding: np.ndarray,
        position: str = "?",
        is_gk: bool = False,
        player_id: Optional[int] = None,
        active_from_sec: float = 0.0,
        active_until_sec: Optional[float] = None,
    ) -> bool:
        """Adds or EMA-updates a `CERTAIN` player's isolated-frame OSNet embedding."""
        emb = _l2_normalize(embedding)
        if emb is None or shirt_no is None:
            return False
        key = _bank_key(team_short, shirt_no)
        existing = self.entries.get(key)
        if existing is None or existing.get("name") != str(name):
            self.entries[key] = {
                "team_short": key[0],
                "shirt_no": int(shirt_no) if str(shirt_no).isdigit() else shirt_no,
                "name": str(name),
                "position": str(position),
                "is_gk": bool(is_gk),
                "player_id": player_id,
                "embedding": emb,
                "samples": 1,
                "active_from_sec": float(active_from_sec),
                "active_until_sec": float(active_until_sec) if active_until_sec is not None else None,
            }
            return True

        prev = np.asarray(existing["embedding"], dtype=np.float32)
        if prev.shape != emb.shape:
            return False
        a = self.ema_alpha
        blended = _l2_normalize((1.0 - a) * prev + a * emb)
        if blended is None:
            return False
        existing["embedding"] = blended
        existing["samples"] = int(existing.get("samples", 1)) + 1
        if active_until_sec is not None:
            existing["active_until_sec"] = float(active_until_sec)
        return True

    def register_roster_window(
        self,
        team_short: str,
        shirt_no: Any,
        name: str,
        active_from_sec: float = 0.0,
        active_until_sec: Optional[float] = None,
        position: str = "?",
        is_gk: bool = False,
        player_id: Optional[int] = None,
    ) -> None:
        """Applies Active-XI availability window updates from substitutions / red cards."""
        if shirt_no is None:
            return
        key = _bank_key(team_short, shirt_no)
        if key in self.entries:
            self.entries[key]["active_from_sec"] = float(active_from_sec)
            self.entries[key]["active_until_sec"] = (
                float(active_until_sec) if active_until_sec is not None else None
            )
            if name:
                self.entries[key]["name"] = str(name)

    def deactivate_player(self, team_short: str, shirt_no: Any, until_sec: float) -> None:
        """Marks a subbed-off or sent-off player inactive strictly after `until_sec`."""
        key = _bank_key(team_short, shirt_no)
        if key in self.entries:
            cur_end = self.entries[key].get("active_until_sec")
            if cur_end is None or float(until_sec) < float(cur_end):
                self.entries[key]["active_until_sec"] = float(until_sec)

    def is_eligible_at_time(self, entry: Dict[str, Any], match_sec: Optional[float]) -> bool:
        if match_sec is None:
            return True
        t = float(match_sec)
        if t < float(entry.get("active_from_sec", 0.0)):
            return False
        end_t = entry.get("active_until_sec")
        if end_t is not None and t >= float(end_t):
            return False
        return True

    def seed_from_certain_tracks(
        self,
        certain_by_tid: Dict[int, Dict[str, Any]],
        track_embs: Dict[int, Dict[int, np.ndarray]],
        isolated_obs_by_tid: Optional[Dict[int, Dict[int, Dict[str, Any]]]] = None,
        active_windows_by_key: Optional[Dict[Tuple[str, str], Tuple[float, Optional[float]]]] = None,
    ) -> int:
        """Seeds / EMA-updates the bank from isolated frames of all `CERTAIN` tracks."""
        updates = 0
        for tid, info in sorted(certain_by_tid.items()):
            tshort = str(info.get("team_short", "")).upper()
            shirt_no = info.get("shirtNo", info.get("shirt_no"))
            name = info.get("name")
            if not tshort or shirt_no is None or not name:
                continue
            embs_map = track_embs.get(int(tid), {})
            if not embs_map:
                continue
            iso_map = (isolated_obs_by_tid or {}).get(int(tid), {})
            p0, p1 = info.get("prop_span", info.get("span_frames", [0, 10**9]))
            # Prefer strictly isolated frames inside the track's verified span
            iso_vecs = [
                vec for f_i, vec in sorted(embs_map.items())
                if int(p0) <= int(f_i) <= int(p1) and iso_map.get(int(f_i), {}).get("is_isolated", True)
            ]
            if not iso_vecs:
                iso_vecs = [vec for f_i, vec in sorted(embs_map.items()) if int(p0) <= int(f_i) <= int(p1)]
            if not iso_vecs:
                continue
            win = (active_windows_by_key or {}).get(_bank_key(tshort, shirt_no), (0.0, None))
            for vec in iso_vecs:
                if self.update(
                    team_short=tshort,
                    shirt_no=shirt_no,
                    name=str(name),
                    embedding=vec,
                    position=str(info.get("position", "?")),
                    is_gk=bool(info.get("is_gk", False)),
                    player_id=info.get("player_id"),
                    active_from_sec=win[0],
                    active_until_sec=win[1],
                ):
                    updates += 1
        return updates

    def save(self, path: Path) -> None:
        """Saves bank metadata and normalized embeddings cleanly to disk (JSON)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ema_alpha": self.ema_alpha,
            "entries": {
                f"{k[0]}:{k[1]}": {
                    **{kk: vv for kk, vv in v.items() if kk != "embedding"},
                    "embedding": [round(float(x), 6) for x in np.asarray(v["embedding"]).tolist()],
                }
                for k, v in self.entries.items()
            },
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PlayerAppearanceBank":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        bank = cls(ema_alpha=float(raw.get("ema_alpha", 0.25)))
        for _, v in raw.get("entries", {}).items():
            emb = _l2_normalize(np.asarray(v["embedding"], dtype=np.float32))
            if emb is None:
                continue
            key = _bank_key(v["team_short"], v["shirt_no"])
            bank.entries[key] = {**v, "embedding": emb}
        return bank

    def wave2_rescue_fragments(
        self,
        unnamed_track_ids: List[int],
        track_history: Dict[int, List[Tuple[int, List[float], str]]],
        tid_roles: Dict[int, str],
        track_embs: Dict[int, Dict[int, np.ndarray]],
        locked_by_tid: Dict[int, Dict[str, Any]],
        isolated_obs_by_tid: Optional[Dict[int, Dict[int, Dict[str, Any]]]] = None,
        min_probable_cos: float = 0.80,
        min_certain_cos: float = 0.88,
        min_certain_margin: float = 0.08,
        min_hits: int = 1,
        clip_start_sec: Optional[float] = None,
        fps: Optional[float] = None,
    ) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]], Dict[str, Any]]:
        """
        Zero-token Wave-2 Local ReID Fragment Rescue.

        Matches unnamed tracks (including short fragments) against the appearance bank with:
          1. Hard `same_team` check (never cross-team or REF).
          2. Active-XI substitution / red-card window check when `clip_start_sec` & `fps` are provided.
          3. Hard same-frame mutual exclusion (`0` shared frames with any track holding that player).
          4. `OSNet cos >= min_probable_cos` (0.80) for `PROBABLE`;
             `cos >= min_certain_cos` (0.88) AND `margin >= min_certain_margin` (0.08) for `CERTAIN`.
        """
        # Track occupied frame sets per `(team_short, name)` across all already-locked tracks
        occupied_frames: Dict[Tuple[str, str], Set[int]] = defaultdict(set)
        for l_tid, l_info in locked_by_tid.items():
            tshort_l = str(l_info.get("team_short", "")).upper()
            lname = str(l_info.get("name", ""))
            if not tshort_l or not lname:
                continue
            hist_l = track_history.get(int(l_tid), [])
            if hist_l:
                occupied_frames[(tshort_l, lname)].update(int(f) for f, _, _ in hist_l)
            else:
                s0, s1 = l_info.get("prop_span", l_info.get("span_frames", [0, -1]))
                occupied_frames[(tshort_l, lname)].update(range(int(s0), int(s1) + 1))

        # Precompute candidate scores for every unnamed track
        candidates_scored: List[Tuple[float, int, int, List[Tuple[float, Tuple[str, str], Dict[str, Any]]]]] = []
        skipped_no_emb = 0
        skipped_short = 0

        for tid in unnamed_track_ids:
            tid_i = int(tid)
            if tid_i in locked_by_tid:
                continue
            role = str(tid_roles.get(tid_i, "")).upper()
            # Map GK_<TEAM> to team_short for GK bank lookup; skip REF completely
            if role == "REF" or not role:
                continue
            is_gk_track = role.startswith("GK_")
            tshort = role[3:] if is_gk_track else role

            hist = track_history.get(tid_i, [])
            if len(hist) < int(min_hits):
                skipped_short += 1
                continue

            embs_map = track_embs.get(tid_i, {})
            if not embs_map:
                skipped_no_emb += 1
                continue
            iso_map = (isolated_obs_by_tid or {}).get(tid_i, {})
            iso_vecs = [v for f_i, v in embs_map.items() if iso_map.get(int(f_i), {}).get("is_isolated", True)]
            t_emb = _mean_normalized_embedding(iso_vecs if iso_vecs else embs_map)
            if t_emb is None:
                skipped_no_emb += 1
                continue

            match_sec: Optional[float] = None
            if clip_start_sec is not None and fps is not None and fps > 0.0 and hist:
                mid_f = 0.5 * (float(hist[0][0]) + float(hist[-1][0]))
                match_sec = float(clip_start_sec) + mid_f / float(fps)

            scored_matches: List[Tuple[float, Tuple[str, str], Dict[str, Any]]] = []
            for key, entry in self.entries.items():
                if entry["team_short"] != tshort:
                    continue
                if bool(entry.get("is_gk", False)) != is_gk_track:
                    continue
                if not self.is_eligible_at_time(entry, match_sec):
                    continue
                b_emb = entry["embedding"]
                if b_emb.shape != t_emb.shape:
                    continue
                cos = float(np.dot(t_emb, b_emb))
                if not math.isfinite(cos):
                    continue
                scored_matches.append((cos, key, entry))

            if not scored_matches:
                continue
            scored_matches.sort(key=lambda x: x[0], reverse=True)
            best_cos = scored_matches[0][0]
            if best_cos >= float(min_probable_cos):
                candidates_scored.append((best_cos, len(hist), tid_i, scored_matches))

        # Assign strongest matches first while preserving strict frame-disjointness
        candidates_scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        rescued_certain: Dict[int, Dict[str, Any]] = {}
        rescued_probable: Dict[int, Dict[str, Any]] = {}
        blocked_mutual_exclusion = 0

        for _, hits, tid_i, scored_matches in candidates_scored:
            hist = track_history[tid_i]
            fset = {int(f) for f, _, _ in hist}
            span = [int(hist[0][0]), int(hist[-1][0])]

            # Filter out players that already occupy any overlapping video frame
            best_idx = None
            for idx, (cos, key, entry) in enumerate(scored_matches):
                if cos < float(min_probable_cos):
                    break
                if fset & occupied_frames[(entry["team_short"], entry["name"])]:
                    blocked_mutual_exclusion += 1
                    continue
                best_idx = idx
                break

            if best_idx is None:
                continue

            best_cos, _, best_entry = scored_matches[best_idx]
            # Margin over 2nd-best same-team player in the bank (even if occupied, so ambiguous lookalikes stay PROBABLE)
            second_cos = 0.0
            for other_cos, _, other_entry in scored_matches:
                if other_entry["name"] != best_entry["name"]:
                    second_cos = float(other_cos)
                    break
            margin = float(best_cos - second_cos)

            if best_cos >= float(min_certain_cos) and margin >= float(min_certain_margin):
                tier = "CERTAIN"
            else:
                tier = "PROBABLE"

            rec = {
                "tid": tid_i,
                "team_short": best_entry["team_short"],
                "track_role": str(tid_roles.get(tid_i, best_entry["team_short"])),
                "name": best_entry["name"],
                "shirtNo": best_entry["shirt_no"],
                "shirt_no": best_entry["shirt_no"],
                "position": best_entry.get("position", "?"),
                "is_gk": bool(best_entry.get("is_gk", False)),
                "confidence": round(float(best_cos), 4),
                "conf": round(float(best_cos), 4),
                "score": round(float(best_cos), 4),
                "osnet_cos": round(float(best_cos), 4),
                "osnet_margin": round(float(margin), 4),
                "tier": tier,
                "status": tier,
                "hits": int(hits),
                "span_frames": span,
                "prop_span": span,
                "source": "wave2_osnet_bank",
            }
            occupied_frames[(best_entry["team_short"], best_entry["name"])].update(fset)
            if tier == "CERTAIN":
                rescued_certain[tid_i] = rec
            else:
                rescued_probable[tid_i] = rec

        # Post-rescue duplicate verification (must always be 0)
        dup_check: Dict[Tuple[str, str], Set[int]] = defaultdict(set)
        dup_count = 0
        for tid_l, info_l in {**locked_by_tid, **rescued_certain, **rescued_probable}.items():
            key_p = (str(info_l.get("team_short", "")).upper(), str(info_l.get("name", "")))
            fs = {int(f) for f, _, _ in track_history.get(int(tid_l), [])}
            if dup_check[key_p] & fs:
                dup_count += 1
            dup_check[key_p].update(fs)

        summary = {
            "bank_entries": len(self.entries),
            "candidates_evaluated": len(unnamed_track_ids),
            "rescued_certain": len(rescued_certain),
            "rescued_probable": len(rescued_probable),
            "rescued_total": len(rescued_certain) + len(rescued_probable),
            "blocked_mutual_exclusion": blocked_mutual_exclusion,
            "skipped_no_emb": skipped_no_emb,
            "skipped_short": skipped_short,
            "same_frame_duplicate_names": dup_count,
            "api_calls": 0,
        }
        return rescued_certain, rescued_probable, summary
