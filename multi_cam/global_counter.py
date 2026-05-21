# @Author: Multi-cam global counting
# @Date: 21/05/2026
"""
GlobalCountManager: deduplicates per-camera IN/OUT events across multiple cameras
using the global ID mapping from MultiCameraTracker.

Rules:
- OUT dominates: once a global ID is marked OUT, it cannot re-enter.
- Same-frame dedup: each (global_id, direction) counted at most once per frame.
- Per-frame delta output (not cumulative).
"""

from collections import defaultdict


class GlobalCountManager:
    """Deduplicates IN/OUT counting events across cameras using global track IDs."""

    def __init__(self):
        # global_id -> current state: 'IN' or 'OUT' (persists across frames)
        self.global_state: dict[int, str] = {}
        # Set of (global_id, direction) already counted in the current frame
        self._counted_this_frame: set[tuple[int, str]] = set()

    def update(
        self,
        global_ids: list[dict],
        per_frame_events_per_cam: list[list[tuple[int, str, str]]],
    ) -> dict[str, dict[str, int]]:
        """Process one frame's events from all cameras and return deduplicated counts.

        Args:
            global_ids: List of per-camera dicts mapping local_id -> global_id.
                        global_ids[cam_idx][local_id] = global_id
            per_frame_events_per_cam: List of per-camera event lists.
                        per_frame_events_per_cam[cam_idx] = [(obj_id, direction, category), ...]
                        where direction is 'IN' or 'OUT'.

        Returns:
            dict of {category: {"IN": N, "OUT": N}} for this frame only (delta, not cumulative).
        """
        self._counted_this_frame.clear()
        frame_counts: dict[str, dict[str, int]] = defaultdict(
            lambda: {"IN": 0, "OUT": 0}
        )

        for cam_idx, events in enumerate(per_frame_events_per_cam):
            local_to_global = global_ids[cam_idx] if cam_idx < len(global_ids) else {}

            for local_id, direction, category in events:
                global_id = local_to_global.get(local_id)
                if global_id is None:
                    continue  # skip if no global mapping yet

                key = (global_id, direction)

                # --- Same-frame dedup ---
                if key in self._counted_this_frame:
                    continue

                # --- OUT dominates rule ---
                current_state = self.global_state.get(global_id)

                if direction == "OUT":
                    # OUT always wins; transition to OUT regardless of current state
                    self.global_state[global_id] = "OUT"
                    frame_counts[category]["OUT"] += 1
                    self._counted_this_frame.add(key)

                elif direction == "IN":
                    # Only count IN if not already OUT (OUT dominates)
                    if current_state != "OUT":
                        self.global_state[global_id] = "IN"
                        frame_counts[category]["IN"] += 1
                        self._counted_this_frame.add(key)
                    # else: was already OUT, ignore IN

        return dict(frame_counts)

    def reset(self):
        """Reset all internal state (useful when re-processing a video)."""
        self.global_state.clear()
        self._counted_this_frame.clear()
