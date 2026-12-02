"""Standalone human-in-the-loop reward scorer (file-based ratings.json, zero ai-toolkit)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

from PIL import Image

from .base import RewardOutput, RewardScorer


def validate_human_scores(submission: dict, manifest: dict) -> list[float]:
    """Validate a round scores.json payload against the round manifest."""
    if not isinstance(submission, dict) or submission.get("round_id") != manifest["round_id"]:
        raise ValueError("scores.json must include the matching round_id from manifest.json")
    sample_ids = [s["id"] for s in manifest["samples"]]
    scores = submission.get("scores")
    if not isinstance(scores, dict) or set(scores.keys()) != set(sample_ids):
        raise ValueError("scores.json must supply a rating for every sample ID in the round")
    out: list[float] = []
    for sid in sample_ids:
        val = scores[sid]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not (1 <= val <= 5):
            raise ValueError(f"Rating for {sid} must be a number in [1, 5], got {val!r}")
        out.append(float(val))
    return out


class HumanRatingScorer(RewardScorer):
    """Writes ratings.template.json into round_dir and waits for a valid scores.json."""

    def __init__(self, poll_interval: float = 2.0):
        self.poll_interval = float(poll_interval)

    def score(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        *,
        round_dir: Path | None = None,
        manifest: dict | None = None,
    ) -> RewardOutput:
        if round_dir is None or manifest is None:
            raise ValueError("HumanRatingScorer requires round_dir and manifest")
        template_path = round_dir / "ratings.template.json"
        scores_path = round_dir / "scores.json"
        if not template_path.exists():
            template = {
                "round_id": manifest["round_id"],
                "scores": {s["id"]: None for s in manifest["samples"]},
            }
            template_path.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")

        print(
            f"[SIFR Human Review] Waiting for ratings at {scores_path} "
            f"({len(manifest['samples'])} images in {round_dir})",
            flush=True,
        )
        last_err: str | None = None
        while True:
            if scores_path.is_file():
                try:
                    payload = json.loads(scores_path.read_text(encoding="utf-8"))
                    vals = validate_human_scores(payload, manifest)
                    return RewardOutput(
                        scores=vals,
                        components={"human_rating": vals},
                        weights={"human_rating": 1.0},
                    )
                except (ValueError, json.JSONDecodeError) as err:
                    msg = str(err)
                    if msg != last_err:
                        print(f"[SIFR Human Review] Waiting for valid scores: {msg}", flush=True)
                        last_err = msg
            time.sleep(self.poll_interval)
