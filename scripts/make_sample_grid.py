"""Build a labeled 2x4 contact sheet from SIFR smoke-test rounds 0 and 1."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_font(size: int):
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    root = Path("outputs/krea2_sifr_smoke_v1")
    rounds = [
        ("Round 0 (Step 0 - Seed LoRA)", root / "round-000000"),
        ("Round 1 (Step 2 - After 1st SIFR Update)", root / "round-000001"),
    ]
    col_headers = [
        "Prompt 1 (Outdoor) | Seed A",
        "Prompt 1 (Outdoor) | Seed B",
        "Prompt 2 (Indoor) | Seed A",
        "Prompt 2 (Indoor) | Seed B",
    ]

    tile = 384
    pad = 16
    top_banner = 64
    row_header_h = 34
    caption_h = 54
    cols = 4
    rows = 2

    canvas_w = pad + cols * (tile + pad)
    canvas_h = top_banner + rows * (row_header_h + tile + caption_h + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    font_title = load_font(22)
    font_row = load_font(17)
    font_cap = load_font(13)

    draw.text(
        (pad, 18),
        "Krea 2 Standalone SIFR Smoke Test (512x512, 12 Euler steps, CFG 3.5)",
        fill=(240, 242, 245),
        font=font_title,
    )

    for r_idx, (row_label, r_dir) in enumerate(rounds):
        rewards = json.loads((r_dir / "rewards.json").read_text(encoding="utf-8"))
        y_row = top_banner + r_idx * (row_header_h + tile + caption_h + pad)
        draw.text((pad, y_row + 6), row_label, fill=(140, 200, 255), font=font_row)

        y_img = y_row + row_header_h
        for c_idx in range(cols):
            x = pad + c_idx * (tile + pad)
            im = Image.open(r_dir / f"sample-{c_idx:04d}.png").convert("RGB").resize(
                (tile, tile), Image.Resampling.LANCZOS
            )
            canvas.paste(im, (x, y_img))

            ps = rewards["components"]["pickscore"][c_idx]
            cr = rewards["components"]["clip_realism"][c_idx]
            adv = rewards["advantages"][c_idx]
            adv_color = (120, 235, 150) if adv >= 0 else (255, 130, 130)

            y_cap = y_img + tile + 6
            draw.text((x, y_cap), col_headers[c_idx], fill=(215, 220, 228), font=font_cap)
            draw.text(
                (x, y_cap + 18),
                f"PickScore: {ps:.2f}  |  CLIP Real: {cr:+.3f}  |  Adv: {adv:+.2f}",
                fill=adv_color,
                font=font_cap,
            )

    out_path = root / "smoke_samples_grid.png"
    canvas.save(out_path)
    print(f"Saved {out_path} ({canvas_w}x{canvas_h})")


if __name__ == "__main__":
    main()
