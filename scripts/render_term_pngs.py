"""Render plain-text evidence files as terminal-style PNG screenshots.

Used by the MLOps assignment guide to convert kubectl/curl/metrics output
into ``screenshots/<n>_<name>.png`` images that ``report.md`` already
references. The output mimics a dark terminal with a monospaced font so
the resulting Word document shows a recognisable proof of the command.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = ROOT / "screenshots" / "evidence"
SCREENSHOTS_DIR = ROOT / "screenshots"

BG = (24, 24, 28)
FG = (220, 220, 220)
ACCENT = (88, 200, 145)
DIM = (140, 140, 150)

PADDING = 24
LINE_HEIGHT = 18
FONT_SIZE = 13
MAX_WIDTH = 1100


def load_font() -> ImageFont.ImageFont:
    """Return a monospace font that ships with macOS, falling back to PIL default."""
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Monaco.dfont",
        "/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, FONT_SIZE)
            except OSError:
                continue
    return ImageFont.load_default()


def wrap_lines(lines: list[str], max_chars: int) -> list[str]:
    """Hard-wrap long lines so wide terminal output stays inside the image."""
    wrapped: list[str] = []
    for line in lines:
        if len(line) <= max_chars:
            wrapped.append(line)
            continue
        for start in range(0, len(line), max_chars):
            wrapped.append(line[start : start + max_chars])
    return wrapped


def render_text_to_png(text_path: Path, out_path: Path) -> None:
    """Draw ``text_path``'s contents into a PNG that looks like a terminal."""
    raw_lines = text_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not raw_lines:
        raw_lines = [""]

    font = load_font()
    char_width = font.getlength("M") if hasattr(font, "getlength") else 8
    max_chars = max(40, int((MAX_WIDTH - 2 * PADDING) / max(char_width, 1)))
    lines = wrap_lines(raw_lines, max_chars)

    height = PADDING * 2 + LINE_HEIGHT * len(lines)
    width = MAX_WIDTH
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)

    y = PADDING
    for line in lines:
        if line.startswith("$ "):
            colour = ACCENT
        elif line.startswith("# ") or line.startswith("==="):
            colour = DIM
        else:
            colour = FG
        draw.text((PADDING, y), line, fill=colour, font=font)
        y += LINE_HEIGHT

    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="PNG", optimize=True)


def main() -> int:
    """Render every text evidence file into the matching screenshot PNG."""
    if not EVIDENCE_DIR.exists():
        print(f"No evidence directory at {EVIDENCE_DIR}", file=sys.stderr)
        return 1

    txt_files = sorted(EVIDENCE_DIR.glob("*.txt"))
    if not txt_files:
        print("No .txt files in evidence directory", file=sys.stderr)
        return 1

    for txt in txt_files:
        png_name = txt.with_suffix(".png").name
        out_path = SCREENSHOTS_DIR / png_name
        render_text_to_png(txt, out_path)
        print(f"Wrote {out_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
