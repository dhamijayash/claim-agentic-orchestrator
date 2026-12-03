"""Generate the synthetic evidence artefacts for CL-014.

Produces a claimant-drawn accident map and three damage images. Everything is
fictional; no real vehicles, people or locations. Re-run to regenerate:

    python data/synthetic/artefacts/generate_artefacts.py
"""
from __future__ import annotations

from pathlib import Path

import pymupdf

OUT_DIR = Path(__file__).parent / "CL-014"
SCALE = 2  # render at 2x for a legible raster

GREY = (0.45, 0.45, 0.45)
DARK = (0.15, 0.15, 0.15)
RED = (0.75, 0.15, 0.15)
BLUE = (0.15, 0.35, 0.70)
WHITE = (1, 1, 1)
ROAD = (0.88, 0.88, 0.88)


def _page(width: float, height: float) -> tuple[pymupdf.Document, pymupdf.Page]:
    doc = pymupdf.open()
    page = doc.new_page(width=width, height=height)
    page.draw_rect(pymupdf.Rect(0, 0, width, height), color=None, fill=WHITE)
    return doc, page


def _save(doc: pymupdf.Document, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE))
    pix.save(path)
    doc.close()
    return path


def _car(page, rect: pymupdf.Rect, colour, label: str, facing: str = "up") -> None:
    page.draw_rect(rect, color=DARK, fill=colour, width=1.5, radius=0.15)
    # Windscreen marks which end is the front.
    if facing == "up":
        screen = pymupdf.Rect(rect.x0 + 4, rect.y0 + 6, rect.x1 - 4, rect.y0 + 16)
    else:
        screen = pymupdf.Rect(rect.x0 + 4, rect.y1 - 16, rect.x1 - 4, rect.y1 - 6)
    page.draw_rect(screen, color=DARK, fill=(0.80, 0.88, 0.95), width=0.8)
    page.insert_text(
        (rect.x0 + 2, rect.y0 + rect.height / 2 + 4), label, fontsize=8, color=WHITE
    )


def accident_map() -> Path:
    """A hand-filled sketch of the sort a claimant submits with a claim form."""
    doc, page = _page(420, 320)

    page.insert_text((20, 26), "ACCIDENT SKETCH - claim CL-014", fontsize=12, color=DARK)
    page.insert_text(
        (20, 42),
        "Drawn by: P. Nair   Date of incident: 27 Nov 2026",
        fontsize=8,
        color=GREY,
    )

    # Road running bottom to top, with a stop line at the lights.
    page.draw_rect(pymupdf.Rect(150, 60, 270, 300), color=None, fill=ROAD)
    page.draw_line((210, 60), (210, 300), color=WHITE, width=1.5, dashes="[6 6] 0")
    page.draw_line((150, 110), (270, 110), color=DARK, width=2)
    page.insert_text((276, 112), "stop line / lights", fontsize=8, color=DARK)

    # Claimant stationary at the line; third party approaching from behind.
    _car(page, pymupdf.Rect(160, 118, 200, 182), BLUE, "ME", facing="up")
    _car(page, pymupdf.Rect(160, 196, 200, 262), RED, "VAN", facing="up")

    page.draw_line((180, 290), (180, 268), color=RED, width=2)
    page.draw_line((180, 268), (175, 276), color=RED, width=2)
    page.draw_line((180, 268), (185, 276), color=RED, width=2)
    page.insert_text((186, 286), "van travelling north", fontsize=8, color=RED)

    page.insert_text((20, 150), "I was STOPPED", fontsize=9, color=BLUE)
    page.insert_text((20, 162), "at the red light", fontsize=9, color=BLUE)
    page.insert_text((20, 212), "van hit my rear", fontsize=9, color=RED)

    # Impact marker between the two vehicles.
    page.draw_circle((180, 189), 7, color=RED, width=1.5)
    page.insert_text((192, 192), "point of impact", fontsize=8, color=RED)

    page.insert_text((20, 300), "Illawarra Rd, northbound", fontsize=8, color=GREY)
    page.insert_text((300, 300), "not to scale", fontsize=7, color=GREY)
    return _save(doc, "accident_map.png")


def damage_rear() -> Path:
    """Rear of the insured car: the impact face."""
    doc, page = _page(360, 260)
    page.insert_text((16, 22), "PHOTO 1 - rear of insured vehicle", fontsize=10, color=DARK)

    body = pymupdf.Rect(60, 50, 300, 190)
    page.draw_rect(body, color=DARK, fill=(0.70, 0.78, 0.90), width=1.5, radius=0.05)
    # Bumper across the bottom, crushed inward on the offside.
    page.draw_rect(pymupdf.Rect(60, 160, 300, 190), color=DARK, fill=(0.55, 0.60, 0.68), width=1.2)

    page.draw_line((150, 190), (180, 168), color=DARK, width=2.5)
    page.draw_line((180, 168), (215, 188), color=DARK, width=2.5)
    page.draw_line((165, 176), (200, 180), color=DARK, width=1.2)
    page.insert_text((150, 208), "bumper crushed inward", fontsize=8, color=RED)

    page.draw_rect(pymupdf.Rect(205, 120, 250, 150), color=DARK, fill=(0.35, 0.35, 0.40), width=1)
    page.insert_text((205, 116), "tailgate creased", fontsize=7, color=RED)

    page.insert_text((16, 236), "Damage across the rear face, heaviest on the offside.", fontsize=8, color=GREY)
    return _save(doc, "damage_rear.png")


def damage_front() -> Path:
    """Front of the insured car: undamaged, which is the corroborating detail."""
    doc, page = _page(360, 260)
    page.insert_text((16, 22), "PHOTO 2 - front of insured vehicle", fontsize=10, color=DARK)

    body = pymupdf.Rect(60, 50, 300, 190)
    page.draw_rect(body, color=DARK, fill=(0.70, 0.78, 0.90), width=1.5, radius=0.05)
    page.draw_rect(pymupdf.Rect(60, 150, 300, 190), color=DARK, fill=(0.55, 0.60, 0.68), width=1.2)
    page.draw_circle((100, 130), 14, color=DARK, fill=(0.95, 0.93, 0.75), width=1)
    page.draw_circle((260, 130), 14, color=DARK, fill=(0.95, 0.93, 0.75), width=1)

    page.insert_text((16, 236), "Front bumper and lights intact, no damage visible.", fontsize=8, color=GREY)
    return _save(doc, "damage_front.png")


def damage_third_party() -> Path:
    """Front of the van: matching contact face."""
    doc, page = _page(360, 260)
    page.insert_text((16, 22), "PHOTO 3 - front of third party van", fontsize=10, color=DARK)

    body = pymupdf.Rect(50, 40, 310, 200)
    page.draw_rect(body, color=DARK, fill=(0.88, 0.70, 0.70), width=1.5, radius=0.05)
    page.draw_rect(pymupdf.Rect(50, 165, 310, 200), color=DARK, fill=(0.60, 0.45, 0.45), width=1.2)

    page.draw_line((120, 200), (160, 176), color=DARK, width=2.5)
    page.draw_line((160, 176), (205, 198), color=DARK, width=2.5)
    page.insert_text((120, 220), "front bumper scuffed and pushed back", fontsize=8, color=RED)

    page.draw_circle((95, 120), 13, color=DARK, fill=(0.95, 0.93, 0.75), width=1)
    page.draw_circle((265, 120), 13, color=DARK, fill=(0.40, 0.40, 0.40), width=1)
    page.insert_text((240, 108), "lens broken", fontsize=7, color=RED)

    page.insert_text((16, 240), "Van front face damaged at the same height as the insured rear.", fontsize=8, color=GREY)
    return _save(doc, "damage_third_party.png")


if __name__ == "__main__":
    for path in (accident_map(), damage_rear(), damage_front(), damage_third_party()):
        print("wrote", path)
