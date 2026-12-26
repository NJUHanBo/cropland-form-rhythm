#!/usr/bin/env python3
"""Create unified P_org versions of Figures 1, 2, 3, and 5 in paper_erl/figures/
by editing the native <text> nodes in the vector SVGs (using explicit px font sizes
so MuPDF renders subscripts cleanly) and exporting lossless vector PDF + 300-dpi PNG.
"""
from __future__ import annotations

from pathlib import Path
import fitz

ROOT = Path("/Users/hanbo/clawd/projects/landscape-consolidation-xiangshui")
AGSYS_FIG = ROOT / "paper_agsys/figures"
ERL_FIG = ROOT / "paper_erl/figures"
(ERL_FIG / "v16").mkdir(parents=True, exist_ok=True)


def p_org_svg(sub_px: float, dy: float = 1.6) -> str:
    return (
        f'<tspan style="font-style: italic">P</tspan>'
        f'<tspan dy="{dy}" style="font-size: {sub_px}px">org</tspan>'
        f'<tspan dy="-{dy}"></tspan>'
    )


JOBS = [
    (
        AGSYS_FIG / "fig1_framework.svg",
        ERL_FIG / "fig1_framework",
        ">c  Windows along the visual regularity score P(A | cropland)</text>",
        f">c  Windows along the visual regularity score ({p_org_svg(5.8, 1.8)})</text>",
    ),
    (
        AGSYS_FIG / "v16/fig2_huanghai_s20.svg",
        ERL_FIG / "v16/fig2_huanghai_s20",
        'text-anchor: middle" x="337.917937" y="277.767924" transform="rotate(-0 337.917937 277.767924)">P(A | cropland)</text>',
        f'text-anchor: start" x="303.5" y="277.767924">Visual regularity ({p_org_svg(5.0, 1.5)})</text>',
    ),
    (
        AGSYS_FIG / "v16/fig3_relation_s20.svg",
        ERL_FIG / "v16/fig3_relation_s20",
        ">Visual regularity score P(A | cropland)</text>",
        f">Visual regularity score ({p_org_svg(5.0, 1.5)})</text>",
    ),
    (
        AGSYS_FIG / "v16/fig5_consolidation_s20.svg",
        ERL_FIG / "v16/fig5_consolidation_s20",
        'text-anchor: end" x="85.159109" y="29.52029" transform="rotate(-0 85.159109 29.52029)">P(A | cropland)</text>',
        f'text-anchor: start" x="19.0" y="29.52029">Visual regularity ({p_org_svg(4.6, 1.4)})</text>',
    ),
]

for src_svg, dst_stem, old, new in JOBS:
    txt = src_svg.read_text(encoding="utf-8")
    assert old in txt, f"Target string not found in {src_svg}: {old}"
    patched = txt.replace(old, new, 1)
    assert "P(A | cropland)" not in patched, f"Leftover P(A | cropland) in {src_svg}"
    # In Figure 5a, distinguish Holm-adjusted p < 0.05 (filled purple: canopy variability & autumn peak-date SD)
    # from unadjusted-only p < 0.05 (open purple: P_org at y=27.154392 & autumn harvest-date SD at y=116.866392)
    if dst_stem.name == "fig5_consolidation_s20":
        for y_open in ("27.154392", "116.866392"):
            old_dot = f'y="{y_open}" style="fill: #6f5aa8; stroke: #6f5aa8"'
            new_dot = f'y="{y_open}" style="fill: #ffffff; stroke: #6f5aa8; stroke-width: 1.15"'
            assert old_dot in patched, f"Dot not found for y={y_open}"
            patched = patched.replace(old_dot, new_dot, 1)
    out_svg = dst_stem.with_suffix(".svg")
    out_svg.write_text(patched, encoding="utf-8")

    doc = fitz.open(str(out_svg))
    pdf_bytes = doc.convert_to_pdf()
    doc.close()
    out_pdf = dst_stem.with_suffix(".pdf")
    out_pdf.write_bytes(pdf_bytes)

    pdf_doc = fitz.open("pdf", pdf_bytes)
    pix = pdf_doc[0].get_pixmap(dpi=300, alpha=False)
    out_png = dst_stem.with_suffix(".png")
    pix.save(str(out_png))
    pdf_doc.close()
    print(f"OK: {out_png} ({pix.width}x{pix.height})")
