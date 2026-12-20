"""Render synthetic workspaces through GPUI and the production Windows GPU renderer."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def reader_fixture(directory: Path) -> Path:
    """Use the production PDFium worker, including its version and highlight checks."""
    from cephalon_core.services import pdf_preview

    pdf = directory / "fixture.pdf"
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Times-Roman"),
    })
    for number in range(1, 11):
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
        })
        stream = DecodedStreamObject()
        stream.set_data(f"""
            BT /F1 10 Tf 54 750 Td (MATERIALS SCIENCE    /    SYNTHETIC DATA) Tj
            486 0 Td ({number}) Tj ET
            54 736 m 558 736 l S
            BT /F1 24 Tf 54 687 Td (Thermal transport in thin films) Tj
            /F1 16 Tf 0 -62 Td (3. Results) Tj
            /F1 13 Tf 0 -30 Td (Samples were measured under identical conditions at room temperature.) Tj
            0 -30 Td (At 300 K, conductivity increased from 8.2 to 15.6 W/mK as film thickness) Tj
            0 -19 Td (increased from 50 to 200 nm.) Tj
            0 -31 Td (Two measurements alone cannot determine the scattering mechanism.) Tj
            /F1 11 Tf 0 -61 Td (TABLE 1    /    Conductivity by thickness) Tj
            6 -35 Td (Thickness) Tj 260 0 Td (Conductivity) Tj
            -260 -28 Td (50 nm) Tj 260 0 Td (8.2 W/mK) Tj
            -260 -28 Td (200 nm) Tj 260 0 Td (15.6 W/mK) Tj ET
            54 437 m 558 437 l S 54 409 m 558 409 l S 54 351 m 558 351 l S
        """.encode("ascii"))
        page.replace_contents(stream)
    writer.write(pdf)
    data = pdf_preview.render_worker(str(pdf), {
        "document_version": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "index_generation": "idx",
        "page_number": 4,
        "bounding_box": [49, 211, 482, 253],
    })
    page = directory / "page.png"
    page.write_bytes(data[pdf_preview._PREVIEW_HEADER.size:])
    return page


def compare(output: Path, baseline: Path) -> None:
    """Compare the entire set at the same display scale. No screenshots are rewritten."""
    actual = {p.name for p in output.glob("*.png")}
    expected = {p.name for p in baseline.glob("*.png")}
    if not expected or actual != expected:
        raise SystemExit(f"Snapshot set changed: {sorted(actual ^ expected)}")
    changes = []
    for name in sorted(expected):
        with Image.open(baseline / name) as old, Image.open(output / name) as new:
            if old.size != new.size:
                changes.append(f"{name} dimensions changed from {old.size} to {new.size}")
            elif old.tobytes() != new.tobytes():
                changes.append(f"{name} changed")
    if changes:
        raise SystemExit("\n".join(changes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new or empty directory for the PNG captures")
    parser.add_argument("--compare", type=Path, help="previous captures on the same Windows setup")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Choose an empty output directory to avoid overwriting other files.")
    with tempfile.TemporaryDirectory(prefix="cephalon-ui-") as scratch:
        page = reader_fixture(Path(scratch))
        draft = Path(scratch) / "report-recovery" / "draft.md"
        draft.parent.mkdir()
        draft.write_text(
            "# Thermal transport\n\nAt 300 K, conductivity increased with film thickness. [S1]\n\n"
            "## Limitations\n\nOnly two thicknesses were tested.", encoding="utf-8",
        )
        env = dict(os.environ, CEPHALON_VISUAL_DIR=str(output), CEPHALON_PREVIEW_FIXTURE=str(page))
        subprocess.run(
            ["cargo", "test", "--locked", "-j", "1", "capture_workbench", "--",
             "--ignored", "--test-threads=1", "--nocapture"],
            cwd=ROOT, env=env, check=True, timeout=900,
        )
    if not (output / "reader.png").exists():
        raise SystemExit("No Windows renderer output. Use a Windows desktop with Direct3D.")
    if args.compare:
        compare(output, args.compare)


if __name__ == "__main__":
    main()
