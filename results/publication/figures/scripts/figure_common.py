"""Shared vector-first utilities for the Scientific Reports Figure 1--5 rebuild.

All artwork is assembled on a single Matplotlib canvas.  Data marks, axes,
schematics and annotations therefore remain native vector elements in SVG/PDF;
PNG is a high-resolution review derivative only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib as mpl

# Select the headless backend before importing pyplot.  This keeps command-line
# builds deterministic on machines that also have interactive GUI backends.
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.table as mtable
import numpy as np
import pandas as pd

from public_provenance import (
    assert_public_provenance,
    neutralize_public_provenance,
    neutralize_public_provenance_object,
    public_provenance_path,
)


ROOT = Path(__file__).resolve().parents[4]
PUBLIC_PROVENANCE_HELPER = Path(__file__).resolve().with_name(
    "public_provenance.py"
)
DEFAULT_INPUT_ROOT = ROOT / "analysis" / "figures" / "panel_csv"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "publication" / "figures"

MM_PER_INCH = 25.4
FULL_WIDTH_MM = 183.0
MAX_HEIGHT_MM = 170.0
MIN_FONT_PT = 5.0

# Colour-blind-safe semantic palette.  Shape and line style always duplicate colour.
C = {
    "ink": "#171717",
    "grey": "#737373",
    "light_grey": "#D9DDE1",
    "pale_grey": "#F0F2F4",
    "blue": "#1769AA",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "teal": "#009E73",
    "purple": "#8C6BB1",
    "white": "#FFFFFF",
}


def configure_matplotlib() -> None:
    """Apply the common final-size typography and editable-vector settings."""
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 6.4,
        "axes.titlesize": 7.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 6.5,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "legend.fontsize": 5.8,
        "legend.frameon": False,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "lines.linewidth": 1.15,
        "lines.markersize": 4.0,
        "patch.linewidth": 0.65,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "paper-c-figures-v2",
    })


def mm(value: float) -> float:
    return value / MM_PER_INCH


def make_figure(height_mm: float) -> plt.Figure:
    if height_mm > MAX_HEIGHT_MM:
        raise ValueError(f"Figure height {height_mm} mm exceeds {MAX_HEIGHT_MM} mm")
    return plt.figure(figsize=(mm(FULL_WIDTH_MM), mm(height_mm)), constrained_layout=False)


def panel_label(ax, label: str, *, x: float = -0.12, y: float = 1.04) -> None:
    ax.text(x, y, label, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.0, fontweight="bold", color=C["ink"], clip_on=False)


def panel_title(ax, title: str, *, loc: str = "left") -> None:
    ax.set_title(title, loc=loc, pad=4.0, fontsize=7.0, fontweight="bold")


def clean_axis(ax) -> None:
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require_columns(frame: pd.DataFrame, columns: Sequence[str], *, label: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{label}: missing required columns: {missing}")


def require_finite(frame: pd.DataFrame, columns: Sequence[str], *, label: str) -> None:
    for col in columns:
        values = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{label}: non-finite values in {col}")


def read_csv(input_root: Path, filename: str, columns: Sequence[str]) -> tuple[pd.DataFrame, Path]:
    path = input_root / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    require_columns(frame, columns, label=filename)
    return frame, path


def write_source_data(parts: Sequence[tuple[str, Path, pd.DataFrame]], output_path: Path) -> None:
    """Write consumed rows with panel labels and stable public provenance aliases."""
    rows: list[pd.DataFrame] = []
    for panel, source_path, frame in parts:
        item = frame.copy()
        item.insert(
            0,
            "source_file",
            public_provenance_path(source_path.relative_to(ROOT)),
        )
        item.insert(0, "panel", panel)
        rows.append(item)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    public = neutralize_public_provenance(
        pd.concat(rows, ignore_index=True, sort=False)
    )
    assert_public_provenance(public, label=output_path.name)
    public.to_csv(output_path, index=False, lineterminator="\n")


def add_shared_legend(fig: plt.Figure, handles: Sequence, labels: Sequence[str], *,
                      y: float = 0.015, ncol: int | None = None) -> None:
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y),
               ncol=ncol or len(labels), handlelength=1.6, columnspacing=1.2,
               handletextpad=0.5, borderaxespad=0.0)


def _all_text_sizes(fig: plt.Figure) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    for text in fig.findobj(mpl.text.Text):
        if text.get_text().strip():
            out.append((float(text.get_fontsize()), text.get_text()[:80]))
    for table in fig.findobj(mtable.Table):
        for cell in table.get_celld().values():
            text = cell.get_text()
            if text.get_text().strip():
                out.append((float(text.get_fontsize()), "[table] " + text.get_text()[:70]))
    return out


def _pdf_page_mm(path: Path) -> tuple[float, float]:
    match = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
                      path.read_bytes())
    if not match:
        raise ValueError(f"Cannot read PDF MediaBox: {path}")
    x0, y0, x1, y1 = (float(value) for value in match.groups())
    return ((x1 - x0) / 72.0 * MM_PER_INCH,
            (y1 - y0) / 72.0 * MM_PER_INCH)


def _validate_svg(path: Path) -> dict[str, object]:
    root = ET.parse(path).getroot()
    image_nodes = [node for node in root.iter() if node.tag.endswith("image")]
    if image_nodes:
        raise AssertionError(f"{path.name}: raster <image> nodes found in vector master")
    text_nodes = [node for node in root.iter() if node.tag.endswith("text")]
    if not text_nodes:
        raise AssertionError(f"{path.name}: no editable SVG text nodes found")
    return {"svg_text_nodes": len(text_nodes), "svg_raster_image_nodes": 0}


def _assert_artist_bounds(fig: plt.Figure) -> None:
    """Reject visible text extending beyond the physical canvas."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    offenders: list[str] = []
    for text in fig.findobj(mpl.text.Text):
        if not text.get_visible() or not text.get_text().strip() or text.get_clip_on():
            continue
        try:
            box = text.get_window_extent(renderer)
        except Exception:
            continue
        if box.x0 < canvas.x0 - 2 or box.x1 > canvas.x1 + 2 or box.y0 < canvas.y0 - 2 or box.y1 > canvas.y1 + 2:
            offenders.append(text.get_text().replace("\n", " ")[:70])
    if offenders:
        raise AssertionError("Text outside canvas: " + "; ".join(offenders[:8]))


def save_bundle(fig: plt.Figure, *, stem: str, output_dir: Path,
                source_inputs: Iterable[Path], source_data_path: Path,
                script_path: Path, assertions: Mapping[str, object]) -> dict[str, Path]:
    """Save editable SVG/PDF and a 600-dpi review PNG, then write a hash manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifests").mkdir(parents=True, exist_ok=True)
    (output_dir / "source_data").mkdir(parents=True, exist_ok=True)

    widths = fig.get_size_inches() * MM_PER_INCH
    if not math.isclose(float(widths[0]), FULL_WIDTH_MM, abs_tol=0.02):
        raise AssertionError(f"{stem}: canvas width is {widths[0]:.3f} mm, expected {FULL_WIDTH_MM}")
    if float(widths[1]) > MAX_HEIGHT_MM + 0.02:
        raise AssertionError(f"{stem}: canvas height exceeds {MAX_HEIGHT_MM} mm")
    too_small = [(size, text) for size, text in _all_text_sizes(fig) if size < MIN_FONT_PT - 1e-6]
    if too_small:
        raise AssertionError(f"{stem}: text below {MIN_FONT_PT} pt: {too_small[:8]}")
    _assert_artist_bounds(fig)

    outputs = {ext: output_dir / f"{stem}.{ext}" for ext in ("pdf", "svg", "png")}
    fig.savefig(outputs["pdf"], format="pdf", metadata={
        "Title": stem, "Creator": "Matplotlib vector-first publication figure pipeline",
        "CreationDate": None, "ModDate": None,
    })
    fig.savefig(outputs["svg"], format="svg", metadata={
        "Title": stem, "Creator": "Matplotlib vector-first publication figure pipeline", "Date": None,
    })
    fig.savefig(outputs["png"], format="png", dpi=600, metadata={
        "Software": "Matplotlib vector-first publication figure pipeline",
    })
    plt.close(fig)

    pdf_w, pdf_h = _pdf_page_mm(outputs["pdf"])
    if not math.isclose(pdf_w, FULL_WIDTH_MM, abs_tol=0.10):
        raise AssertionError(f"{stem}: PDF width {pdf_w:.3f} mm != {FULL_WIDTH_MM} mm")
    if pdf_h > MAX_HEIGHT_MM + 0.10:
        raise AssertionError(f"{stem}: PDF height {pdf_h:.3f} mm exceeds {MAX_HEIGHT_MM} mm")
    svg_metrics = _validate_svg(outputs["svg"])

    input_rows = []
    for path in sorted({Path(p).resolve() for p in source_inputs}, key=lambda p: str(p).lower()):
        input_rows.append({
            "path": public_provenance_path(path.relative_to(ROOT)),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        })
    output_rows = []
    for ext, path in outputs.items():
        output_rows.append({"format": ext, "path": path.relative_to(ROOT).as_posix(),
                            "sha256": sha256_file(path), "bytes": path.stat().st_size})

    manifest = {
        "figure": stem,
        "generator": script_path.resolve().relative_to(ROOT).as_posix(),
        "generator_sha256": sha256_file(script_path),
        "shared_helper": Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "shared_helper_sha256": sha256_file(Path(__file__).resolve()),
        "provenance_helper": PUBLIC_PROVENANCE_HELPER.relative_to(ROOT).as_posix(),
        "provenance_helper_sha256": sha256_file(PUBLIC_PROVENANCE_HELPER),
        "source_data": source_data_path.resolve().relative_to(ROOT).as_posix(),
        "source_data_sha256": sha256_file(source_data_path),
        "inputs": input_rows,
        "outputs": output_rows,
        "canvas_mm": {"width": round(pdf_w, 3), "height": round(pdf_h, 3)},
        "minimum_font_pt": min(size for size, _ in _all_text_sizes_from_outputs_or_default(assertions)),
        "vector_contract": {
            "data_and_schematic_primitives": "native Matplotlib SVG/PDF vectors",
            "editable_svg_text": True,
            **svg_metrics,
        },
        "assertions": dict(assertions),
    }
    manifest = neutralize_public_provenance_object(manifest)
    manifest_path = output_dir / "manifests" / f"{stem}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {**outputs, "manifest": manifest_path}


def save_png_bundle(fig: plt.Figure, *, stem: str, output_dir: Path,
                    source_inputs: Iterable[Path], source_data_path: Path,
                    script_path: Path, assertions: Mapping[str, object]) -> dict[str, Path]:
    """Save a graph-only 600-dpi PNG and a hash-bound manifest.

    Graph-only Extended Data artwork is intentionally delivered as PNG per the
    requested package contract.  The same physical-canvas, typography and
    artist-bound checks used for vector bundles are applied before rasterizing.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifests").mkdir(parents=True, exist_ok=True)
    (output_dir / "source_data").mkdir(parents=True, exist_ok=True)

    dimensions = fig.get_size_inches() * MM_PER_INCH
    if not math.isclose(float(dimensions[0]), FULL_WIDTH_MM, abs_tol=0.02):
        raise AssertionError(f"{stem}: canvas width is {dimensions[0]:.3f} mm, expected {FULL_WIDTH_MM}")
    if float(dimensions[1]) > MAX_HEIGHT_MM + 0.02:
        raise AssertionError(f"{stem}: canvas height exceeds {MAX_HEIGHT_MM} mm")
    too_small = [(size, text) for size, text in _all_text_sizes(fig) if size < MIN_FONT_PT - 1e-6]
    if too_small:
        raise AssertionError(f"{stem}: text below {MIN_FONT_PT} pt: {too_small[:8]}")
    _assert_artist_bounds(fig)
    minimum_font = min((size for size, _ in _all_text_sizes(fig)), default=MIN_FONT_PT)

    output = output_dir / f"{stem}.png"
    fig.savefig(output, format="png", dpi=600, metadata={
        "Software": "Matplotlib graph-only publication figure pipeline",
    })
    plt.close(fig)

    input_rows = []
    for path in sorted({Path(p).resolve() for p in source_inputs}, key=lambda p: str(p).lower()):
        input_rows.append({
            "path": public_provenance_path(path.relative_to(ROOT)),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        })
    manifest = {
        "figure": stem,
        "generator": script_path.resolve().relative_to(ROOT).as_posix(),
        "generator_sha256": sha256_file(script_path),
        "shared_helper": Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "shared_helper_sha256": sha256_file(Path(__file__).resolve()),
        "provenance_helper": PUBLIC_PROVENANCE_HELPER.relative_to(ROOT).as_posix(),
        "provenance_helper_sha256": sha256_file(PUBLIC_PROVENANCE_HELPER),
        "source_data": source_data_path.resolve().relative_to(ROOT).as_posix(),
        "source_data_sha256": sha256_file(source_data_path),
        "inputs": input_rows,
        "outputs": [{
            "format": "png",
            "path": output.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(output),
            "bytes": output.stat().st_size,
        }],
        "canvas_mm": {
            "width": round(float(dimensions[0]), 3),
            "height": round(float(dimensions[1]), 3),
        },
        "minimum_font_pt": minimum_font,
        "render_contract": {
            "artwork_type": "graph-only",
            "delivery_format": "600-dpi PNG",
        },
        "assertions": dict(assertions),
    }
    manifest = neutralize_public_provenance_object(manifest)
    manifest_path = output_dir / "manifests" / f"{stem}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"png": output, "manifest": manifest_path}


def _all_text_sizes_from_outputs_or_default(assertions: Mapping[str, object]) -> list[tuple[float, str]]:
    """Manifest helper; scripts may provide an observed minimum, otherwise record the gate."""
    observed = assertions.get("minimum_font_pt_observed")
    value = float(observed) if observed is not None else MIN_FONT_PT
    return [(value, "minimum")]


def observed_min_font(fig: plt.Figure) -> float:
    sizes = [size for size, _ in _all_text_sizes(fig)]
    return min(sizes) if sizes else float("nan")


def common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT,
                        help="Directory containing the verified panel CSV files")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Figure output root")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate inputs and numerical contracts without writing outputs")
    return parser


configure_matplotlib()
