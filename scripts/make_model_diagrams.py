"""Build the paper figures and the graphics used in the methods notebook."""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from translation_plot_data import write_translation_points

ROOT = Path(__file__).resolve().parents[1]
DIAGRAMS = ROOT / "diagrams"
SOURCES = DIAGRAMS / "tikz"


def refresh_notebooks(png: Path, softplus: Path) -> None:
    """Keep the source readable and the saved notebook viewable on its own."""
    data = base64.b64encode(png.read_bytes()).decode("ascii")
    softplus_url = "data:image/svg+xml;base64," + base64.b64encode(
        softplus.read_bytes()
    ).decode("ascii")
    for name in ("methods", "methods_executed"):
        path = ROOT / "notebooks" / f"{name}.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cell = next(c for c in notebook["cells"] if c["id"] == "model-story")
        cell["attachments"][png.name]["image/png"] = data
        curve = next(c for c in notebook["cells"] if c["id"] == "softplus-examples")
        if name == "methods":
            curve_source = curve["source"]
        else:
            curve["source"] = [
                line.replace("../diagrams/svg/softplus.svg", softplus_url)
                for line in curve_source
            ]
        path.write_text(
            json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )


def run(command: list, work: Path, *, env: dict | None = None) -> None:
    result = subprocess.run(
        command,
        cwd=work,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode:
        raise SystemExit(result.stdout)


def build(output: Path, work: Path) -> None:
    # TeX reads the generated coordinates first, then the editable figure sources.
    env = os.environ.copy()
    env["TEXINPUTS"] = os.pathsep.join((".", str(SOURCES), env.get("TEXINPUTS", "")))
    points = work / "translation_points.inc"
    write_translation_points(ROOT / "results" / "table.json", points)
    publish = output == DIAGRAMS
    if publish:
        shutil.copyfile(points, SOURCES / points.name)
    pdf_dir = output / "pdf"
    svg_dir = output / "svg"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    svg_dir.mkdir(parents=True, exist_ok=True)
    options = ["-halt-on-error", "-interaction=nonstopmode"]

    for source in sorted(SOURCES.glob("*.tex")):
        name = source.stem
        run(["pdflatex", *options, source.name], work, env=env)
        pdf = work / f"{name}.pdf"
        pdf_target = (
            ROOT / "results" if name == "translation_bleu" and publish else pdf_dir
        )
        shutil.copyfile(pdf, pdf_target / pdf.name)

        if name == "softplus":
            run(
                [
                    "dvisvgm",
                    "--pdf",
                    "--no-fonts",
                    "--exact",
                    "--bbox=papersize",
                    "-o",
                    svg_dir / "softplus.svg",
                    pdf,
                ],
                work,
            )
        elif name == "translation_bleu":
            # The SVG contains one optional group of value labels per model.
            run(
                [
                    "latex",
                    *options,
                    "-jobname=translation_bleu",
                    r"\def\NotebookSVG{1}\input{translation_bleu.tex}",
                ],
                work,
                env=env,
            )
            svg_target = ROOT / "src/anatransformer/demo" if publish else svg_dir
            run(
                [
                    "dvisvgm",
                    "--no-fonts",
                    "--exact",
                    "--bbox=papersize",
                    "-o",
                    svg_target / "translation_bleu.svg",
                    work / "translation_bleu.dvi",
                ],
                work,
            )
        elif name == "adaptive_ordered_analogy" and publish:
            run(
                [
                    "pdftocairo",
                    "-png",
                    "-singlefile",
                    "-scale-to-x",
                    "680",
                    "-scale-to-y",
                    "-1",
                    pdf,
                    work / name,
                ],
                work,
            )
        print(name)
    if publish:
        refresh_notebooks(
            work / "adaptive_ordered_analogy.png", svg_dir / "softplus.svg"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DIAGRAMS)
    args = parser.parse_args()
    for tool in ("pdflatex", "latex", "pdftocairo", "dvisvgm"):
        if not shutil.which(tool):
            parser.error(f"{tool} is required to rebuild the figures")
    with TemporaryDirectory() as tmp:
        build(args.out.resolve(), Path(tmp))


if __name__ == "__main__":
    main()
