"""Render the TikZ diagrams as SVG and PNG. Refresh the notebook figure."""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DIAGRAMS = ROOT / "diagrams"
SOURCES = DIAGRAMS / "tikz"
NOTEBOOK_FIGURE = "adaptive_ordered_analogy"


def embed_in_notebooks(png: Path) -> None:
    """Keep the figure visible when either notebook is opened on its own."""
    data = base64.b64encode(png.read_bytes()).decode("ascii")
    for name in ("ana_transformer_demo", "ana_transformer_demo_executed"):
        path = ROOT / "notebooks" / f"{name}.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cell = next(
            c for c in notebook["cells"] if png.name in c.get("attachments", {})
        )
        cell["attachments"][png.name]["image/png"] = data
        path.write_text(
            json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DIAGRAMS)
    parser.add_argument("--svg-only", action="store_true")
    args = parser.parse_args()
    for tool in ("pdflatex", "pdftocairo"):
        if not shutil.which(tool):
            parser.error(f"{tool} is required to build model diagrams")

    output = args.out.resolve()
    (output / "svg").mkdir(parents=True, exist_ok=True)
    if not args.svg_only:
        (output / "png").mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory() as tmp:
        for source in sorted(SOURCES.glob("*.tex")):
            name = source.stem
            latex = subprocess.run(
                [
                    "pdflatex",
                    "-halt-on-error",
                    "-interaction=nonstopmode",
                    f"-output-directory={tmp}",
                    source.name,
                ],
                cwd=SOURCES,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if latex.returncode:
                raise SystemExit(latex.stdout)
            pdf = Path(tmp) / f"{name}.pdf"
            subprocess.run(
                ["pdftocairo", "-svg", pdf, output / "svg" / f"{name}.svg"],
                check=True,
            )
            if not args.svg_only:
                render = ["pdftocairo", "-png", "-singlefile"]
                subprocess.run(
                    [*render, "-r", "225", pdf, output / "png" / name], check=True
                )
                if name == NOTEBOOK_FIGURE and output == DIAGRAMS:
                    # Markdown attachments display at their natural pixel width.
                    preview = Path(tmp) / name
                    subprocess.run(
                        [
                            *render,
                            "-scale-to-x",
                            "500",
                            "-scale-to-y",
                            "-1",
                            pdf,
                            preview,
                        ],
                        check=True,
                    )
                    embed_in_notebooks(preview.with_suffix(".png"))
            print(name)


if __name__ == "__main__":
    main()
