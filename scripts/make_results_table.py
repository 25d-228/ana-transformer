"""Render the recorded numbers without changing their precision or settings."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def score(cell: dict) -> str:
    return f"{cell['score']:.2f} ± {cell['interval']['half_width']:.2f}"


def size(cell: dict, full: dict) -> str:
    count = cell["parameters"]
    reduction = 100 * (1 - count / full["parameters"])
    suffix = f" (−{reduction:.1f}%)" if reduction else ""
    return f"{count / 1_000_000:.3f}M{suffix}"


def model_row(model: dict, values: list[str]) -> str:
    row = [model["label"], *values]
    if model["name"] not in {"transformer", "shared_projection"}:
        row = [f"**{value}**" for value in row]
    return "| " + " | ".join(row) + " |"


def main() -> None:
    source = ROOT / "results" / "table.json"
    report = json.loads(source.read_text(encoding="utf-8"))
    models = report["models"]
    full = models[0]["cells"]
    lines = [
        "# Results",
        "",
        "M means one million trainable parameters. Percentages show the reduction "
        "from the Original Transformer for that task.",
        "Bold rows identify our models.",
        "",
        "| Model | Multi30k size | EN→DE | EN→FR | EN→CS | IWSLT14 size | DE→EN |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        cells = model["cells"]
        values = [size(cells["multi30k_en_de"], full["multi30k_en_de"])]
        values += [
            score(cells[f"multi30k_en_{language}"]) for language in ("de", "fr", "cs")
        ]
        values += [
            size(cells["iwslt14_de_en"], full["iwslt14_de_en"]),
            score(cells["iwslt14_de_en"]),
        ]
        lines.append(model_row(model, values))
    lines += [
        "",
        "COGS reports exact match on the generalization split.",
        "",
        "| Model | COGS size | Exact match (%) |",
        "|---|---:|---:|",
    ]
    for model in models:
        cell = model["cells"]["cogs"]
        lines.append(model_row(model, [size(cell, full["cogs"]), score(cell)]))
    lines += [
        "",
        "Translation uses case-sensitive corpus BLEU with SacreBLEU's `13a` "
        "tokenizer and beam size 5. The ± value is half the width of a 95% "
        "percentile interval from 1,000 bootstrap samples of evaluation examples. "
        "The full bounds, exact counts, model dimensions, optimizer settings, "
        "checkpoint rule, and scored step are stored in [table.json](table.json).",
        "",
    ]
    markdown = "\n".join(lines)
    (ROOT / "results" / "table.md").write_text(markdown, encoding="utf-8")
    package = ROOT / "src" / "anatransformer"
    (package / "results.md").write_text(markdown, encoding="utf-8")
    (package / "results.json").write_text(
        source.read_text(encoding="utf-8"), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
