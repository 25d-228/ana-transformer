"""Write the coordinates for the translation BLEU figure from the recorded results."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "multi30k_en_de": "EnDe",
    "multi30k_en_fr": "EnFr",
    "multi30k_en_cs": "EnCs",
    "iwslt14_de_en": "DeEn",
}


def write_translation_points(results_path: Path, output: Path) -> None:
    """Write each model's parameter reduction, relative BLEU and label position."""
    models = json.loads(results_path.read_text(encoding="utf-8"))["models"]
    original = next(
        model["cells"] for model in models if model["name"] == "transformer"
    )
    lines = ["% Generated from results/table.json by scripts/translation_plot_data.py."]
    for model in models:
        lines.append(rf"\modeldata{{{model['name']}}}{{{model['label']}}}{{%")
        if model["name"] != "transformer":
            points = []
            for task, pair in TASKS.items():
                cell = model["cells"][task]
                reduction = 100 * (
                    1 - cell["parameters"] / original[task]["parameters"]
                )
                relative_bleu = 100 * cell["score"] / original[task]["score"]
                points.append((pair, reduction, relative_bleu))

            # Offset only the labels where the three Multi30k points share an x value.
            heights = {}
            for pair, x, y in sorted(points, key=lambda point: point[2]):
                height = max(y, heights.get(x, float("-inf")) + 0.43)
                heights[x] = height
                lines.append(
                    rf"  \point{{{pair}}}{{{x:.8f}}}{{{y:.8f}}}{{{height:.8f}}}"
                    rf"{{{y:.2f}}}%"
                )
        lines.append("}")
    lines.append(r"\def\modellist{" + ",".join(m["name"] for m in models) + "}")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_translation_points(
        ROOT / "results" / "table.json",
        ROOT / "diagrams" / "tikz" / "translation_points.inc",
    )
