"""Display the recorded scores and compare model size across translation tasks."""

import base64
import json
from importlib.resources import files
from xml.dom.minidom import parseString

BASELINES = {"transformer", "shared_projection"}


def read_records():
    """Return model results in the order used in the results table."""
    path = files("anatransformer").joinpath("results.json")
    results = json.loads(path.read_text(encoding="utf-8"))
    return {model["name"]: model for model in results["models"]}


def results_table(task):
    """Format a task's recorded scores and parameter counts for the notebook."""
    from IPython.display import Markdown

    models = read_records()
    baseline = models["transformer"]["cells"][task]
    rows = [
        f"### {task}: {baseline['metric']} (our models in bold)",
        "",
        "| Model | Parameters | Recorded score |",
        "|---|---:|---:|",
    ]
    for name, model in models.items():
        cell = model["cells"][task]
        size_change = 100 * (cell["parameters"] / baseline["parameters"] - 1)
        score_change = 100 * (cell["score"] / baseline["score"] - 1)
        percent = f"{score_change:+.2f}%" if score_change else "0.00%"
        fields = [
            model["label"],
            f"{cell['parameters'] / 1_000_000:.2f}M ({size_change:.2f}%)",
            f"{cell['score']:.2f} ± {cell['interval']['half_width']:.2f} ({percent})",
        ]
        if name not in BASELINES:
            fields = [f"**{field}**" for field in fields]
        rows.append("| " + " | ".join(fields) + " |")
    return Markdown("\n".join(rows))


def translation_figure(selected=""):
    """Display the TikZ scatter plot with optional labels for one model."""
    path = files(__package__).joinpath("translation_bleu.svg")
    document = parseString(path.read_bytes())
    layers = {
        group.getAttribute("id").removeprefix("values-"): group
        for group in document.getElementsByTagName("g")
        if group.getAttribute("id").startswith("values-")
    }
    if selected and selected not in layers:
        raise ValueError(f"Unknown model in the translation figure: {selected}")
    for name, group in layers.items():
        if name == selected:
            group.removeAttribute("display")
        else:
            group.parentNode.removeChild(group)
    svg = document.documentElement.toxml()

    # The HTML representation also works in readers that sanitize inline SVG.
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return {
        "image/svg+xml": svg,
        "text/html": f'<img alt="Relative BLEU and parameter reduction" '
        f'src="data:image/svg+xml;base64,{encoded}">',
    }


def show_translation_plot():
    """Display the chart and a menu to label a model's scores."""
    from IPython.display import display
    from ipywidgets import Dropdown

    options = [("None", "")] + [
        (model["label"], name) for name, model in read_records().items()
    ]
    selector = Dropdown(description="Show values", options=options, value="")
    display(selector)
    chart = display(translation_figure(), raw=True, display_id=True)

    def change_model(change):
        chart.update(translation_figure(change["new"]), raw=True)

    selector.observe(change_model, names="value")
