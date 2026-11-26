"""Display the notebook's numerical examples and inspect a trained encoder."""

import json
from pathlib import Path

import torch
from IPython.display import Markdown, display
from sacrebleu import sentence_bleu
from torch import Tensor

from ..metrics import Bleu
from ..models import Seq2SeqTransformer
from ..models.analogy import BeforeProjectionAnalogy
from ..tasks import Task
from ..tokenization import Tokenizer


def analogy_gap(values: Tensor, power: float) -> Tensor:
    """Return the difference between the two sums in the analogy condition."""
    a, b, c, d = values.log() if power == 0 else values.pow(power)
    return (a + d) - (b + c)


def format_values(values: Tensor) -> str:
    return "[" + ", ".join(f"{value:.2f}" for value in values.tolist()) + "]"


def _form_label(order: list[int]) -> str:
    a, b, c, d = ("abcd"[index] for index in order)
    return f"{a}:{b}::{c}:{d}"


def _bmatrix(values: Tensor) -> str:
    rows = [" & ".join(f"{value:g}" for value in row) for row in values.tolist()]
    return r"\begin{bmatrix}" + r" \\ ".join(rows) + r"\end{bmatrix}"


def show_scaled_form(
    matrix: Tensor, original: Tensor, reordered: Tensor, scale: float, scaled: Tensor
) -> None:
    """Typeset the two operations using the tensors from the example."""
    label = _form_label(matrix.argmax(dim=1).tolist())
    result = _bmatrix(reordered[:, None])
    display(
        Markdown(
            f"**Form `{label}`**\n\nPermutation\n\n$$\n"
            rf"{_bmatrix(matrix)} \times {_bmatrix(original[:, None])} = {result}"
            "\n$$\n\nPositive scaling\n\n$$\n"
            rf"{scale:g} \times {result} = {_bmatrix(scaled[:, None])}"
            "\n$$"
        )
    )


def sentence_score(prediction: str, reference: str) -> float:
    """Use the corpus tokenizer and effective n-gram order for one sentence."""
    return sentence_bleu(
        prediction,
        [reference],
        tokenize=Bleu().tokenize,
        smooth_method="exp",
        use_effective_order=True,
    ).score


def show_saved_translations(run_dir: Path, root: Path) -> list[dict[str, str]]:
    """Print the saved dry-run translations and return them for corpus scoring."""
    result = json.loads((run_dir / "results.json").read_text())
    examples = json.loads((run_dir / "dry-run.examples.json").read_text())
    print(f"Updates: {result['training']['steps_run']}")
    print(f"Compute time: {result['compute_seconds']:.2f} seconds")
    print(f"Saved run: {run_dir.relative_to(root)}\n")
    for example in examples:
        print("Source:    ", example["source"])
        print("Reference: ", example["reference"])
        print("Prediction:", example["prediction"])
        score = sentence_score(example["prediction"], example["reference"])
        print(f"Sentence BLEU: {score:.2f}\n")
    return examples


@torch.inference_mode()
def show_encoder_choices(
    model: Seq2SeqTransformer, tokenizer: Tokenizer, task: Task, sentence: str
) -> None:
    """Inspect the first eligible quadruple from an input token in encoder layer one."""
    projection = model.encoder[0].self_attention.projection
    if not isinstance(projection, BeforeProjectionAnalogy):
        print("This model has no ordered analogy module in the first encoder layer.")
        return

    device = next(model.parameters()).device
    source = torch.tensor(
        [tokenizer.encode(sentence, task.max_source_length)], device=device
    )
    captured = []
    hook = projection.preparation.register_forward_hook(
        lambda module, inputs, output: captured.append(output)
    )
    try:
        model.encode(source, (source != model.config.pad_id).long())
    finally:
        hook.remove()

    prepared = captured[0]
    choices = prepared.eligible[0, 1:-1].nonzero()  # Skip the start and end symbols.
    if not choices.numel():
        print(
            "This sentence has no eligible quadruple. Its analogy adjustment is zero."
        )
        return

    token, group = choices[0].tolist()
    index = (0, token + 1, group)
    before = prepared.positive[index]
    print("Token:", tokenizer.decode([source[0, token + 1].item()]))
    print("First positive representation:", format_values(before))
    print("Second positive representation:", format_values(prepared.negative[index]))

    rows = ["| Role | Chosen form | Common scale | Strength |", "|---|---|---:|---:|"]
    for role, change in projection.changes.items():
        logits = change.router(prepared.token_input).unsqueeze(-2)
        routes = (logits + change.local_router(prepared.local_input)).argmax(-1)
        permutation = change.permutations[routes[index]]
        scale = change.selected_magnitude(prepared, routes)[index].item()
        gains = change.correction_gain(prepared)
        strength = (gains if gains.ndim == 0 else gains[index]).item()
        label = _form_label(permutation.tolist())
        rows.append(f"| {role} | {label} | {scale:.4f} | {strength:.4f} |")
        print(
            f"{role} transformed first representation:",
            format_values(before[permutation] * scale),
        )
    display(Markdown("\n".join(rows)))
