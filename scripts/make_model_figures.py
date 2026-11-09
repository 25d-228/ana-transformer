"""Draw editable SVG and PNG diagrams for the eight model variants.

Run from the project root. Python writes the SVGs; ImageMagick converts them
to PNGs. Each figure shows encoder attention and names the other attention
sites in its footer. Use --svg-only when ImageMagick is unavailable.
"""

from __future__ import annotations

import argparse
import html
import shutil
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures"
INK = "#172333"
MUTED = "#526377"
LINE = "#42536b"
BLUE = "#f0f5fb"
ROLE = "#e8efff"
POSITIVE = "#fff3dc"
GREEN = "#e7f6ee"
PURPLE = "#f1eaff"
STROKE = "#9aacbf"


@dataclass
class Box:
    x: float
    y: float
    width: float
    height: float

    @property
    def cx(self):
        return self.x + self.width / 2

    @property
    def bottom(self):
        return self.y + self.height

    @property
    def cy(self):
        return self.y + self.height / 2


class Diagram:
    def __init__(self, title, subtitle, *, width=1000):
        self.width = width
        self.parts = []
        self.text(width / 2, 42, title, size=28, bold=True)
        self.text(width / 2, 79, subtitle, size=18, color=MUTED)

    def text(self, x, y, value, *, size=19, bold=False, color=INK):
        weight = "bold" if bold else "normal"
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" text-anchor="middle" '
            f'font-family="DejaVu Sans" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">'
            f"{html.escape(value)}</text>"
        )

    def box(self, x, y, width, title, lines=(), *, fill=BLUE, size=19):
        title_size = min(22, size + 2)
        title_lines = textwrap.wrap(
            title,
            max(12, int((width - 34) / (title_size * 0.57))),
        )
        body_lines = []
        for line in lines:
            body_lines.extend(
                textwrap.wrap(
                    line,
                    max(12, int((width - 34) / (size * 0.54))),
                    break_long_words=False,
                )
                or [""]
            )
        height = 28 + 27 * len(title_lines) + 26 * len(body_lines)
        if body_lines:
            height += 8
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{width:g}" '
            f'height="{height:g}" rx="12" fill="{fill}" '
            f'stroke="{STROKE}" stroke-width="1.5"/>'
        )
        cursor = y + 30
        for line in title_lines:
            self.text(x + width / 2, cursor, line, size=title_size, bold=True)
            cursor += 27
        if body_lines:
            cursor += 5
        for line in body_lines:
            self.text(x + width / 2, cursor, line, size=size)
            cursor += 26
        return Box(x, y, width, height)

    def center(self, y, title, lines=(), **kwargs):
        return self.box(170, y, 660, title, lines, **kwargs)

    def path(self, points, *, dashed=False):
        command = "M" + " L".join(f"{x:g},{y:g}" for x, y in points)
        dash = ' stroke-dasharray="7 5"' if dashed else ""
        self.parts.append(
            f'<path d="{command}" fill="none" stroke="{LINE}" '
            f'stroke-width="2.5"{dash}/>'
        )
        x, y = points[-1]
        px, py = points[-2]
        if abs(y - py) > abs(x - px):
            direction = 1 if y > py else -1
            vertices = [
                (x, y),
                (x - 7, y - 13 * direction),
                (x + 7, y - 13 * direction),
            ]
        else:
            direction = 1 if x > px else -1
            vertices = [
                (x, y),
                (x - 13 * direction, y - 7),
                (x - 13 * direction, y + 7),
            ]
        self.parts.append(
            '<polygon points="'
            + " ".join(f"{a:g},{b:g}" for a, b in vertices)
            + f'" fill="{LINE}"/>'
        )

    def link(self, source, target):
        middle = (source.bottom + target.y) / 2
        self.path(
            [
                (source.cx, source.bottom),
                (source.cx, middle),
                (target.cx, middle),
                (target.cx, target.y),
            ]
        )

    def next(self, source, title, lines=(), **kwargs):
        target = self.center(source.bottom + 34, title, lines, **kwargs)
        self.link(source, target)
        return target

    def bypass(self, source, target, *, side="left"):
        if side == "left":
            self.path(
                [
                    (source.x, source.cy),
                    (28, source.cy),
                    (28, target.cy),
                    (target.x, target.cy),
                ],
                dashed=True,
            )
        else:
            self.path(
                [
                    (source.x + source.width, source.cy),
                    (972, source.cy),
                    (972, target.cy),
                    (target.x + target.width, target.cy),
                ],
                dashed=True,
            )

    def finish(self, source, notes):
        outputs = []
        y = source.bottom + 36
        for index, role in enumerate(("Q", "K", "V")):
            node = self.box(80 + 310 * index, y, 220, role, fill=GREEN)
            self.link(source, node)
            outputs.append(node)
        attention = self.center(
            max(node.bottom for node in outputs) + 38,
            "Ordinary multi-head attention",
            ["Q and K give attention weights; those weights combine V."],
            fill=GREEN,
        )
        for node in outputs:
            self.link(node, attention)
        output = self.next(attention, "Output projection W_O")
        y = output.bottom + 47
        for line in notes:
            for wrapped in textwrap.wrap(line, 94):
                self.text(500, y, wrapped, size=17, color=MUTED)
                y += 25
            y += 9
        self.text(
            500,
            y + 5,
            "Embedding, normalization, residual connections and FFNs are omitted.",
            size=15,
            color=MUTED,
        )
        return y + 40

    def save(self, path, height):
        path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{height:g}" viewBox="0 0 {self.width} {height:g}">\n'
            '<rect width="100%" height="100%" fill="#ffffff"/>\n'
            + "\n".join(self.parts)
            + "\n</svg>\n",
            encoding="utf-8",
        )


def token_input(diagram):
    return diagram.center(
        122,
        "Token features x",
        ["Input to one encoder attention block."],
    )


def role_boxes(diagram, source, title, lines, *, fill=ROLE):
    y = source.bottom + 38
    result = []
    for index, role in enumerate(("Q", "K", "V")):
        node = diagram.box(
            45 + 320 * index,
            y,
            270,
            title.format(role=role),
            [line.format(role=role) for line in lines],
            fill=fill,
            size=18,
        )
        diagram.link(source, node)
        result.append(node)
    return result


def merge(diagram, sources, title, lines=(), **kwargs):
    node = diagram.center(
        max(item.bottom for item in sources) + 36, title, lines, **kwargs
    )
    for item in sources:
        diagram.link(item, node)
    return node


def positive_preparation(diagram, source):
    y = source.bottom + 36
    first = diagram.box(
        70,
        y,
        400,
        "First positive representation",
        ["softplus(grouped features) + ε", "ε = 0.000001"],
        fill=POSITIVE,
        size=18,
    )
    second = diagram.box(
        530,
        y,
        400,
        "Second positive representation",
        ["softplus(−grouped features) + ε", "ε = 0.000001"],
        fill=POSITIVE,
        size=18,
    )
    diagram.link(source, first)
    diagram.link(source, second)
    return merge(
        diagram,
        [first, second],
        "Sort each quadraple and check both versions",
        [
            "Finite values with 0 < a < b ≤ c < d.",
            "An invalid group receives zero change.",
            "This preparation is shared by Q, K and V.",
        ],
        fill=POSITIVE,
        size=18,
    )


def hard_forms(diagram, source, *, both=False):
    return diagram.next(
        source,
        "For Q, K and V: choose one exact equivalent form",
        [
            "One of the eight forms for each role and quadraple.",
            "Apply the paired form to the second positive representation.",
            "Learn a positive scale for each of the eight forms; use the chosen one."
            if both
            else "Learn one common positive scale for the four entries.",
        ],
        fill=PURPLE if both else POSITIVE,
        size=18,
    )


def changes(diagram, source, *, richer=False):
    node = diagram.next(
        source,
        "Find the change in each positive version",
        [
            "After transformation minus before transformation.",
            "Restore each quadraple's original channel positions.",
        ],
        fill=GREEN,
    )
    if not richer:
        return diagram.next(
            node,
            "Subtract corresponding changes",
            ["First-version change − second-version change."],
            fill=GREEN,
        )
    left = diagram.box(
        70,
        node.bottom + 35,
        400,
        "Ordinary signed change",
        ["First change − second change"],
        fill=GREEN,
        size=18,
    )
    right = diagram.box(
        530,
        node.bottom + 35,
        400,
        "Additional learned combination",
        ["Join the two four-number changes.", "8 → 8 → 4, with GELU"],
        fill=PURPLE,
        size=18,
    )
    diagram.link(node, left)
    diagram.link(node, right)
    return merge(diagram, [left, right], "Add both changes", fill=GREEN)


def apply_strength(diagram, source, *, both=False):
    return diagram.next(
        source,
        "Learn a local strength for each quadraple"
        if both
        else "Apply the learned strength of each role",
        [
            "Multiply the signed change by that strength.",
            "Restore the full original channel order.",
        ],
        fill=PURPLE if both else BLUE,
    )


def ordinary_paths(diagram, source, *, original=None, post=False):
    y = source.bottom + 36
    if post:
        large = diagram.box(
            70,
            y,
            400,
            "Q/K/V channel scaling",
            ["Each role has its own learned scale vector."],
            size=18,
        )
        diagram.link(source, large)
    else:
        large = diagram.box(
            70,
            y,
            400,
            "Shared projection weights W_s",
            ["Project each adjusted role input with the same matrix."],
            size=18,
        )
        diagram.link(source, large)
    small = diagram.box(
        530,
        y,
        400,
        "Small Q/K/V branches",
        [
            "Three private Down → Up paths.",
            "Read the ORIGINAL input x." if post else "Read each ADJUSTED role input.",
            "Branch width = d / 8.",
        ],
        size=18,
    )
    if post:
        diagram.bypass(original, small, side="right")
    else:
        diagram.link(source, small)
        scaled = diagram.box(
            70,
            large.bottom + 30,
            400,
            "Q/K/V channel scaling",
            ["Each role has its own learned scale vector."],
            size=18,
        )
        diagram.link(large, scaled)
        large = scaled
    return merge(
        diagram,
        [large, small],
        "Add matching role outputs",
        ["Large Q path + small Q branch; likewise for K and V."],
        fill=GREEN,
    )


def original_transformer():
    diagram = Diagram(
        "Original Transformer",
        "Three independent large projection matrices",
    )
    original = token_input(diagram)
    roles = role_boxes(
        diagram,
        original,
        "{role} projection",
        ["Large matrix W_{role}"],
    )
    joined = merge(
        diagram,
        roles,
        "Three separately projected streams",
        fill=GREEN,
    )
    height = diagram.finish(
        joined,
        [
            "This pattern is used at every attention site.",
            "Cross-attention reads decoder features for Q and encoder output for K/V.",
        ],
    )
    return diagram, height


def shared_projection():
    diagram = Diagram(
        "Transformer with one projection",
        "One large projection, then three small role scalings",
    )
    original = token_input(diagram)
    projected = diagram.next(
        original,
        "One shared projection W_s",
        ["Projected features z"],
    )
    roles = role_boxes(
        diagram,
        projected,
        "{role} channel scaling",
        ["Private learned scale vector"],
    )
    joined = merge(diagram, roles, "Three role-specific streams", fill=GREEN)
    height = diagram.finish(
        joined,
        [
            "This pattern is used at every attention site.",
            "W_s is evaluated once per distinct input stream; its weights are shared.",
        ],
    )
    return diagram, height


def local_all_attention():
    diagram = Diagram(
        "Local (all attention)",
        "Shared projection first; role transformations afterward",
    )
    original = token_input(diagram)
    projected = diagram.next(
        original,
        "One shared projection W_s",
        ["Projected features z"],
    )
    grouped = diagram.next(
        projected,
        "Fixed groups of four neighbouring channels",
        ["The projected features can be positive or negative."],
    )
    roles = role_boxes(
        diagram,
        grouped,
        "{role}: mix eight forms",
        ["Predict soft mixture weights", "Apply a positive magnitude"],
    )
    changed = merge(
        diagram,
        roles,
        "Blend each role's change back into z",
        ["Then apply that role's learned channel scales."],
        fill=GREEN,
    )
    diagram.bypass(projected, changed)
    height = diagram.finish(
        changed,
        [
            "This soft form mixture is used at every attention site.",
            "One mixture is predicted per token and role, across its channel groups.",
            "No positivity conversion or ordering check is applied in this model.",
        ],
    )
    return diagram, height


def full_permutation():
    diagram = Diagram(
        "Full permutation",
        "Static full K/V permutations followed by token-dependent local mixing",
    )
    original = token_input(diagram)
    projected = diagram.next(
        original,
        "One shared projection W_s",
        ["Projected features z"],
    )
    roles = []
    y = projected.bottom + 38
    for index, role in enumerate(("Q", "K", "V")):
        lines = [
            "Keep the original channel order."
            if role == "Q"
            else "Apply a private static Beneš permutation.",
            "Group neighbouring channels into fours.",
            "Predict a soft mixture of the eight forms.",
            "Magnitude fixed at 1.",
            "Gate the local change; apply channel scales.",
        ]
        node = diagram.box(
            45 + 320 * index,
            y,
            270,
            f"{role} path",
            lines,
            fill=ROLE,
            size=18,
        )
        diagram.link(projected, node)
        roles.append(node)
    joined = merge(diagram, roles, "Three role-specific streams", fill=GREEN)
    height = diagram.finish(
        joined,
        [
            "The global K/V permutations are learned parameters shared across inputs.",
            "Hard Beneš switches avoid storing a dense d-by-d permutation matrix.",
            "Encoder: this module. Other sites: one shared projection.",
            "Local mixtures depend on the input. No positivity or order check.",
        ],
    )
    return diagram, height


def ordered_low_rank():
    diagram = Diagram(
        "Ordered low-rank (without analogy)",
        "Shared projection with ordinary private low-rank branches",
    )
    original = token_input(diagram)
    y = original.bottom + 38
    large = diagram.box(
        70,
        y,
        400,
        "One shared projection W_s",
        ["Projected features z"],
    )
    small = diagram.box(
        530,
        y,
        400,
        "Small Q/K/V branches",
        ["Original x → Down → Up", "Three private paths; width d / 8."],
        size=18,
    )
    diagram.link(original, large)
    diagram.link(original, small)
    scaled = diagram.box(
        70,
        large.bottom + 32,
        400,
        "Q/K/V channel scaling",
        ["Three private learned scale vectors."],
        size=18,
    )
    diagram.link(large, scaled)
    joined = merge(
        diagram,
        [scaled, small],
        "Add matching role outputs",
        ["Large Q path + small Q branch; likewise for K and V."],
        fill=GREEN,
    )
    height = diagram.finish(
        joined,
        [
            "This model has no positive representation, sorting, or analogy operation.",
            "Branches are used in encoder attention and decoder cross-attention.",
            "Decoder self-attention uses one shared projection with role scales.",
        ],
    )
    return diagram, height


def before_projection(*, adaptive=False):
    title = (
        "Adaptive ordered analogy"
        if adaptive
        else "Ordered analogy (before projection)"
    )
    diagram = Diagram(
        title,
        "Role-specific input changes come before the shared matrix",
    )
    original = token_input(diagram)
    grouped = diagram.next(
        original,
        "Input-dependent full Beneš grouping",
        [
            "Each token predicts its keep/swap switches.",
            "One grouping network is shared by Q, K and V.",
        ],
    )
    checked = positive_preparation(diagram, grouped)
    formed = hard_forms(diagram, checked, both=adaptive)
    delta = changes(diagram, formed)
    strength = apply_strength(diagram, delta, both=adaptive)
    adjusted = diagram.next(
        strength,
        "Add each role's change to the original x",
        ["Three adjusted feature vectors; these are not Q, K and V yet."],
        fill=GREEN,
    )
    diagram.bypass(original, adjusted)
    joined = ordinary_paths(diagram, adjusted)
    height = diagram.finish(
        joined,
        [
            "Encoder: diagram above. Cross-attention: ordinary low-rank branches.",
            "Decoder self-attention: one shared projection with role scales.",
            "Only the accepted positive form + common scale is locally preserving.",
            "Purple boxes mark the two adaptive predictors."
            if adaptive
            else "The same W_s weights are evaluated on three adjusted inputs.",
        ],
    )
    return diagram, height


def ordered_analogy():
    diagram = Diagram(
        "Ordered analogy",
        "Ordered analogy after projection with a nonlinear change combination",
    )
    original = token_input(diagram)
    projected = diagram.next(
        original,
        "One shared projection W_s",
        ["Projected features z"],
    )
    grouped = diagram.next(
        projected,
        "Input-dependent full Beneš grouping",
        [
            "Each token predicts its keep/swap switches.",
            "One grouping network is shared by Q, K and V.",
        ],
    )
    checked = positive_preparation(diagram, grouped)
    formed = hard_forms(diagram, checked)
    delta = changes(diagram, formed, richer=True)
    strength = apply_strength(diagram, delta)
    adjusted = diagram.next(
        strength,
        "Add each role's change to projected features z",
        ["The large W_s has already been evaluated."],
        fill=GREEN,
    )
    diagram.bypass(projected, adjusted)
    joined = ordinary_paths(diagram, adjusted, original=original, post=True)
    height = diagram.finish(
        joined,
        [
            "Encoder: diagram above. Cross-attention: ordinary low-rank branches.",
            "Decoder self-attention: one shared projection with role scales.",
            "Only the accepted positive form + common scale is locally preserving.",
            "The purple combination is an ordinary learned function of the changes.",
        ],
    )
    return diagram, height


MODELS = (
    ("transformer", original_transformer),
    ("shared_projection", shared_projection),
    ("local_all_attention", local_all_attention),
    ("full_permutation", full_permutation),
    ("ordered_analogy", ordered_analogy),
    ("ordered_low_rank", ordered_low_rank),
    ("ordered_analogy_before", before_projection),
    ("adaptive_ordered_analogy", lambda: before_projection(adaptive=True)),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--svg-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    converter = shutil.which("magick") or shutil.which("convert")
    if converter is None and not args.svg_only:
        parser.error("Install ImageMagick or use --svg-only")
    for name, factory in MODELS:
        diagram, height = factory()
        path = args.out / f"{name}.svg"
        diagram.save(path, height)
        if not args.svg_only:
            subprocess.run(
                [
                    converter,
                    "-background",
                    "white",
                    str(path),
                    str(path.with_suffix(".png")),
                ],
                check=True,
            )
        print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


if __name__ == "__main__":
    main()
