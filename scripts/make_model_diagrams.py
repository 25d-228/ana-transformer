"""Write short model diagrams to svg/ and png/ using Python and ImageMagick."""

from __future__ import annotations

import argparse
import html
import shutil
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "diagrams"
INK = "#172333"
MUTED = "#526377"
LINE = "#42536b"
BLUE = "#f0f5fb"
ROLE = "#e8efff"
POSITIVE = "#fff3dc"
GREEN = "#e7f6ee"
PURPLE = "#f1eaff"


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
    def __init__(self, title, subtitle):
        self.parts = []
        self.text(500, 42, title, size=28, bold=True)
        self.text(500, 76, subtitle, size=18, color=MUTED)

    def text(self, x, y, value, *, size=20, bold=False, color=INK):
        weight = "bold" if bold else "normal"
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" text-anchor="middle" '
            f'font-family="DejaVu Sans" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">'
            f"{html.escape(value)}</text>"
        )

    def box(self, x, y, width, title, lines=(), *, fill=BLUE):
        title_lines = textwrap.wrap(title, max(12, int((width - 34) / 12.5)))
        body_lines = []
        for line in lines:
            body_lines.extend(textwrap.wrap(line, int((width - 34) / 10.3)))
        height = 25 + 27 * len(title_lines) + 25 * len(body_lines)
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{width:g}" '
            f'height="{height:g}" rx="12" fill="{fill}" '
            'stroke="#9aacbf" stroke-width="1.5"/>'
        )
        cursor = y + 31
        for line in title_lines:
            self.text(x + width / 2, cursor, line, size=22, bold=True)
            cursor += 27
        for line in body_lines:
            self.text(x + width / 2, cursor, line, size=19)
            cursor += 25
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
                (x - 6, y - 12 * direction),
                (x + 6, y - 12 * direction),
            ]
        else:
            direction = 1 if x > px else -1
            vertices = [
                (x, y),
                (x - 12 * direction, y - 6),
                (x - 12 * direction, y + 6),
            ]
        points = " ".join(f"{a:g},{b:g}" for a, b in vertices)
        self.parts.append(f'<polygon points="{points}" fill="{LINE}"/>')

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
        target = self.center(source.bottom + 28, title, lines, **kwargs)
        self.link(source, target)
        return target

    def bypass(self, source, target, *, right=False):
        start = source.x + source.width if right else source.x
        end = target.x + target.width if right else target.x
        edge = 970 if right else 30
        self.path(
            [
                (start, source.cy),
                (edge, source.cy),
                (edge, target.cy),
                (end, target.cy),
            ],
            dashed=True,
        )

    def finish(self, sources, notes):
        if isinstance(sources, Box):
            sources = [sources]
        attention = self.center(
            max(node.bottom for node in sources) + 30,
            "Attention (Q, K, V)",
            fill=GREEN,
        )
        for source in sources:
            self.link(source, attention)
        output = self.next(attention, "Output projection")
        y = output.bottom + 38
        for note in notes:
            self.text(500, y, note, size=17, color=MUTED)
            y += 27
        return y + 14

    def save(self, path, height):
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="1000" '
            f'height="{height:g}" viewBox="0 0 1000 {height:g}">\n'
            '<rect width="100%" height="100%" fill="#ffffff"/>\n'
            + "\n".join(self.parts)
            + "\n</svg>\n",
            encoding="utf-8",
        )


def token_input(diagram):
    return diagram.center(110, "Input x")


def roles(diagram, source, titles, lines=()):
    nodes = []
    for index, title in enumerate(titles):
        node = diagram.box(
            45 + 320 * index, source.bottom + 30, 270, title, lines, fill=ROLE
        )
        diagram.link(source, node)
        nodes.append(node)
    return nodes


def merge(diagram, sources, title, lines=(), **kwargs):
    node = diagram.center(
        max(item.bottom for item in sources) + 30, title, lines, **kwargs
    )
    for source in sources:
        diagram.link(source, node)
    return node


def branches(diagram, source, *, original=None, after=False):
    y = source.bottom + 30
    large = diagram.box(
        70,
        y,
        400,
        "Q/K/V scales" if after else "Shared projection + scales",
        fill=BLUE,
    )
    small = diagram.box(
        530,
        y,
        400,
        "Small Q/K/V branches",
        ["Original input x" if after else "Same adjusted inputs"],
        fill=BLUE,
    )
    diagram.link(source, large)
    if after:
        diagram.bypass(original, small, right=True)
    else:
        diagram.link(source, small)
    return merge(diagram, [large, small], "Add by role", fill=GREEN)


def ordered_change(diagram, source, *, adaptive=False, nonlinear=False):
    grouped = diagram.next(
        source, "Group channels", ["Input-dependent Beneš permutation"]
    )
    checked = diagram.next(
        grouped,
        "Positive quadruples: sort + check",
        ["Two positive representations; 0 < a < b ≤ c < d"],
        fill=POSITIVE,
    )
    chosen = diagram.next(
        checked,
        "Q/K/V: choose 1 of 8 forms",
        ["8 candidate positive scales; 1 common scale"]
        if adaptive
        else ["One common positive scale per quadruple"],
        fill=PURPLE if adaptive else POSITIVE,
    )
    return diagram.next(
        chosen,
        "Combine changes + restore order",
        ["Nonlinear layer + learned strength"]
        if nonlinear
        else ["Input-dependent strength per quadruple"]
        if adaptive
        else ["Learned strength per Q/K/V role"],
        fill=PURPLE if adaptive or nonlinear else GREEN,
    )


def original_transformer():
    diagram = Diagram("Original Transformer", "Three separate projections")
    original = token_input(diagram)
    projected = roles(
        diagram, original, ("Q projection", "K projection", "V projection")
    )
    return diagram, diagram.finish(projected, ["Same design at every attention site."])


def shared_projection():
    diagram = Diagram(
        "Transformer with one projection", "One matrix shared by Q, K and V"
    )
    original = token_input(diagram)
    projected = diagram.next(original, "Shared projection")
    scaled = diagram.next(projected, "Separate Q/K/V scales", fill=ROLE)
    return diagram, diagram.finish(scaled, ["Same design at every attention site."])


def local_all_attention():
    diagram = Diagram("Local (all attention)", "Local changes after projection")
    original = token_input(diagram)
    projected = diagram.next(original, "Shared projection")
    mixed = diagram.next(
        projected,
        "Mix 8 forms per Q/K/V role",
        ["Groups of 4; weights depend on each token"],
        fill=ROLE,
    )
    scaled = diagram.next(mixed, "Blend with input + scale channels", fill=GREEN)
    diagram.bypass(projected, scaled)
    return diagram, diagram.finish(
        scaled, ["All attention sites. No positive or ordering check."]
    )


def full_permutation():
    diagram = Diagram("Full permutation", "Full shuffles, then local mixing")
    original = token_input(diagram)
    projected = diagram.next(original, "Shared projection")
    paths = roles(
        diagram, projected, ("Q: keep order", "K: Beneš shuffle", "V: Beneš shuffle")
    )
    mixed = merge(
        diagram,
        paths,
        "Mix 8 forms per Q/K/V role",
        ["Token-dependent weights; scale fixed at 1"],
        fill=ROLE,
    )
    scaled = diagram.next(mixed, "Blend + channel scales", fill=GREEN)
    return diagram, diagram.finish(
        scaled,
        [
            "Encoder only. Full shuffles are the same for every input.",
            "No positive or ordering check.",
        ],
    )


def ordered_low_rank():
    diagram = Diagram(
        "Ordered low-rank (without analogy)", "Shared projection with small branches"
    )
    original = token_input(diagram)
    y = original.bottom + 30
    large = diagram.box(70, y, 400, "Shared projection + scales")
    small = diagram.box(530, y, 400, "Small Q/K/V branches", ["Original input x"])
    diagram.link(original, large)
    diagram.link(original, small)
    joined = merge(diagram, [large, small], "Add by role", fill=GREEN)
    return diagram, diagram.finish(
        joined,
        [
            "Branches: encoder + cross-attention. Decoder self: shared.",
            "No analogy, positive conversion, or sorting.",
        ],
    )


def before_projection(*, adaptive=False):
    title = (
        "Adaptive ordered analogy"
        if adaptive
        else "Ordered analogy (before projection)"
    )
    diagram = Diagram(title, "Analogy changes before the shared projection")
    original = token_input(diagram)
    change = ordered_change(diagram, original, adaptive=adaptive)
    adjusted = diagram.next(change, "Add change to x for each role", fill=GREEN)
    diagram.bypass(original, adjusted)
    joined = branches(diagram, adjusted)
    return diagram, diagram.finish(
        joined,
        [
            "Encoder shown. Cross: small branches. Decoder self: shared.",
            "Form + scale preserve analogy within each quadruple.",
        ],
    )


def ordered_analogy():
    diagram = Diagram("Ordered analogy", "Analogy changes after the shared projection")
    original = token_input(diagram)
    projected = diagram.next(original, "Shared projection: z")
    change = ordered_change(diagram, projected, nonlinear=True)
    adjusted = diagram.next(change, "Add change to z for each role", fill=GREEN)
    diagram.bypass(projected, adjusted)
    joined = branches(diagram, adjusted, original=original, after=True)
    return diagram, diagram.finish(
        joined,
        [
            "Encoder shown. Cross: small branches. Decoder self: shared.",
            "Form + scale preserve analogy within each quadruple.",
        ],
    )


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
    svg_dir = args.out / "svg"
    png_dir = args.out / "png"
    converter = shutil.which("magick") or shutil.which("convert")
    if converter is None and not args.svg_only:
        parser.error("Install ImageMagick or use --svg-only")
    svg_dir.mkdir(parents=True, exist_ok=True)
    if not args.svg_only:
        png_dir.mkdir(parents=True, exist_ok=True)
    for name, factory in MODELS:
        diagram, height = factory()
        path = svg_dir / f"{name}.svg"
        diagram.save(path, height)
        if not args.svg_only:
            subprocess.run(
                [
                    converter,
                    "-background",
                    "white",
                    str(path),
                    str(png_dir / f"{name}.png"),
                ],
                check=True,
            )
        print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


if __name__ == "__main__":
    main()
