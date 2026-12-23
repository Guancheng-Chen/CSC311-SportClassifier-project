"""Draw the hand-drawn data-cleaning flowchart shown in README.md.

Run from the repository root:  python scripts/make_cleaning_flowchart.py
Every example answer in the picture is made up; the steps are the ones in src/clean.py and
src/features.py. Writes docs/figs/readme_cleaning_pipeline.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "figs" / "readme_cleaning_pipeline.png"
PAPER, INK, PENCIL = "#fffdf7", "#2b2a28", "#77736b"
YELLOW, PINK, BLUE, GREEN, LILAC, ORANGE = "#ffe98a", "#ffc4d0", "#bfe3ff", "#c9efc0", "#dccfff", "#ffd3a6"


def note(ax, x, y, w, h, colour, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2",
                                facecolor=colour, edgecolor=INK, linewidth=lw))


def text(ax, x, y, s, size=12, colour=INK, weight="normal", ha="center", **kw):
    ax.text(x, y, s, fontsize=size, color=colour, fontweight=weight, ha=ha, va="center", **kw)


def arrow(ax, x1, y1, x2, y2, colour=INK, lw=1.8):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=colour, lw=lw, shrinkA=0, shrinkB=0))


def before_after(ax, x, y, before, after, w=17.0):
    """One made-up example: what was typed, a small arrow, what the code makes of it."""
    text(ax, x + w / 2, y + 1.9, before, size=10.5, colour=PENCIL)
    arrow(ax, x + w / 2, y + 0.7, x + w / 2, y - 0.9, colour=PENCIL, lw=1.2)
    text(ax, x + w / 2, y - 2.3, after, size=11.5, weight="bold")


def station(ax, y, number, title, aside):
    ax.add_patch(plt.Circle((5.5, y), 2.6, facecolor=YELLOW, edgecolor=INK, linewidth=1.8))
    text(ax, 5.5, y - 0.1, str(number), size=17, weight="bold")
    text(ax, 10, y + 0.1, title, size=15.5, weight="bold", ha="left")
    text(ax, 96, y - 0.1, aside, size=10.5, colour=PENCIL, ha="right", style="italic")


def draw():
    with plt.xkcd(scale=0.8, length=120, randomness=2):
        plt.rcParams["font.family"] = ["Chalkboard SE", "Comic Sans MS", "DejaVu Sans"]
        fig, ax = plt.subplots(figsize=(11, 14.2))
        fig.patch.set_facecolor(PAPER)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 129)
        ax.axis("off")

        text(ax, 50, 125, "The journey of one messy survey answer", size=21, weight="bold")
        text(ax, 50, 121, "(every example below is made up - the steps are the real ones)", size=11.5, colour=PENCIL)

        # 0. what people actually type
        note(ax, 12, 108.5, 58, 8.5, YELLOW)
        text(ax, 41, 115.5, "what people actually type", size=11, colour=PENCIL)
        text(ax, 41, 113.0, '"  PIZZA  and Hot Dogs "        "idk"', size=12.5, weight="bold")
        text(ax, 41, 110.6, '"Strongly Agree"        "$20-50"', size=12.5, weight="bold")
        arrow(ax, 50, 107.6, 50, 104.6)

        # 1. tidy up
        station(ax, 101.5, 1, "Tidy up", "trim spaces, lower-case, straighten curly quotes")
        note(ax, 12, 90.5, 76, 7.3, BLUE)
        text(ax, 30, 94.2, '"  PIZZA  and Hot Dogs "', size=12, colour=PENCIL)
        arrow(ax, 46.5, 94.2, 54, 94.2)
        text(ax, 70, 94.2, "pizza and hot dogs", size=13, weight="bold")
        arrow(ax, 50, 89.6, 50, 86.6)

        # 2. shrugs
        station(ax, 83.5, 2, "Spot the shrugs", "a shrug is not an answer")
        note(ax, 12, 72.5, 76, 7.3, PINK)
        for i, s in enumerate(["idk", "n/a", "not sure", "- -", "no idea"]):
            ax.text(18 + i * 9.6, 76.2, s, fontsize=11, color=INK, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=PAPER, edgecolor=INK, linewidth=1.1))
        arrow(ax, 62.5, 76.2, 68, 76.2)
        text(ax, 78, 76.2, "missing", size=13, weight="bold")
        text(ax, 50, 70.2, "(but we keep a little flag that says you shrugged - sometimes that is a clue)",
             size=10.5, colour=PENCIL, style="italic")
        arrow(ax, 50, 68.6, 50, 65.6)

        # 3. each kind of answer gets its own desk
        station(ax, 62.5, 3, "Every kind of answer gets its own desk", "five desks, five sets of rules")
        desks = [("a number", GREEN, [("about 7", "7"), ("3-5", "4")]),
                 ("agree / disagree", LILAC, [("Strongly Agree", "5"), ("neutral", "3")]),
                 ("ticket price", ORANGE, [("$20-50", "35"), ("thirty dollars", "30")]),
                 ("pick-many", BLUE, [("Park, Gym, park", "gym + park"), ("(nothing ticked)", "none")]),
                 ("free text", YELLOW, [("hot dogs pls", "hot | dogs | pls"), ("go go GO!!", "go | go | go")])]
        for i, (name, colour, examples) in enumerate(desks):
            x = 2.5 + i * 19.4
            note(ax, x, 36.5, 17.4, 21.5, colour)
            text(ax, x + 8.7, 55.4, name, size=12.5, weight="bold")
            ax.plot([x + 2, x + 15.4], [53.5, 53.5], color=INK, lw=1.1)
            for j, (b, a) in enumerate(examples):
                before_after(ax, x + 0.2, 49.2 - j * 8.6, b, a)
        text(ax, 50, 33.8, 'the price desk is the busiest: "5k" is 5000, "not willing" is 0, "a couple hundred" is 200',
             size=10.5, colour=PENCIL, style="italic")
        arrow(ax, 50, 32.2, 50, 29.2)

        # 4. learn the scales
        station(ax, 26.2, 4, "Learn the scales", "from training rows only - no peeking")
        tiles = [("numbers", GREEN, "squash wild prices, fill gaps\nwith the median, one scale"),
                 ("pick-many", BLUE, "one 0 / 1 column\nfor every option"),
                 ("free text", YELLOW, "TF-IDF: rare words count more,\nup to 200 words a question")]
        for i, (name, colour, body) in enumerate(tiles):
            x = 4 + i * 31.5
            note(ax, x, 11.2, 28.5, 11.2, colour)
            text(ax, x + 14.25, 20.6, name, size=12.5, weight="bold")
            text(ax, x + 14.25, 14.9, body, size=10.5, linespacing=1.35)
        arrow(ax, 50, 10.2, 50, 7.4)

        # the end
        for i in range(26):
            ax.add_patch(plt.Rectangle((15 + i * 1.75, 3.6), 1.35, 2.3, edgecolor=INK, linewidth=0.9,
                                       facecolor=[GREEN, BLUE, YELLOW, PINK, LILAC, ORANGE][(i * 5) % 6]))
        text(ax, 15, 1.4, "529 tidy numbers per survey response", size=12, weight="bold", ha="left")
        arrow(ax, 62.5, 4.7, 68, 4.7)
        text(ax, 70, 4.7, "model", size=13.5, weight="bold", ha="left")
        arrow(ax, 78.5, 4.7, 83, 4.7)
        text(ax, 91, 4.7, "Baseball?\nBasketball?\nSoccer?", size=10.5, linespacing=1.25)

        # house rule, taped on at an angle
        ax.text(86, 112.5, "house rule:\nrows in = rows out.\nnobody gets dropped.", fontsize=10.5, color=INK,
                ha="center", va="center", rotation=-6, linespacing=1.4,
                bbox=dict(boxstyle="round,pad=0.5", facecolor=PINK, edgecolor=INK, linewidth=1.3))

        fig.savefig(OUT, dpi=170, facecolor=PAPER, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)
    print("wrote", OUT.relative_to(OUT.parents[2]))


if __name__ == "__main__":
    draw()
