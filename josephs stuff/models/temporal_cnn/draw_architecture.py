"""Temporal CNN: draw the diagram of the network, architecture.png.

The left panel follows the three inputs through the history stack, the hall embedding, the join,
the timeline stack and the 1x1 output layer, with the tensor shape on every arrow. The right panel
shows one residual block (Bai, Kolter and Koltun (2018), arXiv:1803.01271, section 3.4).

The diagram is drawn from the design in the plan, not from the code in model.py: if the design
changes, change the labels here.

Run with:
  uv run python models/temporal_cnn/draw_architecture.py [output file]
Without an output file it writes architecture.png next to this script.
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, INK2, MUTED, SURFACE, AXIS = "#1f2328", "#4a5057", "#7a828a", "#fcfcfb", "#b9bdb9"
FILL = {"input": ("#ffffff", AXIS), "learned": ("#dce9f9", "#2a78d6"), "op": ("#efefec", MUTED), "output": ("#fde3d6", "#eb6834")}

fig, (ax, bx) = plt.subplots(1, 2, figsize=(17, 8.6), gridspec_kw={"width_ratios": [2.15, 1]}, facecolor=SURFACE)
for a in (ax, bx):
    a.set_facecolor(SURFACE); a.axis("off")

def box(a, x, y, w, h, text, kind, size=9.5):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                               facecolor=FILL[kind][0], edgecolor=FILL[kind][1], linewidth=1.6))
    a.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.35)

def arrow(a, p, q, label=None, dx=0.0, dy=0.0, ha="center", va="center"):
    a.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4, shrinkA=0, shrinkB=0))
    if label:
        a.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, label, ha=ha, va=va, fontsize=8.5, color=INK2, family="monospace")

# ---------------- left: the whole network ----------------
ax.set_xlim(0, 20.4); ax.set_ylim(0, 10)
ax.text(0.1, 9.65, "The temporal CNN: what goes in, what each part does, what comes out", fontsize=13, color=INK, va="center")
ax.text(0.1, 9.2, "B = forecasts in a batch   C = channels   E = hall embedding size   k = kernel size", fontsize=9, color=INK2, va="center")
TOP, MID, BOT = 7.3, 4.6, 1.9
box(ax, 1.6, TOP, 2.6, 1.25, "history\nwashers, dryers\nlast 9 marks", "input")
box(ax, 1.6, MID, 2.6, 1.0, "hall\nhall code", "input")
box(ax, 1.6, BOT, 2.6, 1.25, "future\n23 known features\nof each of 143 steps", "input")
box(ax, 5.9, TOP, 3.2, 1.5, "History stack\nhistory_levels\nresidual blocks\n2 → C, then C → C", "learned")
box(ax, 9.9, TOP, 2.3, 1.0, "take the\nlast step", "op")
box(ax, 5.9, MID, 3.2, 1.0, "Hall embedding\none vector per hall", "learned")
box(ax, 12.2, MID - 1.35, 2.7, 2.1, "repeat the two\nvectors along\n143 steps, then\nconcatenate\nalong channels", "op")
box(ax, 15.6, MID - 1.35, 2.9, 1.9, "Timeline stack\ntimeline_levels\nresidual blocks\n(23+C+E) → C,\nthen C → C", "learned")
box(ax, 18.6, MID - 1.35, 1.9, 1.2, "1x1\nconvolution\nC → 2", "learned")
box(ax, 18.3, BOT - 0.95, 3.6, 0.9, "forecast: washers, dryers\nno activation", "output", size=9)

arrow(ax, (2.9, TOP), (4.3, TOP), "[B, 2, 9]", dy=0.3)
arrow(ax, (7.5, TOP), (8.75, TOP), "[B, C, 9]", dy=0.3)
arrow(ax, (2.9, MID), (4.3, MID), "[B]", dy=0.3)
# vectors into the join
ax.plot([11.05, 12.2], [TOP, TOP], color=INK2, lw=1.4); arrow(ax, (12.2, TOP), (12.2, MID - 0.3), "[B, C]", dx=0.12, dy=0.9, ha="left")
ax.plot([7.5, 10.2], [MID, MID], color=INK2, lw=1.4); ax.plot([10.2, 10.2], [MID, MID - 0.9], color=INK2, lw=1.4)
arrow(ax, (10.2, MID - 0.9), (10.85, MID - 0.9)); ax.text(8.85, MID + 0.3, "[B, E]", ha="center", fontsize=8.5, color=INK2, family="monospace")
ax.plot([2.9, 10.2], [BOT, BOT], color=INK2, lw=1.4); ax.plot([10.2, 10.2], [BOT, MID - 1.8], color=INK2, lw=1.4)
arrow(ax, (10.2, MID - 1.8), (10.85, MID - 1.8)); ax.text(6.5, BOT + 0.3, "[B, 23, 143]", ha="center", fontsize=8.5, color=INK2, family="monospace")
arrow(ax, (13.55, MID - 1.35), (14.15, MID - 1.35)); ax.text(13.3, MID - 2.75, "[B, 23+C+E, 143]", ha="center", fontsize=8.5, color=INK2, family="monospace")
arrow(ax, (17.05, MID - 1.35), (17.65, MID - 1.35)); ax.text(17.35, MID - 2.75, "[B, C, 143]", ha="center", fontsize=8.5, color=INK2, family="monospace")
arrow(ax, (18.6, MID - 1.95), (18.6, BOT - 0.5), "[B, 2, 143]", dx=0.12, dy=-0.1, ha="left")

ax.text(5.9, TOP + 1.2, "dilation 1, 2, 4, ... ; the last step\nhas then seen all 9 marks", ha="center", fontsize=8.5, color=MUTED)
ax.text(15.6, MID + 0.15, "dilation 1, 2, 4, ... ; a step sees\nitself and earlier steps only", ha="center", fontsize=8.5, color=MUTED)
for i, (kind, name) in enumerate((("input", "given to the network"), ("learned", "has weights to learn"), ("op", "no weights"), ("output", "returned"))):
    box(ax, 1.0 + 4.4 * i, 0.25, 0.9, 0.36, "", kind); ax.text(1.6 + 4.4 * i, 0.25, name, va="center", fontsize=9, color=INK2)

# ---------------- right: one residual block ----------------
bx.set_xlim(0, 10); bx.set_ylim(0, 10)
bx.text(0.2, 9.65, "One residual block (block i, dilation d = 2^i)", fontsize=13, color=INK, va="center")
bx.text(0.2, 9.2, "Bai, Kolter and Koltun (2018), section 3.4, equation 3", fontsize=9, color=INK2, va="center")
X, W = 3.6, 5.6
ys = [7.5, 6.55, 5.6, 4.65, 3.7, 2.75]
labels = [("weight-norm Conv1d, kernel k, dilation d\nleft padding (k-1)·d, right end trimmed", "learned", 0.8), ("ReLU", "op", 0.5), ("spatial dropout", "op", 0.5),
          ("weight-norm Conv1d, kernel k, dilation d\nleft padding (k-1)·d, right end trimmed", "learned", 0.8), ("ReLU", "op", 0.5), ("spatial dropout", "op", 0.5)]
bx.text(X, 8.75, "x   [B, in, T]", ha="center", va="center", fontsize=9.5, color=INK, family="monospace")
prev = 8.55
for y, (t, kind, h) in zip(ys, labels):
    arrow(bx, (X, prev), (X, y + h / 2)); box(bx, X, y, W, h, t, kind, size=8.8); prev = y - h / 2
bx.text(X + W / 2 + 0.15, 2.2, "F(x)", fontsize=9.5, color=INK2, family="monospace", va="center")
arrow(bx, (X, prev), (X, 1.95))
box(bx, X, 1.65, 1.5, 0.6, "add", "op")
arrow(bx, (X, 1.35), (X, 1.0)); box(bx, X, 0.75, 1.5, 0.5, "ReLU", "op")
arrow(bx, (X, 0.5), (X, 0.12)); bx.text(X + 1.0, 0.2, "[B, out, T]", fontsize=9.5, color=INK, family="monospace", va="center")
# the residual path
R = 8.6
bx.plot([X + 1.4, R], [8.75, 8.75], color="#eb6834", lw=1.6); bx.plot([R, R], [8.75, 5.75], color="#eb6834", lw=1.6)
box(bx, R, 5.1, 2.3, 1.3, "1x1 Conv1d\nonly when\nin ≠ out", "learned", size=8.8)
bx.plot([R, R], [4.45, 1.65], color="#eb6834", lw=1.6)
bx.annotate("", xy=(X + 0.75, 1.65), xytext=(R, 1.65), arrowprops=dict(arrowstyle="-|>", color="#eb6834", lw=1.6, shrinkA=0, shrinkB=0))
bx.text(R + 0.15, 3.0, "the residual\nconnection:\nx itself", fontsize=8.8, color="#b3471d", va="center", ha="left")

fig.tight_layout()
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("architecture.png")
fig.savefig(out, dpi=140, facecolor=SURFACE)
print("saved", out)
