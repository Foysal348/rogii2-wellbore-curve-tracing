"""Draws Write-up/figures/architecture.png (final solution: public 0.8545 pipeline + our mode-aware residual editor)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
W, H = 20, 11.2
fig, ax = plt.subplots(figsize=(W, H), dpi=110); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
INK, MUTED = "#1f2430", "#5b6170"
BLUE, BLUE_E = "#e8f0fb", "#3a6fb5"; GREEN, GREEN_E = "#e7f5ec", "#2e8a57"; SAND, SAND_E = "#fbf3e4", "#b07a1e"; GREY, GREY_E = "#f2f3f5", "#8a8f99"
def box(x, y, w, h, title, body, fc, ec, tsize=12.5, bsize=10.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec=ec, lw=1.8))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=tsize, weight="bold", color=INK, wrap=True)
    ax.text(x + w / 2, y + h - 0.78, body, ha="center", va="top", fontsize=bsize, color=MUTED, linespacing=1.35)
def arrow(x0, y0, x1, y1, color=INK, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=18, lw=1.8, color=color, connectionstyle=f"arc3,rad={rad}"))
ax.text(0.3, H - 0.35, "ROGII Wellbore curve tracing: final solution (private LB 0.8625, public 0.8555)", fontsize=19, weight="bold", color=INK, va="top")
ax.text(0.3, H - 0.95, "A = public pipeline by MatveyVarfolomeev (built on work by Simon Makumi and Moran Zavdi / Aeterna), reproduced bit for bit.   B = our residual editor on top of it.", fontsize=11.5, color=MUTED, va="top")
# Row A
ax.text(0.3, 9.55, "A. Baseline pipeline (public notebook, run unchanged)", fontsize=13.5, weight="bold", color=BLUE_E)
yA, hA = 7.0, 2.3
box(0.3, yA, 2.9, hA, "Scanned well log", "~1,500 px wide,\nup to 100,000+ px tall;\ncolour, binary or\npalette scans", GREY, GREY_E)
box(3.7, yA, 3.7, hA, "Encoder + detectors", "pixel-embedding tracing,\ncurve candidates per track,\nslab / selector / fields /\nseeds / sector graphs", BLUE, BLUE_E)
box(7.9, yA, 3.7, hA, "Selection and repair", "candidate selection,\nmap correction,\nnarrow-track specialist,\ndrop extra lines", BLUE, BLUE_E)
box(12.1, yA, 3.9, hA, "Trained editors + geometry", "edit utility, optical context,\nreselect + shift, calibration,\nsecond edit + short gaps,\npairwise choice + geometry", BLUE, BLUE_E)
box(16.5, yA, 3.2, hA, "Baseline curves", "public 0.8545\nprivate 0.8623\n\n(32 dev wells: 0.8663)", GREY, GREY_E)
for x0, x1 in [(3.2, 3.7), (7.4, 7.9), (11.6, 12.1), (16.0, 16.5)]: arrow(x0, yA + hA / 2, x1, yA + hA / 2)
# Row B
ax.text(0.3, 5.95, "B. Our residual editor (each 1,600-row window, label-free at test time)", fontsize=13.5, weight="bold", color=GREEN_E)
yB, hB = 2.85, 2.65
box(0.3, yB, 3.5, hB, "Candidate bank", "unused public candidates\n+ our curves: E7 U-Net maps\n-> colour-rows decoder\n(CR, CRR, CRE),\nE11 ConvNeXtV2 (FIN)", SAND, SAND_E)
box(4.3, yB, 3.1, hB, "Possible moves", "DELETE a baseline curve,\nADD a bank curve,\nREPLACE one by another\n(whole curves, inside\nthe window)", GREEN, GREEN_E)
box(7.9, yB, 3.2, hB, "101 features", "curve length, ink and map\nsupport, overlap with\nbaseline curves, position,\ncandidate source,\nimage mode", GREEN, GREEN_E)
box(11.6, yB, 3.6, hB, "LightGBM regressor", "target: exact change of the\nwindow's Curve-PQ score\n177 labelled b12 wells,\n297,961 moves, 5-fold\nOOF by well", GREEN, GREEN_E)
box(15.7, yB, 4.0, hB, "Mode-aware policy", "binary / palette scans:\nADD if gain > 0.05,\nREPLACE if gain > 0.02\ncolour scans: REPLACE > 0.02\nat most 1 move per window", GREEN, GREEN_E)
for x0, x1 in [(3.8, 4.3), (7.4, 7.9), (11.1, 11.6), (15.2, 15.7)]: arrow(x0, yB + hB / 2, x1, yB + hB / 2)
arrow(18.1, yA, 18.1, yB + hB + 0.05, color=GREY_E)     # baseline curves feed the editor
ax.text(18.25, (yA + yB + hB) / 2, "baseline curves\nper window", fontsize=10, color=MUTED, va="center")
# Output + validation
box(15.7, 0.25, 4.0, 2.05, "Final submission", "public 0.8555, private 0.8625\n(+0.0010 / +0.0002 over A)", "#e2f1e8", GREEN_E, tsize=13, bsize=11)
arrow(17.7, yB, 17.7, 2.3, color=GREEN_E)
box(0.3, 0.25, 15.0, 2.05, "Validation", "official Curve-PQ metric everywhere; data split by well id; 32 dev wells (b12) + out-of-fold on 177 training wells\n"
    "label oracles on the dev wells (upper limits): DELETE +0.023, ADD +0.021, any DELETE + ADD subset +0.058\n"
    "the learned editor recovers only a small part; its gain sits in binary / palette scans (38 % of test wells, 17 % of training wells)", GREY, GREY_E, tsize=12, bsize=10.3)
fig.savefig("Write-up/figures/architecture.png", bbox_inches="tight", facecolor="white"); print("saved")
