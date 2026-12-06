"""
bb_video.py
Animated explainer: Backtracking and Branch & Bound
                    (state-space trees and bounding function)

Requirements : pip install matplotlib numpy      (and FFmpeg installed on your system)
Run          : python bb_video.py                  -> bb_explainer.mp4
Quick preview: python bb_video.py --preview        -> low-res, 12 fps, faster to render
Single frame : python bb_video.py --frame 900      -> frame_900.png (to test a moment)
Chunked      : python bb_video.py --start 0 --end 480 --out part0.mp4   (join with ffmpeg)

Scenes (about 84 seconds):
  1. Title
  2. What a state-space tree is (levels, 2^n growth)
  3. Backtracking on a 0/1 knapsack tree (prune only infeasible nodes)
  4. The bounding function (fractional upper bound)
  5. Branch and Bound on the same tree (best-first, prune by bound)
  6. Backtracking on 4-Queens
  7. Node counts: full tree vs backtracking vs branch and bound
  8. Summary
The tree data is computed by the same algorithms as the C program (bb.c), so the numbers match.
Edit ITEMS, CAP, the colours or the SCENES durations to customise.
"""
import argparse
from functools import lru_cache
from fractions import Fraction
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import FancyBboxPatch, Rectangle

# ------------------------------------------------------------------ settings
NAVY, ORANGE, RED, GREEN, GRAY = "#1F3864", "#E07B00", "#B03030", "#2E7D32", "#6B6B6B"
GOLD, LIGHT = "#C9A100", "#EAF1FB"

ITEMS = [(4, 40), (7, 42), (5, 25), (3, 12)]      # (weight, value), sorted by value/weight
CAP = 10

SCENES = [("title", 4), ("sstree", 10), ("backtrack", 14), ("bound", 10),
          ("bnb", 14), ("queens", 14), ("compare", 10), ("summary", 8)]

# ------------------------------------------------------------------ algorithms
def bound(items, cap_total, level, w, v):
    """fractional upper bound: greedy fill, first item that does not fit is taken in part"""
    ub, cap = float(v), cap_total - w
    for wi, vi in items[level:]:
        if wi <= cap:
            cap -= wi
            ub += vi
        else:
            ub += vi * cap / wi
            break
    return ub


def backtracking_tree(items, cap_total):
    """same visiting order as bt() in bb.c; returns the list of nodes"""
    nodes, best = [], [0]
    n = len(items)

    def rec(level, w, v, parent, how, path):
        node = dict(id=len(nodes), parent=parent, level=level, how=how, w=w, v=v,
                    path=path, status="", newbest=False)
        nodes.append(node)
        if w > cap_total:
            node["status"] = "infeasible"
            return
        node["status"] = "leaf" if level == n else "expand"
        if v > best[0]:
            best[0] = v
            node["newbest"] = True
        if level == n:
            return
        rec(level + 1, w + items[level][0], v + items[level][1], node["id"], "include", path + [0])
        rec(level + 1, w, v, node["id"], "exclude", path + [1])

    rec(0, 0, 0, -1, "root", [])
    return nodes


def bnb_tree(items, cap_total):
    """same logic as branch_and_bound() in bb.c; returns (nodes, events)
    events = the order in which nodes were created, plus late-pruning of popped nodes"""
    n = len(items)
    root = dict(id=0, parent=-1, level=0, how="root", w=0, v=0, path=[], newbest=False,
                ub=bound(items, cap_total, 0, 0, 0), status="expand")
    nodes, live, best, events = [root], [root], 0, [("create", 0)]
    while live:
        b = 0
        for i in range(1, len(live)):
            if live[i]["ub"] > live[b]["ub"]:
                b = i
        cur = live[b]
        live[b] = live[-1]
        live.pop()
        if cur["ub"] <= best:
            cur["status"] = "pruned"
            events.append(("late", cur["id"]))
            continue
        if cur["level"] == n:
            continue
        for take in (1, 0):
            c = dict(cur)
            c.update(level=cur["level"] + 1, id=len(nodes), parent=cur["id"], newbest=False,
                     how="include" if take else "exclude",
                     path=cur["path"] + [0 if take else 1])
            if take:
                c["w"] += items[cur["level"]][0]
                c["v"] += items[cur["level"]][1]
            nodes.append(c)
            events.append(("create", c["id"]))
            if c["w"] > cap_total:
                c["status"] = "infeasible"
                continue
            if c["v"] > best:
                best = c["v"]
                c["newbest"] = True
            c["ub"] = bound(items, cap_total, c["level"], c["w"], c["v"])
            if c["level"] < n and c["ub"] <= best:
                c["status"] = "pruned"
                continue
            c["status"] = "leaf" if c["level"] == n else "expand"
            if c["level"] < n:
                live.append(c)
    return nodes, events


# ---- random instances (same LCG and tie-break as bb.c) ----
def make_instance(size, seed0):
    seed = seed0

    def rnd(lo, hi):
        nonlocal seed
        seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        return lo + ((seed >> 16) % (hi - lo + 1))

    its, total = [], 0
    for _ in range(size):
        w = rnd(10, 60)
        v = w + rnd(1, 20)
        its.append((w, v))
        total += w
    its.sort(key=lambda p: (-Fraction(p[1], p[0]), p[0], p[1]))
    return its, total // 2


@lru_cache(maxsize=None)
def scaling_data():
    """node counts for n = 8..20: (n, full tree, backtracking, branch and bound)"""
    rows = []
    for size in range(8, 21, 2):
        its, cap = make_instance(size, 2026 + size)
        bt = len(backtracking_tree(its, cap))
        bb, _ = bnb_tree(its, cap)
        rows.append((size, 2 ** (size + 1) - 1, bt, len(bb)))
    return rows


def queens_steps(nq=4):
    """every step of 4-queens backtracking until the first solution"""
    steps, placed = [], []

    def ok(r, c):
        return all(placed[i] != c and abs(placed[i] - c) != r - i for i in range(r))

    def rec(r):
        if r == nq:
            steps.append(dict(placed=list(placed), cell=None, kind="solution",
                              msg="solution found"))
            return True
        for c in range(nq):
            good = ok(r, c)
            steps.append(dict(placed=list(placed), cell=(r, c),
                              kind="place" if good else "prune",
                              msg=f"row {r + 1}, col {c + 1}: " + ("safe, place queen" if good else "attacked, prune")))
            if not good:
                continue
            placed.append(c)
            if rec(r + 1):
                return True
            placed.pop()
            steps.append(dict(placed=list(placed), cell=(r, c), kind="back",
                              msg=f"row {r + 2} has no safe column: backtrack"))
        return False

    rec(0)
    return steps


# ------------------------------------------------------------------ helpers
def clip(t, a, b):
    return float(np.clip((t - a) / (b - a), 0, 1))


def ease(p):
    return p * p * (3 - 2 * p)


def header(fig, text):
    fig.text(0.05, 0.93, text, fontsize=24, fontweight="bold", color=NAVY, va="center")
    fig.add_artist(Rectangle((0.05, 0.89), 0.90, 0.004, transform=fig.transFigure,
                             fc=NAVY, ec="none"))


def caption(fig, text, color=NAVY):
    fig.text(0.5, 0.06, text, fontsize=18, color=color, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.5", fc=LIGHT, ec=NAVY, lw=1))


def tree_axes(fig):
    ax = fig.add_axes((0.04, 0.17, 0.66, 0.68))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return ax


def node_xy(level, path, depth_levels=4):
    """position of a node: x from its path in the full binary tree, y from its level"""
    idx = 0
    for b in path:
        idx = idx * 2 + b
    x = 0.09 + 0.90 * (idx + 0.5) / (2 ** level)
    y = 0.90 - level * (0.80 / depth_levels)
    return x, y


def draw_box(ax, x, y, lines, ec, fc="white", alpha=1.0, w=0.052, h=0.105, fs=8.5, lw=2.2):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.002,rounding_size=0.01",
                                fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=3))
    ax.text(x, y, "\n".join(lines), ha="center", va="center", fontsize=fs,
            color=NAVY, alpha=alpha, zorder=4, linespacing=1.15)


def panel_line(fig, x, y, text, size=16, color=NAVY, alpha=1.0, **kw):
    fig.text(x, y, text, fontsize=size, color=color, alpha=alpha, **kw)


# ------------------------------------------------------------------ scenes
def scene_title(fig, t):
    a = ease(clip(t, 0.0, 0.35))
    b = ease(clip(t, 0.3, 0.65))
    fig.text(0.5, 0.64, "Backtracking and Branch & Bound", fontsize=42, fontweight="bold",
             color=NAVY, ha="center", alpha=a)
    fig.text(0.5, 0.52, "State-Space Trees and Bounding Function", fontsize=30,
             color=ORANGE, ha="center", alpha=b)
    fig.text(0.5, 0.38, "Design and Analysis of Algorithms", fontsize=20,
             color=GRAY, ha="center", alpha=b)
    fig.text(0.5, 0.32, "UPES, Dehradun  ·  School of Computer Science", fontsize=16,
             color=GRAY, ha="center", alpha=b)


def scene_sstree(fig, t):
    header(fig, "The state-space tree")
    ax = tree_axes(fig)
    depth = 3
    labels = ["start", "item 1", "item 2", "item 3"]
    for L in range(depth + 1):
        y = 0.90 - L * (0.80 / depth)
        ax.text(0.0, y, labels[L], fontsize=12, color=GRAY, va="center",
                alpha=ease(clip(t, 0.05 + 0.18 * L, 0.15 + 0.18 * L)))
    for L in range(depth + 1):
        a = ease(clip(t, 0.06 + 0.18 * L, 0.20 + 0.18 * L))
        if a <= 0:
            continue
        for idx in range(2 ** L):
            x = 0.12 + 0.86 * (idx + 0.5) / 2 ** L
            y = 0.90 - L * (0.80 / depth)
            if L > 0:
                px = 0.12 + 0.86 * ((idx // 2) + 0.5) / 2 ** (L - 1)
                py = 0.90 - (L - 1) * (0.80 / depth)
                col = GREEN if idx % 2 == 0 else GRAY
                ax.plot([px, x], [py - 0.035, y + 0.035], color=col, lw=2, alpha=a, zorder=1)
                if idx < 2 and L == 1 or (L == 2 and idx < 2):
                    ax.text((px + x) / 2 + (-0.02 if idx % 2 == 0 else 0.02), (py + y) / 2,
                            "take" if idx % 2 == 0 else "skip", fontsize=11, color=col,
                            ha="right" if idx % 2 == 0 else "left", alpha=a)
            ax.add_patch(plt.Circle((x, y), 0.032 if L < depth else 0.026, fc="white",
                                    ec=NAVY if L < depth else ORANGE, lw=2.4, alpha=a, zorder=3))
    fx = 0.73
    panel_line(fig, fx, 0.76, "What each node means", 17, NAVY, 1, fontweight="bold")
    panel_line(fig, fx, 0.69, "a partial choice of items", 15, NAVY, ease(clip(t, 0.15, 0.30)))
    panel_line(fig, fx, 0.62, "level k: items 1..k decided", 15, NAVY, ease(clip(t, 0.35, 0.50)))
    panel_line(fig, fx, 0.55, "leaf: one complete subset", 15, ORANGE, ease(clip(t, 0.55, 0.70)))
    panel_line(fig, fx, 0.42, r"$n=3\ \Rightarrow\ 2^3=8$ leaves", 17, NAVY, ease(clip(t, 0.65, 0.78)))
    panel_line(fig, fx, 0.34, r"$n=20\ \Rightarrow\ 2^{20}\approx 10^6$", 17, RED, ease(clip(t, 0.78, 0.90)))
    panel_line(fig, fx, 0.26, "too many to visit all", 15, RED, ease(clip(t, 0.84, 0.95)))
    caption(fig, "Every root-to-leaf path is one possible subset of items")


def draw_knapsack_tree(fig, ax, nodes, shown_until, t_of, t, with_ub=False, ghost=False):
    """draw nodes whose reveal time has passed; returns (count, best, last node)"""
    for L in range(5):
        y = 0.90 - L * 0.20
        ax.text(0.0, y, ["start", "item 1", "item 2", "item 3", "item 4"][L], fontsize=11,
                color=GRAY, va="center")
    if ghost:                                       # faint full tree, for comparison
        for L in range(5):
            for idx in range(2 ** L):
                x = 0.09 + 0.90 * (idx + 0.5) / 2 ** L
                ax.plot([x], [0.90 - L * 0.20], "o", color="#D5D5D5", ms=5, zorder=1)
    count, best, last = 0, 0, None
    for nd in nodes:
        a = ease(clip(t, t_of[nd["id"]], t_of[nd["id"]] + 0.025))
        if a <= 0:
            continue
        count += 1
        last = nd
        x, y = node_xy(nd["level"], nd["path"])
        if nd["parent"] >= 0:
            p = nodes[nd["parent"]]
            px, py = node_xy(p["level"], p["path"])
            ax.plot([px, x], [py - 0.05, y + 0.05], color="#9AA5B5", lw=1.6, alpha=a, zorder=1)
        st = nd["status"]
        has_late = nd.get("late_t") is not None
        late = has_late and t >= nd["late_t"]
        is_pruned = late or (st == "pruned" and not has_late)
        if st == "infeasible":
            ec, fc = RED, "#FBE4E4"
        elif is_pruned:
            ec, fc = GRAY, "#E3E3E3"
        elif nd["newbest"]:
            ec, fc = GOLD, "#FFF6CC"
        else:
            ec, fc = GREEN, "white"
        lines = [f"w={nd['w']}", f"v={nd['v']}"]
        if with_ub and st != "infeasible":
            lines.append(f"ub={nd['ub']:.0f}")
        h = 0.135 if with_ub else 0.105
        draw_box(ax, x, y, lines, ec, fc, a, h=h)
        if st == "infeasible":
            ax.text(x, y - 0.085, "✗", color=RED, fontsize=14, ha="center", va="center", alpha=a)
        elif is_pruned:
            ax.text(x, y - (0.095 if with_ub else 0.085), "pruned", color=GRAY, fontsize=8,
                    ha="center", va="center", alpha=a)
    for nd in nodes:
        if ease(clip(t, t_of[nd["id"]], t_of[nd["id"]] + 0.025)) > 0.5 and nd["newbest"]:
            best = max(best, nd["v"])
    return count, best, last


def legend_panel(fig, x, y):
    items = [(GREEN, "feasible, expanded"), (RED, "infeasible: w > W"),
             (GRAY, "pruned by bound"), (GOLD, "new best solution")]
    for i, (col, txt) in enumerate(items):
        fig.add_artist(Rectangle((x, y - i * 0.055), 0.016, 0.03, transform=fig.transFigure,
                                 fc="white", ec=col, lw=2.5))
        fig.text(x + 0.024, y - i * 0.055 + 0.015, txt, fontsize=12, color=NAVY, va="center")


def scene_backtrack(fig, t):
    header(fig, "Backtracking on the 0/1 knapsack tree")
    ax = tree_axes(fig)
    nodes = backtracking_tree(ITEMS, CAP)
    N = len(nodes)
    t_of = {nd["id"]: 0.05 + 0.80 * nd["id"] / N for nd in nodes}
    count, best, last = draw_knapsack_tree(fig, ax, nodes, N, t_of, t)

    fx = 0.73
    panel_line(fig, fx, 0.80, f"capacity W = {CAP}", 15, GRAY)
    panel_line(fig, fx, 0.74, "items (w, v):  (4,40) (7,42) (5,25) (3,12)", 11, GRAY)
    panel_line(fig, fx, 0.64, f"nodes generated:  {count} / 31", 17, NAVY, fontweight="bold")
    panel_line(fig, fx, 0.57, f"best value so far:  {best}", 17, GOLD, fontweight="bold")
    legend_panel(fig, fx, 0.44)
    if t < 0.05:
        caption(fig, "Depth-first search: take the item, then skip it")
    elif last is not None and last["status"] == "infeasible" and t < 0.90:
        caption(fig, "Weight exceeds W: reject this node and its whole subtree", RED)
    elif t < 0.90:
        caption(fig, "Depth-first search: take the item, then skip it")
    else:
        caption(fig, "23 of 31 nodes generated. Only infeasible nodes were pruned", GREEN)


def scene_bound(fig, t):
    header(fig, "The bounding function")
    ax = fig.add_axes((0.06, 0.30, 0.64, 0.48))
    ax.set_xlim(-0.3, 12.2)
    ax.set_ylim(0, 3)
    ax.axis("off")
    p1 = ease(clip(t, 0.08, 0.28))
    p2 = ease(clip(t, 0.35, 0.58))
    p3 = ease(clip(t, 0.58, 0.72))
    # capacity bar
    ax.add_patch(Rectangle((0, 1.2), 10, 0.9, fc="none", ec=NAVY, lw=3))
    for k in range(11):
        ax.plot([k, k], [1.1, 1.2], color=NAVY, lw=1.5)
        if k % 2 == 0:
            ax.text(k, 0.82, str(k), ha="center", fontsize=12, color=GRAY)
    ax.text(5, 0.35, "capacity  W = 10", ha="center", fontsize=14, color=GRAY)
    ax.add_patch(Rectangle((0, 1.2), 4 * p1, 0.9, fc=NAVY, ec="none", alpha=0.85))
    if p1 > 0.9:
        ax.text(2, 1.65, "item 1\nw=4, v=40", ha="center", va="center", color="white", fontsize=12)
    ax.add_patch(Rectangle((4, 1.2), 6 * p2, 0.9, fc=ORANGE, ec="none", alpha=0.9))
    if p2 > 0.9:
        ax.text(7, 1.65, "6/7 of item 2\nvalue 6/7 x 42 = 36", ha="center", va="center",
                color="white", fontsize=12)
        ax.add_patch(Rectangle((10, 1.2), 1.0, 0.9, fc="none", ec=RED, lw=2, ls="--"))
        ax.text(10.5, 2.4, "1 unit\nleft out", ha="center", color=RED, fontsize=11)
    ax.text(0, 2.75, "Root: nothing chosen yet, so fill the knapsack greedily by value / weight",
            fontsize=13, color=NAVY)

    fx = 0.73
    panel_line(fig, fx, 0.76, "Bounding function", 17, NAVY, 1, fontweight="bold")
    panel_line(fig, fx, 0.68, r"$ub=v+\sum v_i+\frac{cap}{w_k}\,v_k$", 18, NAVY, ease(clip(t, 0.05, 0.2)))
    panel_line(fig, fx, 0.58, r"$ub=40+36=76$", 22, ORANGE, p3)
    panel_line(fig, fx, 0.47, "true optimum = 65", 17, GREEN, ease(clip(t, 0.72, 0.84)))
    panel_line(fig, fx, 0.40, r"$65\leq 76$: never too small", 16, GREEN, ease(clip(t, 0.78, 0.90)))
    if t < 0.33:   caption(fig, "Take whole items in order of value per unit weight")
    elif t < 0.72: caption(fig, "The first item that does not fit is taken only in part", ORANGE)
    else:          caption(fig, "An optimistic estimate: no real completion can beat it", GREEN)


def scene_bnb(fig, t):
    header(fig, "Branch and Bound on the same tree")
    ax = tree_axes(fig)
    nodes, events = bnb_tree(ITEMS, CAP)
    E = len(events)
    t_of, late_nodes = {}, {}
    for k, (kind, nid) in enumerate(events):
        tk = 0.06 + 0.78 * k / E
        if kind == "create":
            t_of[nid] = tk
        else:
            late_nodes[nid] = tk
    for nd in nodes:
        nd["late_t"] = late_nodes.get(nd["id"])
    count, best, last = draw_knapsack_tree(fig, ax, nodes, len(nodes), t_of, t,
                                           with_ub=True, ghost=True)
    fx = 0.73
    panel_line(fig, fx, 0.80, "prune a node when  ub <= best", 14, GRAY)
    panel_line(fig, fx, 0.70, f"nodes generated:  {count} / 31", 17, NAVY, fontweight="bold")
    cur_best = 0
    for nd in nodes:
        if ease(clip(t, t_of[nd["id"]], t_of[nd["id"]] + 0.025)) > 0.5 and nd["newbest"]:
            cur_best = max(cur_best, nd["v"])
    panel_line(fig, fx, 0.63, f"best value so far:  {cur_best}", 17, GOLD, fontweight="bold")
    legend_panel(fig, fx, 0.50)
    if t < 0.06:
        caption(fig, "Always expand the live node with the largest bound")
    elif last is not None and last["status"] == "pruned" and last.get("late_t") is None and t < 0.90:
        caption(fig, "Bound <= best solution: cut the whole subtree", GRAY)
    elif last is not None and last["status"] == "infeasible" and t < 0.90:
        caption(fig, "Weight exceeds W: reject", RED)
    elif t < 0.86:
        caption(fig, "Always expand the live node with the largest bound")
    else:
        caption(fig, "Optimum 65 (items 1 and 3) found after only 9 of 31 nodes", GREEN)


def scene_queens(fig, t):
    header(fig, "Backtracking on 4-Queens")
    steps = queens_steps(4)
    N = len(steps)
    k = min(N - 1, int(clip(t, 0.04, 0.86) * N)) if t < 0.88 else N - 1
    st = steps[k]
    ax = fig.add_axes((0.08, 0.15, 0.38, 0.68))
    ax.set_xlim(0, 4)
    ax.set_ylim(4, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    for r in range(4):
        for c in range(4):
            ax.add_patch(Rectangle((c, r), 1, 1, fc="#F0D9B5" if (r + c) % 2 == 0 else "#B58863",
                                   ec="none"))
    for r, c in enumerate(st["placed"]):
        ax.text(c + 0.5, r + 0.55, "♛", fontsize=44, ha="center", va="center",
                color=GREEN if st["kind"] == "solution" else NAVY)
    if st["cell"] is not None:
        r, c = st["cell"]
        col = {"place": GREEN, "prune": RED, "back": ORANGE}[st["kind"]]
        ax.add_patch(Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, fc="none", ec=col, lw=5))
        if st["kind"] == "prune":
            ax.text(c + 0.5, r + 0.5, "✗", fontsize=40, color=RED, ha="center", va="center")
    for r in range(4):
        ax.text(-0.15, r + 0.5, f"row {r + 1}", fontsize=11, color=GRAY, ha="right", va="center")

    fx = 0.53
    panel_line(fig, fx, 0.78, f"step {k + 1} / {N}", 16, GRAY)
    col = {"place": GREEN, "prune": RED, "back": ORANGE, "solution": GREEN}[st["kind"]]
    panel_line(fig, fx, 0.68, st["msg"], 17, col, fontweight="bold")
    panel_line(fig, fx, 0.58, f"queens placed:  {len(st['placed'])}", 16, NAVY)
    prunes = sum(1 for s in steps[:k + 1] if s["kind"] == "prune")
    backs = sum(1 for s in steps[:k + 1] if s["kind"] == "back")
    panel_line(fig, fx, 0.51, f"squares pruned:  {prunes}", 16, RED)
    panel_line(fig, fx, 0.44, f"backtracks:  {backs}", 16, ORANGE)
    panel_line(fig, fx, 0.30, "Rule: no two queens share a column or a diagonal", 14, GRAY)
    panel_line(fig, fx, 0.24, "A conflict prunes every board that extends it", 14, GRAY)
    if st["kind"] == "solution":
        panel_line(fig, fx, 0.15, "solution: columns 2 4 1 3", 20, GREEN, fontweight="bold")
        caption(fig, "Solution found without ever trying 256 full boards", GREEN)
    elif st["kind"] == "prune":
        caption(fig, "Attacked square: prune, try the next column", RED)
    elif st["kind"] == "back":
        caption(fig, "Dead end: backtrack and move the previous queen", ORANGE)
    else:
        caption(fig, "Safe square: place the queen and go to the next row", GREEN)


def scene_compare(fig, t):
    header(fig, "How much of the tree is visited?")
    rows = scaling_data()
    # left: the 4-item example
    ax1 = fig.add_axes((0.08, 0.2, 0.30, 0.60))
    names = ["full\ntree", "back-\ntracking", "branch &\nbound"]
    vals, cols = [31, 23, 9], [GRAY, ORANGE, GREEN]
    for i, (nm, v, c) in enumerate(zip(names, vals, cols)):
        p = ease(clip(t, 0.05 + 0.1 * i, 0.25 + 0.1 * i))
        ax1.bar(i, v * p, color=c, width=0.65)
        if p > 0.95:
            ax1.text(i, v + 0.8, str(v), ha="center", fontsize=15, fontweight="bold", color=c)
    ax1.set_xticks(range(3))
    ax1.set_xticklabels(names, fontsize=12)
    ax1.set_ylim(0, 36)
    ax1.set_title("4-item example: nodes generated", fontsize=13, color=NAVY)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
    # right: growth with n
    ax2 = fig.add_axes((0.52, 0.2, 0.43, 0.60))
    ax2.set_yscale("log")
    ax2.set_xlim(7, 21)
    ax2.set_ylim(20, 4e6)
    ax2.grid(True, color="#DDDDDD", lw=0.8, which="major")
    ax2.set_xlabel("number of items  n", fontsize=13)
    ax2.set_title("random instances: nodes generated (log scale)", fontsize=13, color=NAVY)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    p = ease(clip(t, 0.45, 0.90))
    k = max(1, int(round(p * len(rows)))) if p > 0 else 0
    ns = [r[0] for r in rows]
    for j, (lab, col) in enumerate([("full tree", GRAY), ("backtracking", ORANGE), ("branch & bound", GREEN)]):
        ys = [r[j + 1] for r in rows]
        ax2.plot(ns[:k], ys[:k], "o-", color=col, lw=3, ms=7, label=lab)
    if k > 0:
        ax2.legend(loc="upper left", fontsize=12, frameon=False)
    last = rows[-1]
    if t < 0.45:
        caption(fig, "A bounding function prunes far more than feasibility alone")
    elif t < 0.90:
        caption(fig, "The gap grows with n", NAVY)
    else:
        caption(fig, f"At n = {last[0]}:  {last[1]:,}  vs  {last[2]:,}  vs  {last[3]}  nodes", GREEN)


def scene_summary(fig, t):
    header(fig, "Summary")
    ax = fig.add_axes((0.05, 0.15, 0.90, 0.70))
    ax.axis("off")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    boxes = [("State-space tree", "every partial choice is a node",
              "root to leaf = one candidate", "pruning cuts a whole subtree", NAVY),
             ("Backtracking", "depth-first search",
              "prune when a constraint fails", "finds feasible solutions", ORANGE),
             ("Branch & Bound", "best-first + bounding function",
              "prune when bound <= best so far", "finds the optimum", GREEN)]
    for i, (name, l1, l2, l3, col) in enumerate(boxes):
        a = ease(clip(t, 0.05 + i * 0.2, 0.30 + i * 0.2))
        ax.add_patch(FancyBboxPatch((i + 0.05, 0.22), 0.90, 0.70,
                                    boxstyle="round,pad=0.02,rounding_size=0.05",
                                    fc="white", ec=col, lw=3, alpha=a))
        ax.text(i + 0.5, 0.80, name, color=col, fontsize=22, ha="center", fontweight="bold", alpha=a)
        ax.text(i + 0.5, 0.62, l1, color=GRAY, fontsize=13, ha="center", alpha=a)
        ax.text(i + 0.5, 0.48, l2, color=NAVY, fontsize=13, ha="center", alpha=a)
        ax.text(i + 0.5, 0.34, l3, color=col, fontsize=13, ha="center", alpha=a)
    fig.text(0.5, 0.09, r"pruned node $\Rightarrow$ its entire subtree is skipped",
             fontsize=22, color=NAVY, ha="center", alpha=ease(clip(t, 0.75, 0.95)))


DISPATCH = {"title": scene_title, "sstree": scene_sstree, "backtrack": scene_backtrack,
            "bound": scene_bound, "bnb": scene_bnb, "queens": scene_queens,
            "compare": scene_compare, "summary": scene_summary}

# ------------------------------------------------------------------ rendering
def build_frame(fig, fps, idx):
    sec = idx / fps
    start = 0
    for name, dur in SCENES:
        if sec < start + dur or name == SCENES[-1][0]:
            t = min((sec - start) / dur, 1.0)
            fig.clf()
            fig.patch.set_facecolor("white")
            DISPATCH[name](fig, t)
            last = name == SCENES[-1][0]
            fade = max(1 - ease(clip(t, 0, 0.04)),
                       0 if last else ease(clip(t, 0.96, 1.0)) * 0.9)
            if fade > 0.01:
                fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, fc="white",
                                         ec="none", alpha=fade, zorder=100))
            return
        start += dur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="fast low-resolution render")
    ap.add_argument("--frame", type=int, help="save one frame as PNG and exit")
    ap.add_argument("--out", default="bb_explainer.mp4")
    ap.add_argument("--start", type=int, default=0, help="first frame (chunked rendering)")
    ap.add_argument("--end", type=int, default=None, help="last frame, exclusive")
    args = ap.parse_args()

    fps = 12 if args.preview else 30
    dpi = 60 if args.preview else 100
    total = int(sum(d for _, d in SCENES) * fps)
    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi)

    if args.frame is not None:
        build_frame(fig, 30, args.frame)
        fig.savefig(f"frame_{args.frame}.png", dpi=100)
        print(f"saved frame_{args.frame}.png")
        return

    writer = FFMpegWriter(fps=fps, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    with writer.saving(fig, args.out, dpi):
        for i in range(args.start, args.end if args.end is not None else total):
            build_frame(fig, fps, i)
            writer.grab_frame()
            if i % (fps * 5) == 0:
                print(f"  {i / total:5.1%} rendered", flush=True)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
