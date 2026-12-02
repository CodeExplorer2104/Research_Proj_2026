#!/usr/bin/env python3
"""
Draw which squares each search method checked on ONE trip, side by side.

Run:
    python visualize.py              # picks the trip where A* checked the most squares
    python visualize.py --trip 12    # draw trip number 12 (0-99, same trips as grid_search.py)
    python visualize.py --all-trips  # print every trip's A* count, to help you choose

Saves a picture to figures/trip_<number>.png

It uses the SAME map, trips and search code as grid_search.py, so the
picture always matches the numbers in your results table.

Colours
    dark grey = wall      purple = squares the method checked
    green     = the route  orange = start      yellow = goal
"""

import argparse
import os
import random

import matplotlib
matplotlib.use("Agg")                    # save to a file; no window needed
import matplotlib.pyplot as plt
import numpy as np

import grid_search as gs

# Which methods to draw, in order: (label, function that runs it with a trace)
METHODS = [
    ("Dijkstra",       lambda adj, w, s, t, tr: gs.dijkstra(adj, s, t, trace=tr)[0].get(t, gs.INF)),
    ("A*",             lambda adj, w, s, t, tr: gs.astar(adj, w, s, t, 1.0, gs.CONNECTIVITY, trace=tr)[0]),
    ("Weighted A* (w=2)", lambda adj, w, s, t, tr: gs.astar(adj, w, s, t, 2.0, gs.CONNECTIVITY, trace=tr)[0]),
    ("Greedy",         lambda adj, w, s, t, tr: gs.greedy(adj, w, s, t, gs.CONNECTIVITY, trace=tr)[0]),
]

# RGB colours (0-1)
FREE   = (0.97, 0.97, 0.96)
WALL   = (0.30, 0.30, 0.29)
CHECK  = (0.69, 0.66, 0.93)
ROUTE  = (0.11, 0.62, 0.46)
START  = (0.85, 0.35, 0.19)
GOAL   = (0.93, 0.62, 0.15)


def route_from(trace, start, goal):
    """Walk back from the goal using the 'parent' links to get the route."""
    parent = trace.get("parent", {})
    if goal != start and goal not in parent:
        return []
    path, k = [goal], goal
    while k != start:
        k = parent[k]
        path.append(k)
    return path


def picture(grid, order, path, start, goal):
    """Turn the map + checked squares + route into a colour image."""
    img = np.empty((grid.h, grid.w, 3))
    pas = np.array(grid.passable).reshape(grid.h, grid.w)
    img[pas] = FREE
    img[~pas] = WALL
    for i in order:
        img[i // grid.w, i % grid.w] = CHECK
    for i in path:
        img[i // grid.w, i % grid.w] = ROUTE
    return img


def main():
    ap = argparse.ArgumentParser(description="Draw the squares each method checked on one trip.")
    ap.add_argument("--trip", type=int, default=None,
                    help="trip number 0-99 (default: the trip where A* checked the most squares)")
    ap.add_argument("--all-trips", action="store_true",
                    help="list every trip's A* squares-checked count and stop")
    ap.add_argument("--out", default="figures", help="folder to save the picture in")
    args = ap.parse_args()

    # Same map and same trips as grid_search.py (same SEED)
    if not os.path.exists(gs.MAP_PATH):
        raise SystemExit(f"Map not found: {gs.MAP_PATH}")
    grid = gs.load_map(gs.MAP_PATH)
    adj = gs.build_graph(grid, gs.CONNECTIVITY)
    queries = gs.make_queries(grid, adj, random.Random(gs.SEED))

    # A* squares checked for every trip (to choose or list trips)
    counts = [gs.astar(adj, grid.w, s, t, 1.0, gs.CONNECTIVITY)[1] for s, t, _ in queries]
    if args.all_trips:
        print("trip  A*_squares_checked")
        for i, c in enumerate(counts):
            print(f"{i:>4}  {c}")
        return

    trip = args.trip if args.trip is not None else int(np.argmax(counts))
    if not 0 <= trip < len(queries):
        raise SystemExit(f"--trip must be between 0 and {len(queries) - 1}")
    s, t, _ = queries[trip]

    # Run each method with tracing switched on
    shortest = gs.dijkstra(adj, s, t)[0].get(t, gs.INF)
    fig, axes = plt.subplots(1, len(METHODS), figsize=(4 * len(METHODS), 4.6))
    for ax, (label, run) in zip(axes, METHODS):
        tr = {}
        cost = run(adj, grid.w, s, t, tr)
        order = tr.get("order", [])
        path = route_from(tr, s, t)
        ax.imshow(picture(grid, order, path, s, t), interpolation="nearest")
        ax.plot(s % grid.w, s // grid.w, "o", color=START, markersize=7, markeredgecolor="white")
        ax.plot(t % grid.w, t // grid.w, "*", color=GOAL, markersize=11, markeredgecolor="black",
                markeredgewidth=0.5)
        longer = (cost / shortest - 1) * 100 if shortest > 0 else 0.0
        quality = "shortest route" if longer < 0.05 else f"route {longer:.1f}% longer"
        ax.set_title(f"{label}\n{len(order)} squares checked, {quality}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        print(f"{label:<18} checked {len(order):>5}   route cost {cost:.2f}   ({quality})")

    fig.suptitle(f"{os.path.basename(gs.MAP_PATH)}, trip {trip}", fontsize=12)
    fig.text(0.5, 0.01, "purple = squares checked   green = route   orange dot = start   yellow star = goal   dark grey = wall",
             ha="center", fontsize=9, color="0.35")
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f"trip_{trip}.png")
    fig.savefig(out, dpi=150)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()