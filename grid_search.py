#!/usr/bin/env python3
"""
Week 1: grid loader, A*, weighted A*, Dijkstra reference, verification harness.

Run:  python grid_search.py
- If MAP_PATH exists (MovingAI .map), it is used (with SCEN_PATH if present).
- Otherwise a random map is generated (RANDOM_FALLBACK = True).
Writes per-query results to OUTPUT_CSV.

Conventions
- Cell index = y * width + x. Costs: straight 1.0, diagonal sqrt(2).
- 8-connected: no corner cutting (diagonal allowed only if both orthogonal
  neighbours are free), matching the MovingAI benchmark.
- "expansions" = nodes popped from the open list (non-stale), goal included.
- Heuristic: octile (8-connected) or Manhattan (4-connected); both consistent.
"""

import csv
import heapq
import math
import os
import random
import sys
import time

# ----------------------------- CONFIG ---------------------------------------
MAP_PATH = r"maps\ost004d.map"          # MovingAI map file
SCEN_PATH =r"maps\ost004d.map.scen"    # MovingAI scenario file (optional)
OUTPUT_CSV = "results_week1.csv"

CONNECTIVITY = 8                     # 4 or 8
RANDOM_FALLBACK = True               # generate a random map if MAP_PATH missing
RANDOM_SIZE = 64
OBSTACLE_RATIO = 0.25
SEED = 0
NUM_QUERIES = 100
WEIGHTS = [1.0, 1.5, 2.0]            # 1.0 = A*, >1 = weighted A*

COST_TOL = 1e-6                      # relative tolerance for cost comparison
SCEN_TOL = 1e-3                      # relative tolerance vs. .scen optimal length
# ----------------------------------------------------------------------------

SQRT2 = math.sqrt(2.0)
INF = math.inf


class Grid:
    def __init__(self, width, height, passable):
        self.w = width
        self.h = height
        self.passable = passable  # list[bool], index = y * w + x


# ------------------------------ LOADING -------------------------------------
def load_map(path):
    with open(path) as f:
        lines = f.read().splitlines()
    height = width = None
    i = 0
    while i < len(lines):
        t = lines[i].strip()
        i += 1
        if t.startswith("height"):
            height = int(t.split()[1])
        elif t.startswith("width"):
            width = int(t.split()[1])
        elif t == "map":
            break
    if height is None or width is None:
        raise ValueError("Bad .map header: missing height/width")
    passable = []
    for row in lines[i:i + height]:
        row = row.ljust(width, "@")[:width]
        passable.extend(c in ".GS" for c in row)  # '.', 'G', 'S' passable
    return Grid(width, height, passable)


def load_scen(path):
    """Returns list of (sx, sy, gx, gy, optimal_length)."""
    out = []
    with open(path) as f:
        for line in f:
            if line.startswith("version"):
                continue
            p = line.split()
            if len(p) < 9:
                continue
            sx, sy, gx, gy = map(int, p[4:8])
            out.append((sx, sy, gx, gy, float(p[8])))
    return out


def random_grid(size, ratio, rng):
    passable = [rng.random() >= ratio for _ in range(size * size)]
    return Grid(size, size, passable)


def build_graph(grid, conn):
    """Adjacency list: adj[i] = [(neighbour_index, cost), ...]."""
    w, h, p = grid.w, grid.h, grid.passable
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0)]
    if conn == 8:
        moves += [(1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)]
    adj = [[] for _ in range(w * h)]
    for y in range(h):
        for x in range(w):
            i = y * w + x
            if not p[i]:
                continue
            for dx, dy, c in moves:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < w and 0 <= ny < h):
                    continue
                j = ny * w + nx
                if not p[j]:
                    continue
                if dx and dy and not (p[y * w + nx] and p[ny * w + x]):
                    continue  # no corner cutting
                adj[i].append((j, c))
    return adj


# ------------------------------ SEARCH --------------------------------------
def astar(adj, w, start, goal, weight=1.0, conn=8):
    """A* / weighted A*. Returns (cost, expansions). Reopens on g-improvement."""
    gx, gy = goal % w, goal // w

    if conn == 8:
        def h(i):
            dx = abs(i % w - gx)
            dy = abs(i // w - gy)
            return dx + dy + (SQRT2 - 2.0) * min(dx, dy)
    else:
        def h(i):
            return abs(i % w - gx) + abs(i // w - gy)

    g = {start: 0.0}
    heap = [(weight * h(start), -0.0, start)]  # tie-break: larger g first
    expansions = 0
    while heap:
        _, neg_g, u = heapq.heappop(heap)
        gu = -neg_g
        if gu > g[u]:
            continue  # stale entry
        expansions += 1
        if u == goal:
            return gu, expansions
        for v, c in adj[u]:
            ng = gu + c
            if ng < g.get(v, INF):
                g[v] = ng
                heapq.heappush(heap, (ng + weight * h(v), -ng, v))
    return INF, expansions


def dijkstra(adj, start, goal=None):
    """Returns (dist_dict, expansions). With a goal, stops when it is popped
    (only dist[goal] is guaranteed final then). Without, computes all h*."""
    dist = {start: 0.0}
    heap = [(0.0, start)]
    expansions = 0
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        expansions += 1
        if u == goal:
            break
        for v, c in adj[u]:
            nd = d + c
            if nd < dist.get(v, INF):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist, expansions


# ------------------------------ QUERIES -------------------------------------
def make_queries(grid, adj, rng):
    """Returns list of (start, goal, scen_optimal_or_None)."""
    if SCEN_PATH and os.path.exists(SCEN_PATH):
        scen = load_scen(SCEN_PATH)
        if len(scen) > NUM_QUERIES:
            scen = rng.sample(scen, NUM_QUERIES)
        return [(sy * grid.w + sx, gy * grid.w + gx, opt)
                for sx, sy, gx, gy, opt in scen]
    free = [i for i, ok in enumerate(grid.passable) if ok]
    queries, tries = [], 0
    while len(queries) < NUM_QUERIES and tries < NUM_QUERIES * 50:
        tries += 1
        s, t = rng.sample(free, 2)
        dist, _ = dijkstra(adj, s, t)
        if t in dist:  # reachable
            queries.append((s, t, None))
    return queries


# ------------------------------ MAIN ----------------------------------------
def main():
    rng = random.Random(SEED)
    if os.path.exists(MAP_PATH):
        grid = load_map(MAP_PATH)
        src = MAP_PATH
    elif RANDOM_FALLBACK:
        grid = random_grid(RANDOM_SIZE, OBSTACLE_RATIO, rng)
        src = f"random {RANDOM_SIZE}x{RANDOM_SIZE}, obstacles={OBSTACLE_RATIO}, seed={SEED}"
    else:
        sys.exit(f"Map not found: {MAP_PATH}")

    print(f"Map: {src} ({grid.w}x{grid.h}), connectivity={CONNECTIVITY}")
    adj = build_graph(grid, CONNECTIVITY)
    queries = make_queries(grid, adj, rng)
    print(f"Queries: {len(queries)}")

    rows = []
    errors = []
    for qi, (s, t, scen_opt) in enumerate(queries):
        t0 = time.perf_counter()
        dist, dj_exp = dijkstra(adj, s, t)
        dj_time = (time.perf_counter() - t0) * 1000
        ref = dist.get(t, INF)
        rows.append([qi, s, t, ref, "dijkstra", "", ref, 1.0, dj_exp, dj_time])

        if scen_opt is not None and abs(ref - scen_opt) > SCEN_TOL * max(1.0, scen_opt):
            errors.append(f"q{qi}: dijkstra {ref:.4f} != scen optimal {scen_opt:.4f}")

        for wgt in WEIGHTS:
            t0 = time.perf_counter()
            cost, exp = astar(adj, grid.w, s, t, wgt, CONNECTIVITY)
            ms = (time.perf_counter() - t0) * 1000
            name = "astar" if wgt == 1.0 else "wastar"
            ratio = cost / ref if ref > 0 else 1.0
            rows.append([qi, s, t, ref, name, wgt, cost, ratio, exp, ms])

            tol = COST_TOL * max(1.0, ref)
            if wgt == 1.0 and abs(cost - ref) > tol:
                errors.append(f"q{qi}: A* {cost:.6f} != optimal {ref:.6f}")
            elif wgt > 1.0 and not (ref - tol <= cost <= wgt * ref + tol):
                errors.append(f"q{qi}: WA*(w={wgt}) {cost:.6f} outside [opt, w*opt]; opt={ref:.6f}")

    with open(OUTPUT_CSV, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["query", "start", "goal", "optimal", "method", "weight",
                     "cost", "cost_ratio", "expansions", "time_ms"])
        wr.writerows(rows)

    # summary
    print(f"\n{'method':<10}{'w':>5}{'mean_exp':>12}{'mean_ratio':>12}{'%optimal':>10}{'mean_ms':>10}")
    for key in [("dijkstra", "")] + [("astar" if w == 1.0 else "wastar", w) for w in WEIGHTS]:
        sel = [r for r in rows if r[4] == key[0] and r[5] == key[1]]
        n = len(sel)
        if not n:
            continue
        mexp = sum(r[8] for r in sel) / n
        mrat = sum(r[7] for r in sel) / n
        popt = 100.0 * sum(abs(r[6] - r[3]) <= COST_TOL * max(1.0, r[3]) for r in sel) / n
        mms = sum(r[9] for r in sel) / n
        print(f"{key[0]:<10}{str(key[1]):>5}{mexp:>12.1f}{mrat:>12.4f}{popt:>10.1f}{mms:>10.2f}")

    print(f"\nResults written to {OUTPUT_CSV}")
    if errors:
        print(f"\nFAIL: {len(errors)} problem(s)")
        for e in errors[:20]:
            print("  ", e)
        sys.exit(1)
    print("PASS: A* matches Dijkstra on all queries; WA* within [opt, w*opt]"
          + ("; Dijkstra matches .scen optimal lengths" if os.path.exists(SCEN_PATH) else ""))


if __name__ == "__main__":
    main()