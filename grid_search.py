#!/usr/bin/env python3
"""
Week 1: grid loader, Dijkstra, A*, weighted A*, greedy best-first search,
and the checks that prove the code is correct.

Run:  python grid_search.py

What it does, in plain words
1. Reads a game map (a grid of open squares and walls).
2. Reads a list of trips (start square -> goal square) for that map.
3. For every trip, finds a route with each method and counts how many
   squares each method had to look at ("expansions").
4. Checks the answers are correct, prints a summary table, and saves
   every result to OUTPUT_CSV.

Conventions
- Every square has one number (its "index"): index = y * width + x.
- Moving straight costs 1.0; moving diagonally costs sqrt(2) (about 1.414).
- 8 directions, but no cutting corners: a diagonal move is only allowed
  if both squares beside it are open. This matches the MovingAI benchmark.
- "expansions" = how many squares a method took off its to-do list and
  examined (the goal square counts too). Fewer = less work.
- The guess (heuristic) is octile distance: the shortest distance if there
  were no walls at all. It never guesses too high.
"""

import csv
import heapq
import math
import os
import random
import sys
import time

# ----------------------------- SETTINGS -------------------------------------
# Forward slashes work on Windows, Mac and Linux.
MAP_PATH = "maps/ost004d.map"            # the game map
SCEN_PATH = "maps/ost004d.map.scen"      # the benchmark's list of trips
OUTPUT_CSV = "results_week1.csv"         # where results are saved

CONNECTIVITY = 8                     # 4 or 8 directions of movement
RANDOM_FALLBACK = False              # False = stop with an error if the map is
                                     # missing (safer: never report random-map
                                     # numbers by mistake). True = make a random map.
RANDOM_SIZE = 64
OBSTACLE_RATIO = 0.25
SEED = 0                             # fixed seed = the same "random" trips every run
NUM_QUERIES = 100                    # how many trips to test
WEIGHTS = [1.0, 1.5, 2.0]            # 1.0 = normal A*; above 1 = weighted A*
RUN_GREEDY = True                    # also test greedy best-first search

COST_TOL = 1e-6                      # tiny allowance for rounding when comparing costs
SCEN_TOL = 1e-3                      # allowance when comparing with the benchmark's answers
# ----------------------------------------------------------------------------

SQRT2 = math.sqrt(2.0)
INF = math.inf


class Grid:
    """The map: its size, and which squares are open (True) or walls (False)."""
    def __init__(self, width, height, passable):
        self.w = width
        self.h = height
        self.passable = passable  # list of True/False, one per square


# ------------------------------ READING FILES -------------------------------
def load_map(path):
    """Read a MovingAI .map file into a Grid."""
    with open(path) as f:
        lines = f.read().splitlines()
    height = width = None
    i = 0
    # The file starts with a few header lines (height, width), then "map".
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
    # After "map", each line is one row of the grid.
    # '.', 'G' and 'S' are open ground; anything else ('@', 'T', ...) is a wall.
    passable = []
    for row in lines[i:i + height]:
        row = row.ljust(width, "@")[:width]
        passable.extend(c in ".GS" for c in row)
    return Grid(width, height, passable)


def load_scen(path):
    """Read a MovingAI .scen file: a list of trips with their true shortest length.
    Returns a list of (start_x, start_y, goal_x, goal_y, optimal_length)."""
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
    """Make a random square map where about `ratio` of the squares are walls."""
    passable = [rng.random() >= ratio for _ in range(size * size)]
    return Grid(size, size, passable)


def build_graph(grid, conn):
    """For every open square, list the squares you can step to and the cost.
    adj[i] = [(neighbour_index, cost), ...]
    Doing this once up front makes every search faster."""
    w, h, p = grid.w, grid.h, grid.passable
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0)]
    if conn == 8:
        moves += [(1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)]
    adj = [[] for _ in range(w * h)]
    for y in range(h):
        for x in range(w):
            i = y * w + x
            if not p[i]:
                continue                      # walls have no moves
            for dx, dy, c in moves:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < w and 0 <= ny < h):
                    continue                  # off the edge of the map
                j = ny * w + nx
                if not p[j]:
                    continue                  # can't step into a wall
                if dx and dy and not (p[y * w + nx] and p[ny * w + x]):
                    continue                  # no cutting corners past a wall
                adj[i].append((j, c))
    return adj


# ------------------------------ THE GUESS ----------------------------------
def make_heuristic(w, goal, conn):
    """Return the guess function h(square) = estimated distance to the goal,
    ignoring walls. Octile for 8 directions, Manhattan for 4."""
    gx, gy = goal % w, goal // w
    if conn == 8:
        def h(i):
            dx = abs(i % w - gx)
            dy = abs(i // w - gy)
            # Go diagonally for the shorter side, then straight for the rest:
            # = max(dx, dy) + (sqrt(2) - 1) * min(dx, dy)
            return dx + dy + (SQRT2 - 2.0) * min(dx, dy)
    else:
        def h(i):
            return abs(i % w - gx) + abs(i // w - gy)
    return h


# ------------------------------ SEARCH METHODS ------------------------------
def astar(adj, w, start, goal, weight=1.0, conn=8, trace=None):
    """A* (weight = 1) or weighted A* (weight > 1).
    Picks the square with the smallest  g + weight * h, where
      g = distance already travelled from the start,
      h = guessed distance left to the goal.
    Returns (route_cost, expansions).
    trace: optional dict; if given, it is filled with "order" (squares in the
    order they were checked) and "parent" (to rebuild the route). Used only
    by visualize.py; it does not change the search or its results."""
    h = make_heuristic(w, goal, conn)

    g = {start: 0.0}                       # best known distance from start to each square
    # The to-do list ("open list"), always handing back the smallest priority first.
    # Each entry: (priority, -g, square). The -g makes ties go to the square
    # that has travelled further, which usually reaches the goal sooner.
    heap = [(weight * h(start), -0.0, start)]
    expansions = 0
    while heap:
        _, neg_g, u = heapq.heappop(heap)  # take the most promising square
        gu = -neg_g
        if gu > g[u]:
            continue                       # an old, out-of-date entry: skip it
        expansions += 1
        if trace is not None:
            trace.setdefault("order", []).append(u)
        if u == goal:
            return gu, expansions          # reached the goal: done
        for v, c in adj[u]:                # look at each neighbour
            ng = gu + c
            if ng < g.get(v, INF):         # found a shorter way to v
                g[v] = ng
                if trace is not None:
                    trace.setdefault("parent", {})[v] = u
                heapq.heappush(heap, (ng + weight * h(v), -ng, v))
    return INF, expansions                 # no route exists


def greedy(adj, w, start, goal, conn=8, trace=None):
    """Greedy best-first search: picks the square whose GUESS (h) is smallest,
    ignoring how far it has already travelled. Fast, but the route can be long.
    Each square is examined at most once.
    Returns (route_cost, expansions). trace: same as in astar()."""
    h = make_heuristic(w, goal, conn)

    g = {start: 0.0}                       # distance travelled (only to report the cost)
    closed = set()                         # squares already examined
    heap = [(h(start), -0.0, start)]
    expansions = 0
    while heap:
        _, neg_g, u = heapq.heappop(heap)
        if u in closed:
            continue                       # already examined: skip
        closed.add(u)
        expansions += 1
        if trace is not None:
            trace.setdefault("order", []).append(u)
        if u == goal:
            return g[u], expansions
        for v, c in adj[u]:
            if v in closed or v in g:
                continue                   # greedy never revisits a square it has seen
            g[v] = g[u] + c
            if trace is not None:
                trace.setdefault("parent", {})[v] = u
            heapq.heappush(heap, (h(v), -g[v], v))
    return INF, expansions


def dijkstra(adj, start, goal=None, trace=None):
    """Dijkstra: the careful method. Picks the square with the smallest g only,
    spreading out evenly like a ripple. Always finds the shortest route.
    With a goal: stops when the goal is reached.
    Without a goal: finds the true distance to every square (useful later
    for training data and for checking guesses).
    Returns (distances, expansions). trace: same as in astar()."""
    dist = {start: 0.0}
    heap = [(0.0, start)]
    expansions = 0
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        expansions += 1
        if trace is not None:
            trace.setdefault("order", []).append(u)
        if u == goal:
            break
        for v, c in adj[u]:
            nd = d + c
            if nd < dist.get(v, INF):
                dist[v] = nd
                if trace is not None:
                    trace.setdefault("parent", {})[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, expansions


# ------------------------------ TRIPS ---------------------------------------
def make_queries(grid, adj, rng):
    """Choose the trips to test. Uses the benchmark's .scen trips if the file
    exists; otherwise picks random reachable start/goal pairs.
    Returns a list of (start, goal, benchmark_optimal_or_None)."""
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
        if t in dist:  # only keep trips that have a route
            queries.append((s, t, None))
    return queries


# ------------------------------ MAIN ----------------------------------------
def main():
    rng = random.Random(SEED)

    # 1. Load the map (or stop, if it's missing and RANDOM_FALLBACK is False).
    if os.path.exists(MAP_PATH):
        grid = load_map(MAP_PATH)
        src = MAP_PATH
    elif RANDOM_FALLBACK:
        grid = random_grid(RANDOM_SIZE, OBSTACLE_RATIO, rng)
        src = f"RANDOM {RANDOM_SIZE}x{RANDOM_SIZE}, obstacles={OBSTACLE_RATIO}, seed={SEED}"
        print("WARNING: map file not found, using a RANDOM map. Do not report these numbers as game-map results.")
    else:
        sys.exit(f"Map not found: {MAP_PATH}\n"
                 "Download it from https://www.movingai.com/benchmarks/ and put it in the maps folder,\n"
                 "or set RANDOM_FALLBACK = True for a quick test on a random map.")

    print(f"Map: {src} ({grid.w}x{grid.h}), connectivity={CONNECTIVITY}")
    adj = build_graph(grid, CONNECTIVITY)
    queries = make_queries(grid, adj, rng)
    print(f"Queries: {len(queries)}")

    # 2. Run every method on every trip and record the results.
    rows = []
    errors = []
    for qi, (s, t, scen_opt) in enumerate(queries):
        # Dijkstra first: its answer is the true shortest cost ("ref").
        t0 = time.perf_counter()
        dist, dj_exp = dijkstra(adj, s, t)
        dj_time = (time.perf_counter() - t0) * 1000
        ref = dist.get(t, INF)
        rows.append([qi, s, t, ref, "dijkstra", "", ref, 1.0, dj_exp, dj_time])

        # Check 1: Dijkstra agrees with the benchmark's official answer.
        if scen_opt is not None and abs(ref - scen_opt) > SCEN_TOL * max(1.0, scen_opt):
            errors.append(f"q{qi}: dijkstra {ref:.4f} != scen optimal {scen_opt:.4f}")

        tol = COST_TOL * max(1.0, ref)

        for wgt in WEIGHTS:
            t0 = time.perf_counter()
            cost, exp = astar(adj, grid.w, s, t, wgt, CONNECTIVITY)
            ms = (time.perf_counter() - t0) * 1000
            name = "astar" if wgt == 1.0 else "wastar"
            ratio = cost / ref if ref > 0 else 1.0
            rows.append([qi, s, t, ref, name, wgt, cost, ratio, exp, ms])

            # Check 2: A* finds exactly the shortest route.
            # Check 3: weighted A* is never longer than weight x shortest.
            if wgt == 1.0 and abs(cost - ref) > tol:
                errors.append(f"q{qi}: A* {cost:.6f} != optimal {ref:.6f}")
            elif wgt > 1.0 and not (ref - tol <= cost <= wgt * ref + tol):
                errors.append(f"q{qi}: WA*(w={wgt}) {cost:.6f} outside [opt, w*opt]; opt={ref:.6f}")

        if RUN_GREEDY:
            t0 = time.perf_counter()
            cost, exp = greedy(adj, grid.w, s, t, CONNECTIVITY)
            ms = (time.perf_counter() - t0) * 1000
            ratio = cost / ref if ref > 0 else 1.0
            rows.append([qi, s, t, ref, "greedy", "", cost, ratio, exp, ms])

            # Check 4: greedy finds a route, and it's never shorter than the shortest.
            if cost == INF or cost < ref - tol:
                errors.append(f"q{qi}: greedy {cost:.6f} invalid; opt={ref:.6f}")

    # 3. Save every result to a CSV file (one row per trip per method).
    with open(OUTPUT_CSV, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["query", "start", "goal", "optimal", "method", "weight",
                     "cost", "cost_ratio", "expansions", "time_ms"])
        wr.writerows(rows)

    # 4. Print a summary: averages per method.
    print(f"\n{'method':<10}{'w':>5}{'mean_exp':>12}{'mean_ratio':>12}{'%optimal':>10}{'mean_ms':>10}")
    keys = [("dijkstra", "")] + [("astar" if w == 1.0 else "wastar", w) for w in WEIGHTS]
    if RUN_GREEDY:
        keys.append(("greedy", ""))
    for key in keys:
        sel = [r for r in rows if r[4] == key[0] and r[5] == key[1]]
        n = len(sel)
        if not n:
            continue
        mexp = sum(r[8] for r in sel) / n
        mrat = sum(r[7] for r in sel) / n
        popt = 100.0 * sum(abs(r[6] - r[3]) <= COST_TOL * max(1.0, r[3]) for r in sel) / n
        mms = sum(r[9] for r in sel) / n
        print(f"{key[0]:<10}{str(key[1]):>5}{mexp:>12.1f}{mrat:>12.4f}{popt:>10.1f}{mms:>10.2f}")

    # 5. Report whether all the checks passed.
    print(f"\nResults written to {OUTPUT_CSV}")
    if errors:
        print(f"\nFAIL: {len(errors)} problem(s)")
        for e in errors[:20]:
            print("  ", e)
        sys.exit(1)
    print("PASS: A* matches Dijkstra on all queries; WA* within [opt, w*opt]"
          + ("; greedy routes valid" if RUN_GREEDY else "")
          + ("; Dijkstra matches .scen optimal lengths" if os.path.exists(SCEN_PATH) else ""))


if __name__ == "__main__":
    main()