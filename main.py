#!/usr/bin/env python3
"""32 Road Networks: fastest multi-source Dijkstra over up to 32 maps.

Reads the single test file /input/<id>.in and writes one line per map to
/output/<id>.out: "<reachable count> <sum of shortest distances>".
With no /input file it reads stdin and prints, for local sample checks.

Speed choices: integers are parsed lazily with map(int, data.split()) and
consumed straight into the adjacency lists (no intermediate int list);
edges are packed into single ints (node << 20 | length) and heap entries
likewise (distance << 13 | node); _heapq is imported directly to skip
compiling heapq.py. Maps with far more roads than node pairs keep only
the shortest parallel road via a matrix pass. Hubs are deduplicated and
the search stops as soon as every node has settled, skipping any stale
heap entries. The reachable count and distance sum come from C-level
count/sum over the distance array.
"""
from itertools import islice
from os import listdir

try:
    from _heapq import heappop, heappush
except ImportError:  # pragma: no cover
    from heapq import heappop, heappush

INF = 1 << 40  # above any shortest path: at most 4999 * 1_000_000


def solve(data):
    it = map(int, data.split())
    out = []
    push = heappush
    pop = heappop
    # Default 0: empty/whitespace-only input yields no maps instead of
    # raising StopIteration.
    for _ in range(next(it, 0)):
        n = next(it)
        m = next(it)
        s = next(it)
        hubs = [next(it) for _ in range(s)]
        triples = islice(it, 3 * m)
        if m > 3 * n * n // 2:
            # Dense map: many parallel roads. Keep only the shortest
            # road per ordered pair, then relax far fewer edges.
            mat = [[INF] * n for _ in range(n)]
            for u, v, w in zip(triples, triples, triples):
                row = mat[u]
                if w < row[v]:
                    row[v] = w
            adj = [[v << 20 | w for v, w in enumerate(row) if w < INF]
                   for row in mat]
        else:
            adj = [[] for _ in range(n)]
            for u, v, w in zip(triples, triples, triples):
                adj[u].append(v << 20 | w)
        dist = [INF] * n
        for h in hubs:
            dist[h] = 0
        # Deduplicate hubs: a repeated hub would "settle" twice and
        # corrupt the settled count below. Ascending packed entries
        # (all distance 0) already form a valid heap, so no heapify.
        heap = sorted(set(hubs))
        settled = 0
        while heap:
            x = pop(heap)
            u = x & 8191
            d = x >> 13
            if d != dist[u]:
                continue
            settled += 1
            if settled == n:
                # Every distance is final; do not pop the stale heap
                # entries that may still be queued behind this one.
                break
            for e in adj[u]:
                nd = d + (e & 1048575)
                v = e >> 20
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, nd << 13 | v)
        unreached = dist.count(INF)
        out.append(f"{n - unreached} {sum(dist) - INF * unreached}")
    # One trailing newline after the last map; nothing at all when
    # there were no maps (empty input), rather than a stray blank line.
    return "\n".join(out) + "\n" if out else ""


def main():
    in_path = None
    out_path = None
    try:
        names = listdir("/input")
    except OSError:
        names = []
    # Sorted so the choice is deterministic if /input ever holds more
    # than the single expected test file (listdir order is arbitrary).
    for name in sorted(names):
        if name.endswith(".in"):
            in_path = "/input/" + name
            out_path = "/output/" + name[:-3] + ".out"
            break
    if in_path is None:
        import sys
        sys.stdout.write(solve(sys.stdin.buffer.read()))
        return
    with open(in_path, "rb") as f:
        answer = solve(f.read())
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(answer)


if __name__ == "__main__":
    main()
