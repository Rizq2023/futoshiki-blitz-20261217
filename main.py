import os
import sys

_cache = {}


def _tables(n):
    t = _cache.get(n)
    if t is not None:
        return t
    peers = []
    for i in range(n * n):
        r, c = divmod(i, n)
        ps = [r * n + cc for cc in range(n) if cc != c]
        ps += [rr * n + c for rr in range(n) if rr != r]
        peers.append(tuple(ps))
    rows = [tuple(r * n + c for c in range(n)) for r in range(n)]
    cols = [tuple(r * n + c for r in range(n)) for c in range(n)]
    below = [0] * (n + 2)
    above = [0] * (n + 2)
    for v in range(1, n + 1):
        below[v] = (1 << (v - 1)) - 1
        above[v] = ((1 << n) - 1) ^ ((1 << v) - 1)
    t = (peers, rows, cols, below, above, (1 << n) - 1)
    _cache[n] = t
    return t


def _propagate(dom, rc, cc, less, greater, peers, rows, cols, below, above, n, stack):
    # stack holds (cell, new_domain) shrink requests; returns False on contradiction
    while stack:
        i, nd = stack.pop()
        old = dom[i]
        nd &= old
        if nd == old:
            continue
        if nd == 0:
            return False
        dom[i] = nd
        removed = old ^ nd
        r, c = divmod(i, n)
        rcr = rc[r]
        ccc = cc[c]
        while removed:
            bit = removed & -removed
            removed ^= bit
            v = bit.bit_length()
            k = rcr[v] - 1
            rcr[v] = k
            if k == 0:
                return False
            if k == 1:
                for j in rows[r]:
                    if dom[j] & bit:
                        if dom[j] != bit:
                            stack.append((j, bit))
                        break
            k = ccc[v] - 1
            ccc[v] = k
            if k == 0:
                return False
            if k == 1:
                for j in cols[c]:
                    if dom[j] & bit:
                        if dom[j] != bit:
                            stack.append((j, bit))
                        break
        if nd & (nd - 1) == 0:
            for j in peers[i]:
                if dom[j] & nd:
                    stack.append((j, dom[j] & ~nd))
        lo = (nd & -nd).bit_length()
        hi = nd.bit_length()
        ab = above[lo]
        for b in less[i]:
            nb = dom[b] & ab
            if nb != dom[b]:
                stack.append((b, nb))
        be = below[hi]
        for a in greater[i]:
            na = dom[a] & be
            if na != dom[a]:
                stack.append((a, na))
    return True


def _search(dom, rc, cc, less, greater, peers, rows, cols, below, above, n, degree):
    # Branch on the most constrained cell (fewest values, then most
    # inequality neighbours). Values are tried largest first: on hard
    # minimal-clue batches this cut the worst puzzle from ~100 ms to
    # ~20 ms at equal total time on easier batches.
    best = -1
    best_pc = 99
    best_deg = -1
    for i, d in enumerate(dom):
        pc = d.bit_count()
        if pc > 1 and (pc < best_pc or (pc == best_pc and degree[i] > best_deg)):
            best = i
            best_pc = pc
            best_deg = degree[i]
    if best < 0:
        return dom
    d = dom[best]
    while d:
        bit = 1 << (d.bit_length() - 1)
        d ^= bit
        dom2 = dom[:]
        rc2 = [row[:] for row in rc]
        cc2 = [row[:] for row in cc]
        if _propagate(dom2, rc2, cc2, less, greater, peers, rows, cols,
                      below, above, n, [(best, bit)]):
            got = _search(dom2, rc2, cc2, less, greater, peers, rows, cols,
                          below, above, n, degree)
            if got is not None:
                return got
    return None


def solve_one(n, grid, edges):
    peers, rows, cols, below, above, full = _tables(n)
    nn = n * n
    less = [[] for _ in range(nn)]
    greater = [[] for _ in range(nn)]
    for a, b in edges:
        less[a].append(b)
        greater[b].append(a)
    # Seed domains: givens fixed; an empty cell that must sit below a
    # neighbour cannot hold N, one above a neighbour cannot hold 1.
    # The propagation queue then cascades those bounds along whole
    # inequality chains, which measured faster than precomputing
    # longest-chain bounds in a separate loop.
    dom0 = [0] * nn
    for i, g in enumerate(grid):
        if g:
            dom0[i] = 1 << (g - 1)
        else:
            d = full
            if less[i]:
                d &= below[n]
            if greater[i]:
                d &= above[1]
            dom0[i] = d
    degree = [len(less[i]) + len(greater[i]) for i in range(nn)]
    less = [tuple(x) for x in less]
    greater = [tuple(x) for x in greater]
    # Start from full domains with full candidate counts and shrink to
    # the seed domains through the queue, so hidden-single counts and
    # bound pruning all fire from one consistent state.
    dom = [full] * nn
    rc = [[n] * (n + 1) for _ in range(n)]
    cc = [[n] * (n + 1) for _ in range(n)]
    stack = [(i, dom0[i]) for i in range(nn) if dom0[i] != full]
    if not _propagate(dom, rc, cc, less, greater, peers, rows, cols,
                      below, above, n, stack):
        return None
    got = _search(dom, rc, cc, less, greater, peers, rows, cols,
                  below, above, n, degree)
    return [d.bit_length() for d in got]


def solve_text(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out = []
    for _ in range(nums[0]):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        nn = n * n
        grid = nums[pos:pos + nn]
        pos += nn
        edges = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            edges.append((r1 * n + c1, r2 * n + c2))
        sol = solve_one(n, grid, edges)
        if sol is None or len(sol) != nn:
            raise ValueError("puzzle has no solution")
        for r in range(n):
            out.append(" ".join(map(str, sol[r * n:(r + 1) * n])))
    return "\n".join(out) + "\n"


def main():
    in_dir = "/input"
    name = None
    try:
        for f in os.listdir(in_dir):
            if f.endswith(".in"):
                name = f
                break
    except OSError:
        name = None
    if name is None:
        sys.stdout.write(solve_text(sys.stdin.buffer.read()))
        return
    with open(os.path.join(in_dir, name), "rb") as fh:
        text = solve_text(fh.read())
    out_name = name[:-3] + ".out"
    targets = ["/output"]
    env_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if env_dir and env_dir != "/output":
        targets.append(env_dir)
    for d in targets:
        try:
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, out_name)
            with open(path, "w", newline="\n") as fh:
                fh.write(text)
            os.chmod(path, 0o644)
        except OSError:
            pass


if __name__ == "__main__":
    main()
