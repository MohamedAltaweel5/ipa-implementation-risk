"""Independent oracle. Shares no code with src/phase3_des: plain memoised recursion over
a dict of parents and a dict of lags (longest path, max-plus algebra)."""
import sys


def longest_path(parents, lags, roots):
    sys.setrecursionlimit(10000)
    memo = dict(roots)

    def t(n):
        if n not in memo:
            best = None
            for q in parents[n]:
                v = t(q)
                best = v if best is None or v > best else best
            memo[n] = best + lags[n]
        return memo[n]
    return {n: t(n) for n in parents}
