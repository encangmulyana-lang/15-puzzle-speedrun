#!/usr/bin/env python3
"""Optimal 15-puzzle solver (stdlib only).

Reads a batch of solvable 4x4 boards, one per line as sixteen
space-separated ints 0..15 (row-major, 0 = blank), and writes one line
per board: the canonical shortest move sequence (blank moves, letters
U/D/L/R), i.e. the lexicographically first shortest sequence in the
move order D, L, R, U. A solved board yields an empty line.

Method: IDA* with Manhattan distance + linear conflicts, both kept
up to date incrementally move by move. Moves are tried in the order
D, L, R, U at every step and the search stops at the first solution
found at the optimal depth, which is exactly the canonical sequence:
depth-first search in that order visits leaves in lexicographic order
of the path, and the admissible heuristic never prunes a shortest
solution. Duplicate boards in a batch are solved once (cache).

I/O: run as `python3 main.py` inside the grader it reads the single
file in /input and writes /output/<id>.out. For local use it also
accepts `main.py [infile [outfile]]`, else stdin/stdout.
"""

import os
import sys

sys.setrecursionlimit(10000)

# ---------------------------------------------------------------- tables
# MD[t][p]: Manhattan distance of tile t (1..15) from position p.
MD = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    _gr, _gc = divmod(_t - 1, 4)
    for _p in range(16):
        _pr, _pc = divmod(_p, 4)
        MD[_t][_p] = abs(_pr - _gr) + abs(_pc - _gc)

# Linear-conflict table: a row/column is encoded base-5, one digit per
# cell: 0 = tile does not belong to this row/column, else goal index
# within the row/column + 1. LC[code] = number of conflicting pairs.
def _lc_table():
    tab = [0] * 625
    for code in range(625):
        d = []
        c = code
        for _ in range(4):
            d.append(c % 5)
            c //= 5
        n = 0
        for i in range(4):
            di = d[i]
            if di:
                for j in range(i + 1, 4):
                    if d[j] and d[j] < di:
                        n += 1
        tab[code] = n
    return tab


LC = _lc_table()
P5 = (1, 5, 25, 125)

# RDIG[r][t]: digit of tile t in row r's code (goal column + 1 if the
# tile belongs to row r, else 0). CDIG[c][t]: same for column c.
RDIG = [[0] * 16 for _ in range(4)]
CDIG = [[0] * 16 for _ in range(4)]
for _t in range(1, 16):
    _gr, _gc = divmod(_t - 1, 4)
    RDIG[_gr][_t] = _gc + 1
    CDIG[_gc][_t] = _gr + 1

# Moves in canonical order D, L, R, U: (blank delta, letter).
# Reverse of move i is 3 - i (D<->U, L<->R).
MOVES = ((4, "D"), (-1, "L"), (1, "R"), (-4, "U"))
CH = ("D", "L", "R", "U")
# NEXT[z]: list of (nz, move_index) legal from blank position z.
NEXT = []
for _z in range(16):
    _r, _c = divmod(_z, 4)
    _lst = []
    if _r < 3:
        _lst.append((_z + 4, 0))
    if _c > 0:
        _lst.append((_z - 1, 1))
    if _c < 3:
        _lst.append((_z + 1, 2))
    if _r > 0:
        _lst.append((_z - 4, 3))
    NEXT.append(tuple(_lst))

GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0)


def _row_code(b, r):
    base = r * 4
    rd = RDIG[r]
    return (rd[b[base]] + 5 * rd[b[base + 1]] + 25 * rd[b[base + 2]]
            + 125 * rd[b[base + 3]])


def _col_code(b, c):
    cd = CDIG[c]
    return (cd[b[c]] + 5 * cd[b[c + 4]] + 25 * cd[b[c + 8]]
            + 125 * cd[b[c + 12]])


def _heuristic(b):
    """Full Manhattan + 2 * linear conflicts (used once per board)."""
    h = 0
    for p in range(16):
        t = b[p]
        if t:
            h += MD[t][p]
    lc = 0
    for r in range(4):
        lc += LC[_row_code(b, r)]
    for c in range(4):
        lc += LC[_col_code(b, c)]
    return h + 2 * lc


def solve_board(start):
    """Return the canonical shortest move string for one board."""
    b = list(start)
    if tuple(b) == GOAL:
        return ""
    z = b.index(0)
    rows = [_row_code(b, r) for r in range(4)]
    cols = [_col_code(b, c) for c in range(4)]
    lc = 0
    for r in range(4):
        lc += LC[rows[r]]
    for c in range(4):
        lc += LC[cols[c]]
    md = 0
    for p in range(16):
        t = b[p]
        if t:
            md += MD[t][p]
    h = md + 2 * lc
    path = []
    found = []

    # Local bindings for the hot loop.
    md_tab = MD
    lc_tab = LC
    rdig = RDIG
    cdig = CDIG
    p5 = P5
    nxt = NEXT
    board = b
    rcodes = rows
    ccodes = cols

    def dfs(g, bound, prev_rev):
        # f = g + h (h is nonlocal-mutable via list cell to stay fast)
        f = g + h_box[0]
        if f > bound:
            if f < next_box[0]:
                next_box[0] = f
            return False
        if h_box[0] == 0:
            found.append("".join(path))
            return True
        zz = z_box[0]
        for nz, mi in nxt[zz]:
            if mi == prev_rev:
                continue
            t = board[nz]
            # --- apply move: tile t slides from nz into blank zz ---
            zr, zc = zz >> 2, zz & 3
            nr, nc = nz >> 2, nz & 3
            if zr == nr:  # horizontal: row zr, columns zc and nc change
                old_r = rcodes[zr]
                rd = rdig[zr][t]
                new_r = old_r + rd * (p5[zc] - p5[nc])
                old_cz = ccodes[zc]
                new_cz = old_cz + cdig[zc][t] * p5[zr]
                old_cn = ccodes[nc]
                new_cn = old_cn - cdig[nc][t] * p5[nr]
                dlc = (lc_tab[new_r] - lc_tab[old_r]
                       + lc_tab[new_cz] - lc_tab[old_cz]
                       + lc_tab[new_cn] - lc_tab[old_cn])
                rcodes[zr] = new_r
                ccodes[zc] = new_cz
                ccodes[nc] = new_cn
                undo = (0, zr, old_r, zc, old_cz, nc, old_cn)
            else:  # vertical: column zc, rows zr and nr change
                old_c = ccodes[zc]
                cd = cdig[zc][t]
                new_c = old_c + cd * (p5[zr] - p5[nr])
                old_rz = rcodes[zr]
                new_rz = old_rz + rdig[zr][t] * p5[zc]
                old_rn = rcodes[nr]
                new_rn = old_rn - rdig[nr][t] * p5[nc]
                dlc = (lc_tab[new_c] - lc_tab[old_c]
                       + lc_tab[new_rz] - lc_tab[old_rz]
                       + lc_tab[new_rn] - lc_tab[old_rn])
                ccodes[zc] = new_c
                rcodes[zr] = new_rz
                rcodes[nr] = new_rn
                undo = (1, zc, old_c, zr, old_rz, nr, old_rn)
            dh = md_tab[t][zz] - md_tab[t][nz] + 2 * dlc
            board[zz] = t
            board[nz] = 0
            z_box[0] = nz
            h_box[0] += dh
            path.append(CH[mi])
            if dfs(g + 1, bound, 3 - mi):
                return True
            path.pop()
            h_box[0] -= dh
            z_box[0] = zz
            board[nz] = t
            board[zz] = 0
            if undo[0] == 0:
                _, r_, or_, cz_, ocz_, cn_, ocn_ = undo
                rcodes[r_] = or_
                ccodes[cz_] = ocz_
                ccodes[cn_] = ocn_
            else:
                _, c_, oc_, rz_, orz_, rn_, orn_ = undo
                ccodes[c_] = oc_
                rcodes[rz_] = orz_
                rcodes[rn_] = orn_
        return False

    h_box = [h]
    z_box = [z]
    next_box = [1 << 30]
    bound = h
    while True:
        next_box[0] = 1 << 30
        if dfs(0, bound, -1):
            return found[0]
        bound = next_box[0]


def find_io(argv):
    """Return (in_path or None, out_path or None)."""
    if len(argv) >= 3:
        return argv[1], argv[2]
    if len(argv) == 2:
        return argv[1], None
    try:
        names = sorted(
            f for f in os.listdir("/input")
            if os.path.isfile(os.path.join("/input", f)))
    except OSError:
        names = []
    if names:
        name = names[0]
        stem = os.path.splitext(name)[0]
        return os.path.join("/input", name), os.path.join("/output", stem + ".out")
    return None, None


def main(argv):
    in_path, out_path = find_io(argv)
    if in_path is not None:
        with open(in_path, "rb") as fh:
            data = fh.read()
    else:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    boards = [tuple(nums[i:i + 16]) for i in range(0, len(nums) - 15, 16)]
    cache = {}
    out_lines = []
    for bd in boards:
        sol = cache.get(bd)
        if sol is None:
            sol = solve_board(bd)
            cache[bd] = sol
        out_lines.append(sol)
    text = "\n".join(out_lines)
    if out_lines:
        text += "\n"
    if out_path is not None:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "w", newline="\n") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
