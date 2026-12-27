"""Your autotuner's search space and rules (Problem 12). a2.py::tune imports this file on your laptop.

space() yields (family, sizes) pairs: family "k6" takes BM, BN, BK, TM, TN; family "k7" takes BM, BN, BK, WM, WN,
WNITER, TM, TN (see kernels/). check() says whether one configuration keeps every rule: return None if it does, or a
short name for the first rule it breaks. a2.py counts the configurations each rule removed and prints the counts, so
name your rules well; your report needs them.

a2.py also refuses, on its own, sizes that cannot compile or would read outside the matrices, and tells you if your
check() let one through. It does not know about registers: that rule is yours to write.
"""
from itertools import product

SMEM_LIMIT = 48 * 1024
M_MIN, N_DIM, K_DIM = 128, 12288, 4096

# From Problem 9: 8x16 / 16x8 patches have 152 paper regs/thread (0 spills at 179-255 actual regs),
# while 16x16 has 288 paper regs/thread and falls off the 255-reg spill cliff (728-880 B spilled).
# Capping paper regs/thread at 160 keeps all safe 128-accumulator tiles while blocking the spill cliff.
# From Problem 10(d): nt * r_est <= 49,152 (~75% of the 65,536 SM register file) leaves headroom for
# compiler overhead (~1.3-1.6x paper regs) and catches block-wide register-file spills like 256x256 8x8.
MAX_THREAD_REGS_EST = 160
MAX_BLOCK_REGS_EST = 49152


def space():
    # Kernel 6: block tiles valid across all 3 shapes (BM <= 128), BK in (16, 32, 64), 2D patches 4..16.
    for bm, bn, bk, tm, tn in product(
        (32, 64, 128),
        (32, 64, 128, 256),
        (16, 32, 64),
        (4, 8, 16),
        (4, 8, 16),
    ):
        yield "k6", dict(BM=bm, BN=bn, BK=bk, TM=tm, TN=tn)

    # Kernel 7: warp-tiled configs across small tiles (for M=128) and large tiles (for M=1024, 8192),
    # BK in (16, 32, 64), warp tiles 32..128, WNITER in (1, 2, 4), TM in (4, 8), TN=4 (conflict-free Bs).
    for bm, bn, bk, wm, wn, it, tm, tn in product(
        (32, 64, 128),
        (64, 128, 256),
        (16, 32, 64),
        (32, 64, 128),
        (32, 64, 128),
        (1, 2, 4),
        (4, 8),
        (4,),
    ):
        yield "k7", dict(BM=bm, BN=bn, BK=bk, WM=wm, WN=wn, WNITER=it, TM=tm, TN=tn)


def check(fam, p):
    BM, BN, BK, TM, TN = p["BM"], p["BN"], p["BK"], p["TM"], p["TN"]

    if M_MIN % BM or N_DIM % BN or K_DIM % BK:
        return "divides"
    if BM % 4 or BN % 4 or BK % 4 or TN % 4 or (fam == "k6" and TM % 4):
        return "vector"

    if fam == "k6":
        if BM % TM or BN % TN:
            return "divides"
        nt = (BM // TM) * (BN // TN)
        r_est = TM * TN + TM + TN
    else:
        WM, WN, it = p["WM"], p["WN"], p["WNITER"]
        if BM % WM or BN % WN or WN % it:
            return "divides"
        per = 32 * TM * TN * it
        if (WM * WN) % per or WM * WN < per:
            return "warp"
        wmiter = (WM * WN) // per
        if WM % wmiter:
            return "warp"
        wsubm, wsubn = WM // wmiter, WN // it
        if wsubm % TM or wsubn % TN or (wsubm // TM) * (wsubn // TN) != 32:
            return "warp"
        nt = 32 * (BM // WM) * (BN // WN)
        me, ne = wmiter * TM, it * TN
        r_est = me * ne + me + ne

    if not (32 <= nt <= 1024 and nt % 32 == 0):
        return "threads"
    if 4 * (BM + BN) * BK > SMEM_LIMIT:
        return "shared memory"
    if r_est > MAX_THREAD_REGS_EST or nt * r_est > MAX_BLOCK_REGS_EST:
        return "registers"
    if BK > 32:
        return "bank conflicts"
    return None
