import os
import resource
import sys
import time
import tracemalloc
from collections import Counter
import timeit
from memory_profiler import profile

import psutil

from ayto import (
    ALL_SEASONS,
    get_season,
    get_solver,
)
from ayto.analysis import SolutionSpace, plot_probs
from ayto.base import SolutionType, Solver
from ayto.season import dict_rep
from ayto.two_double_matches_solver import TwoDoubleMatchesBitMaskSolver
from ayto.utils import get_solver_from_season, sols_as_df
from tests.fixtures import (
    ALL_TOY_SEASONS,
)

# pyright: standard


def iterate_through(solver, start=3):
    amounts = []
    for ep in range(start, 10):
        sols = solver.solve(ep, True)
        amounts.append(len(sols))
    return amounts


def check_solution_possible(sols, solver: Solver, ep: int, icl: bool):
    reasons = []
    for s in sols:
        p = solver.find_violation(s, ep, icl)
        if p is not None:
            reasons.append(p)
            # print(s, p["reason"], p.get("detail", ""))
    return Counter(reasons)


def findpsol[S: SolutionType, T](sol: S, solver: Solver[S, T], episode: int, icl: bool):
    psols = solver.generate_partial_solutions(episode, icl)
    for p in psols:
        if sol in solver.generate_complete_solutions(p, episode, icl):
            return p
    return None


def peak_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024 if sys.platform == "darwin" else 1024)


def memory_test():

    sn = "vip2025"
    season = get_season(sn)
    solver = TwoDoubleMatchesBitMaskSolver(season)
    print(f"{sys.getsizeof(season) / 1024**2:.2f} MiB")
    ep = 2
    icl = True

    start = peak_mb()

    # sols = solver.solve(ep, icl)
    numsols = solver.get_number_of_solutions(ep, icl)
    print(f"{peak_mb()} nach solve")
    print(f"{timeit.timeit(lambda: print(len(solver.solve(ep, icl))), number=1):.2f} s")
    # print(f"Total: {sys.getsizeof(sols) / 1024**3:.3f} GB")
    # print(f"Number of solutions: {len(sols):,}")
    # print(f"Average per solution: " f"{sys.getsizeof(sols) / len(sols):.1f} bytes")

    print(
        f"Start {start:.0f} MB, danach {peak_mb():.0f} MB, "
        f"+{peak_mb() - start:.0f} MB für {numsols:,} Lösungen"
    )


def check_all_solutions(match_model: str):
    season = ALL_TOY_SEASONS[match_model]
    empty = season.as_empty()
    empty_tsolver = get_solver_from_season(empty)
    empty_bmsolver = get_solver_from_season(empty, True)
    tsolver = get_solver_from_season(season)
    bmsolver = get_solver_from_season(season, True)
    codec = bmsolver.codec

    ep = 0
    icl = False

    sols = empty_tsolver.generate_complete_solutions(frozenset(), ep, True)
    sols = set(sols)
    msols = empty_bmsolver.generate_complete_solutions(0, ep, True)
    msols = set(msols)
    print(f"For match model {match_model} {len(sols)} (t) {len(msols)} (bm)")
    print(tsolver.__class__, bmsolver.__class__)
    count = 0

    reasons_t: list[str | None] = []
    reasons_b: list[str | None] = []
    for se in msols:
        s = codec.decode(se)
        # se = codec.encode(s)
        if (tv := tsolver.find_violation(s, ep, icl)) != (
            bv := bmsolver.find_violation(se, ep, icl)
        ):
            count += 1
            reasons_t.append(tv)
            reasons_b.append(bv)
    return count, Counter(reasons_t), Counter(reasons_b)


def measure(fun):
    s = time.perf_counter()
    fun()
    seconds = time.perf_counter() - s
    tracemalloc.start()
    fun()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return seconds, peak / 1024**2


process = psutil.Process(os.getpid())


def current_mb():
    return process.memory_info().rss / (1024 * 1024)


if __name__ == "__main__":
    # uv run python -m scripts.debug_season
    sn = "vip2025"
    season = get_season(sn)
    bitsolver = get_solver(sn, True)
    tupsolver = get_solver(sn, False)
    ep = 9
    icl = True

    ps1 = 2598683751019756924655085111214080
    sols = bitsolver.generate_complete_solutions(ps1,ep, icl, flag = True)
    sols2 = bitsolver.generate_complete_solutions(ps1, ep, icl, flag=False)
    # solsp = SolutionSpace(bitsolver, sols)
    # plot_probs(solsp)
    print(len(sols), len(set(sols)), len(sols2))

    newsols = set(sols) - set(sols2)
    # Aline Axel

    vios = set()
    # ps = bitsolver.generate_partial_solutions(ep, True)[0]
    # print(ps)
    # ps = 0
    sols_w = bitsolver.generate_partial_solutions(ep, icl)
    sols_o = bitsolver.generate_partial_solutions(ep, icl)
    print(sorted(sols_w) == sorted(sols_o), len(sols_w), len(sols_o))
    print(sols_w[0])
    # for s in newsols:
    #     print(sorted(dict_rep(bitsolver.to_pairs(s)).items()))
    #     if (vio := bitsolver.find_violation(s, ep, icl)) is not None:
    #         # print(bitsolver.to_pairs(s), vio)
    #         vios.add(vio)
            # break
    # print(vios)
    # 1616 instead 1263
    # def fl():
    #     sols = bitsolver.get_number_of_solutions(1, True)
    #     return sols

    # # print(timeit.timeit(fl, number=3), fl())
    # print(fl())

    # season = toy_season_with_dm_for_right

    # fl()
    # print(season.matchboxes)
    # memory_test()

    # sys.exit()
    # sys.exit()

    # ep 0: (136.95136916683987, 18053.242374420166) -> (120.52057558298111, 1303.5055885314941)
    # ep 1: (6.317926584044471, 1036.8769760131836) -> (5.913926417008042, 539.6088104248047)
    # ep 2: (1.5415257080458105, 334.97618103027344) -> (1.4614174580201507, 115.03410339355469)
    # ep = 2
    # icl = True
    # def f():
    #     # sols = bitsolver.solve(ep, icl)
    #     psols = bitsolver.generate_partial_solutions(ep, icl)
    #     num_sols = 0
    #     print(len(psols))
    #     for ps in psols:
    #         gsols = bitsolver.generate_complete_solutions(ps, ep, icl)
    #         # print(len(gsols))
    #         num_sols += len(gsols)
    #     print("len(sols):", num_sols)

    print(tupsolver.__class__)
    print(bitsolver.__class__)

    sys.exit()

    import pandas as pd

    # data = []
    # for sn in ALL_SEASONS:
    #     bitsolver = get_solver(sn, True)
    #     td = {}
    #     print(f"Measuring {sn}...")
    #     for ep in range(1,10):
    #         print(ep)
    #         x = timeit.timeit(
    #             lambda solver=bitsolver, ep=ep: solver.get_number_of_solutions(ep, True), number=3
    #         )
    #         td[ep] = x
    #     data.append(td)
    # df = pd.DataFrame(data, index=ALL_SEASONS)
    # df.to_csv("analytics/time_261207.csv")
    # print(df)

    # from pympler import asizeof
    # solution = next(iter(sols))
