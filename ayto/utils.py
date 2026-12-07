import time
from collections.abc import Callable, Collection, Iterable
from functools import wraps
from typing import Literal, overload

import pandas as pd

from ayto.bitmask_solver import BitMaskSolver
from ayto.codec import Codec
from ayto.double_match_for_right_solver import (
    DoubleMatchForRightBitMaskSolver,
    DoubleMatchForRightSolver,
)
from ayto.double_match_pair_solver import (
    DoubleMatchPairBitMaskSolver,
    DoubleMatchPairSolver,
)
from ayto.season import (
    Matchboxes,
    Night,
    Pair,
    Person,
    Season,
    Solution,
    matchboxes_from_list,
)
from ayto.triple_match_solver import TripleMatchBitMaskSolver, TripleMatchSolver
from ayto.tuple_solver import TupleSolver
from ayto.two_double_matches_solver import (
    TwoDoubleMatchesBitMaskSolver,
    TwoDoubleMatchesSolver,
)


def validate_nights(
    nights: list[tuple[list[str], list[str], int]],
    lefts: tuple[str, ...],
    rights: tuple[str, ...],
) -> None:
    """Check if nights are fine"""

    # make sure all pairs are valid pairs and there are no duplicates
    for i, (plefts, prights, lights) in enumerate(nights):
        seated_lefts: list[str] = []
        seated_rights: list[str] = []

        for l, r in zip(plefts, prights):
            if l in lefts and r in rights:
                # check that we don't have double seatings
                if l in seated_lefts or r in seated_rights:
                    raise ValueError(
                        f"Either {l} or {r} has already been seated  in night {i}"
                    )
                seated_lefts.append(l)
                seated_rights.append(r)
            elif l in rights and r in lefts:
                raise ValueError(f"Pair {(l, r)} is in the wrong order in night {i}")
            else:
                raise ValueError(f"'{l}' or '{r}' is neither in the list of women or men for lefts={lefts} and rights={rights} in night {i}")
        if not 0 <= lights <= 10:
            raise ValueError(f"Number of lights not possible in night {i}")


def validate_matchboxes(
    matchboxes: list[tuple[int, tuple[str, str], bool, bool]],
    lefts: tuple[str, ...],
    rights: tuple[str, ...],
):
    pairs: set[tuple[str, str]] = set()
    for _, (l, r), _, _ in matchboxes:
        if (l, r) in pairs or (r, l) in pairs:
            raise ValueError(f"{(l, r)} appears more than once in matchboxes")
        if l in lefts and r in rights:
            pairs.add((l, r))
        elif l in rights and r in lefts:
            raise ValueError(f"Pair {(l, r)} is in the wrong order in matchboxes")
        else:
            raise ValueError(f"{l} or {r} is not a valid name")


def make_pair_list(
    lefts: Iterable[Person], rights: Iterable[Person]
) -> tuple[Pair, ...]:
    return tuple((l, r) for l, r in zip(lefts, rights))


def read_data_from_excel(
    sn: str,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[Night, ...],
    Matchboxes,
    str | None,
    Solution,
]:

    dfs = pd.read_excel(f"data/seasons/{sn}.xlsx", sheet_name=None, header=0)
    dfcand: pd.DataFrame = dfs["Candidates"]
    lefts: tuple[str, ...] = tuple(dfcand["left"].dropna().tolist())
    rights: tuple[str, ...] = tuple(dfcand["right"].dropna().tolist())
    dmlist = dfcand["mm"].dropna().tolist() if "mm" in dfcand.columns else []
    if len(dmlist) > 1:
        raise ValueError(f"More than one DM in Candidates sheet for {sn}")

    dm: str | None = dmlist[0] if len(dmlist) == 1 else None
    if dm and dm in lefts:
        raise ValueError(f"{dm} is part of lefts (the smaller gender group)")

    dfnights = dfs["Nights"]
    nights: tuple[Night, ...] = ()
    night_args: list[tuple[list[str], list[str], int]] = []
    if sn != "vip2026":
        night_args = []
        for row in dfnights.values.tolist():
            if row[-1] == "-" or row[-1] == "sold":
                night_args.append(night_args[-1])
                continue
            nlefts: list[str] = [str(x) for x in dfnights.columns[:-1]]
            nrights: list[str] = [str(x) for x in row[:-1]]  # pyright: ignore[reportAny]
            numlights: int = int(row[-1])  # pyright: ignore[reportAny]
            night_args.append((nlefts, nrights, numlights))

    else:
        pairspnight = [
            zip(list(dfnights.columns[:-1]), row[:-1])
            for row in dfnights.values.tolist()
        ]
        pairspnight = [
            tuple(
                filter(lambda x: not pd.isna(x[1]), pairs)  # pyright: ignore[reportAny]
            )
            for pairs in pairspnight
        ]
        night_args = [
            (
                [p[0] for p in pairs],
                [p[1] for p in pairs],
                int(dfnights["lights"].iloc[i]),  # pyright: ignore[reportAny]
            )
            for i, pairs in enumerate(pairspnight)
        ]

    validate_nights(night_args, lefts, rights)

    dfmatchboxes = dfs["Matchboxes"]

    def to_bool(s: str | bool) -> bool:
        if isinstance(s, bool):
            return s
        return s.lower().strip() == "true"

    matchbox_args: list[tuple[int, tuple[str, str], bool, bool]] = [
        (
            int(row[0]),
            (row[1], row[2]),
            to_bool(row[3]),
            to_bool(row[4]),
        )  # pyright: ignore[reportAny]
        for row in dfmatchboxes.values.tolist()
        if row[3] != "sold"
    ]

    validate_matchboxes(matchbox_args, lefts, rights)

    matchboxes = matchboxes_from_list(
        [
            (ep, (lefts.index(l), rights.index(r)), res, bf)
            for ep, (l, r), res, bf in matchbox_args
        ]
    )

    solution: Solution = Solution()
    dfsolution = dfs.get("Solution")
    if dfsolution is not None:
        solution = Solution(
            make_pair_list(
                map(lefts.index, dfsolution["left"]),
                map(rights.index, dfsolution["right"]),
            )
        )
    else:
        solution = Solution()

    nights = tuple(
        Night(
            frozenset(make_pair_list(map(lefts.index, ls), map(rights.index, rs))),
            light,
        )
        for ls, rs, light in night_args
    )

    return lefts, rights, nights, matchboxes, dm, solution


def sols_as_df(sols: list[Solution]) -> pd.DataFrame:
    rows = [{r: l for (l, r) in s} for s in sols]
    df = pd.DataFrame(rows)
    return df


def get_season(sn: str) -> Season:
    import json

    lefts, rights, nights, matchboxes, _, solution = read_data_from_excel(sn)
    args = (sn, lefts, rights, nights, matchboxes, solution)
    with open(f"data/season_configs/{sn}.json") as f:
        logic_args: dict[str, object] = json.load(f)  # pyright: ignore[reportAny]
    season = Season(*args, **logic_args)  # pyright: ignore[reportArgumentType]

    return season


@overload
def get_solver(sn: str, bitmask: Literal[True]) -> BitMaskSolver: ...


@overload
def get_solver(sn: str, bitmask: Literal[False] = False) -> TupleSolver: ...


def get_solver(sn: str, bitmask: bool = True) -> TupleSolver | BitMaskSolver:
    season = get_season(sn)
    return get_solver_type(season, bitmask)(season)


@overload
def get_solver_from_season(season: Season, bitmask: Literal[True]) -> BitMaskSolver: ...


@overload
def get_solver_from_season(
    season: Season, bitmask: Literal[False] = False
) -> TupleSolver: ...


def get_solver_from_season(
    season: Season, bitmask: bool = True
) -> TupleSolver | BitMaskSolver:
    return get_solver_type(season, bitmask)(season)


@overload
def get_solver_type(season: Season, bitmask: Literal[True]) -> type[BitMaskSolver]: ...


@overload
def get_solver_type(
    season: Season, bitmask: Literal[False] = False
) -> type[TupleSolver]: ...


def get_solver_type(
    season: Season, bitmask: bool = True
) -> type[TupleSolver] | type[BitMaskSolver]:
    if bitmask:
        match season.match_model:
            case "double_match":
                return BitMaskSolver
            case "double_match_pair":
                return DoubleMatchPairBitMaskSolver
            case "two_double_matches":
                return TwoDoubleMatchesBitMaskSolver
            case "double_match_for_right":
                return DoubleMatchForRightBitMaskSolver
            case "triple_match":
                return TripleMatchBitMaskSolver
            case _:
                raise ValueError(f"Unknown match model {season.match_model} for season")
    else:
        match season.match_model:
            case "double_match":
                return TupleSolver
            case "double_match_pair":
                return DoubleMatchPairSolver
            case "two_double_matches":
                return TwoDoubleMatchesSolver
            case "double_match_for_right":
                return DoubleMatchForRightSolver
            case "triple_match":
                return TripleMatchSolver
            case _:
                raise ValueError(f"Unknown match model {season.match_model} for season")


def index_to_episode(i: int) -> int:
    return 2 * (i + 1) + 1


def time_it[**P, R](inner: Callable[P, R]) -> Callable[P, R]:
    @wraps(inner)
    def c_inner(*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.time()
        res = inner(*args, **kwargs)
        end = time.time()
        print(f"=== time needed for {inner.__name__}: {(end - start):0.3f}s ===")
        return res

    return c_inner


def compare_solution_lists(
    sols1: Collection[Solution], sols2: Collection[Solution]
) -> bool:
    """Compares the elements of two solutions lists, assumes every solution is complete and over the same L lefts and R rights"""
    ls, rs = zip(*next(iter(sols1)))
    codec = Codec(len(set(ls)), len(list(rs)))
    return sorted(map(codec.encode, sols1)) == sorted(map(codec.encode, sols2))
