from typing import override

from ayto.base import NoMatchReason, Violation
from ayto.bitmask_solver import BitMaskSolver
from ayto.codec import Mask, RightBits
from ayto.season import (
    Pair,
    PairSet,
    Person,
    Season,
    Solution,
    dict_rep,
    get_candidates,
)

from .tuple_solver import TupleSolver


class DoubleMatchPairSolver(TupleSolver):
    def __init__(self, season: Season):
        super().__init__(season)
        if season.match_model != "double_match_pair":
            raise ValueError(
                "DoubleMatchPairSolver must be instantiated with season with match_model=double_match_pair"
            )

    @override
    def no_match_reason(
        self, l: Person, r: Person, episode: int, include_night: bool
    ) -> NoMatchReason | None:

        knowledge = self.knowledge_cache[(episode, include_night)]
        if (l, r) in knowledge.mb_no_matches:
            return NoMatchReason.MATCHBOX_FALSE
        if episode >= self.season.double_match_pair_known:
            no_matches: list[Pair] = knowledge.mb_no_matches

            if r in self.season.double_match_pair:
                for dmr in self.season.double_match_pair:
                    if (l, dmr) in no_matches:
                        return NoMatchReason.MATCHBOX_FALSE_FOR_DOUBLE_MATCH_PAIR
        return super().no_match_reason(l, r, episode, include_night)

    @override
    def find_multiple_match_violation(
        self, sol: PairSet, episode: int
    ) -> Violation | None:
        if super_vio := super().find_multiple_match_violation(sol, episode):
            return super_vio

        if episode >= self.season.double_match_pair_known:
            # lefts that partner with double_match_pair
            dml = [l for (l, r) in sol if r in self.season.double_match_pair]
            if len(dml) > 1 and dml[0] != dml[1]:
                return Violation.DOUBLE_MATCH_PAIR_DO_NOT_HAVE_SAME_MATCH

            sol_dict = dict_rep(sol)

            # lefts with multiple partners
            mult_lefts = [l for l, rs in sol_dict.items() if len(rs) > 1]
            if len(mult_lefts) > 0:
                mult_left = mult_lefts[0]
                mult_rights = sol_dict[mult_left]
                if len(mult_rights) == 2 and set(self.season.double_match_pair) != set(
                    mult_rights
                ):
                    return Violation.DOUBLE_MATCH_LEFTS_NOT_DOUBLE_MATCH_PAIR

        return None

    @override
    def merge_mm_not_in_solution(
        self,
        sol: Solution,
        partial_solutions: list[tuple[Solution, set[Person]]],
        episode: int,
        include_night: bool,
    ) -> list[Solution]:

        if episode < self.season.double_match_pair_known:
            return super().merge_mm_not_in_solution(
                sol, partial_solutions, episode, include_night
            )

        solutions: list[Solution] = []
        knowledge = self.knowledge_cache[(episode, include_night)]
        sitting_no_matches = knowledge.get_sitting_no_matches(sol)
        _, sitting_rights, _ = get_candidates(sol)
        full = set(self.season.rights)
        free_base = full - sitting_rights

        for partial, used in partial_solutions:
            ten_matches = sol.union(partial)
            free = free_base - used

            # right that is missing in solution
            mr = free.pop()

            if mr not in self.season.double_match_pair:
                continue
            # find left that pairs with one person of double_match_pair
            dm_left = next(
                l for (l, r) in ten_matches if r in self.season.double_match_pair
            )
            if (dm_left, mr) in sitting_no_matches:
                continue
            solutions.append(ten_matches | {(dm_left, mr)})

        return solutions


class DoubleMatchPairBitMaskSolver(BitMaskSolver):
    def __init__(self, season: Season):
        super().__init__(season)
        if season.match_model != "double_match_pair":
            raise ValueError(
                "DoubleMatchPairBitMaskSolver must be instantiated with season with match_model=double_match_pair"
            )

    @override
    def no_match_reason(
        self, l: Person, r: Person, episode: int, include_night: bool
    ) -> NoMatchReason | None:

        codec = self.codec
        knowledge = self.knowledge_cache[(episode, include_night)]
        if episode >= self.season.double_match_pair_known:
            if knowledge.mb_no_matches_mask & codec.bit(l, r):
                return NoMatchReason.MATCHBOX_FALSE

            mask = codec.encode({(l, dmr) for dmr in self.season.double_match_pair})
            if (
                r in self.season.double_match_pair
                and mask & knowledge.mb_no_matches_mask
            ):
                return NoMatchReason.MATCHBOX_FALSE_FOR_DOUBLE_MATCH_PAIR

        return super().no_match_reason(l, r, episode, include_night)

    @override
    def find_multiple_match_violation(
        self, sol: Mask, episode: int
    ) -> Violation | None:

        codec = self.codec
        if super_vio := super().find_multiple_match_violation(sol, episode):
            return super_vio

        if episode >= self.season.double_match_pair_known:
            dmr1, dmr2 = self.season.double_match_pair
            # lefts that partner with double_match_pair
            # dml = [l for (l, r) in sol if r in self.season.double_match_pair]
            dml = codec.partners_of_right(sol, dmr1) | codec.partners_of_right(
                sol, dmr2
            )
            if dml.bit_count() > 1 and codec.lefts_in(m=dml).bit_count() > 1:
                return Violation.DOUBLE_MATCH_PAIR_DO_NOT_HAVE_SAME_MATCH

            # lefts with multiple partners
            mult_lefts = codec.multi_lefts(
                sol
            )  # [l for l, rs in sol_dict.items() if len(rs) > 1]
            if mult_lefts.bit_count() > 0:
                mult_left = mult_lefts.bit_length() - 1  # first multi left
                mult_rights = codec.partners_of_left(
                    sol, mult_left
                )  # rights in multi match
                if mult_rights.bit_count() == 2 and mult_rights != (
                    (1 << dmr1) | (1 << dmr2)
                ):
                    return Violation.DOUBLE_MATCH_LEFTS_NOT_DOUBLE_MATCH_PAIR
        return None

    @override
    def merge_mm_not_in_solution_without_duplicates(
        self,
        sol: Mask,
        partial_solutions: list[tuple[Mask, RightBits]],
        episode: int,
        include_night: bool,
    ) -> list[Mask]:

        codec = self.codec

        if episode < self.season.double_match_pair_known:
            return super().merge_mm_not_in_solution(
                sol, partial_solutions, episode, include_night
            )

        solutions: list[Mask] = []
        knowledge = self.knowledge_cache[(episode, include_night)]
        sitting_no_matches = knowledge.get_sitting_no_matches_mask(sol)
        dmr1, dmr2 = self.season.double_match_pair
        full = codec.full_row
        sitting_rights = codec.rights_in(sol)
        free_base = full & ~(sitting_rights )

        for partial, used in partial_solutions:
            base_matches = sol | partial
            free = free_base & ~used

            # right that is missing in solution
            mr = free.bit_length() - 1

            if mr not in self.season.double_match_pair:
                continue

            # find pair of other in double match pair
            dm_pair = codec.partners_of_right(
                base_matches, dmr1
            ) | codec.partners_of_right(base_matches, dmr2)
            dm_left = codec.left_of_pair_bit(dm_pair)
            new = codec.bit(dm_left, mr)
            if new & sitting_no_matches:
                continue
            solutions.append(base_matches | new)

        return solutions
