from collections import Counter
from typing import override

from line_profiler import profile

from ayto.base import Violation
from ayto.bitmask_solver import BitMaskSolver, Partial
from ayto.codec import Mask, RightBits, iter_bits
from ayto.season import (
    PairSet,
    Person,
    Season,
    Solution,
    dict_rep,
    get_candidates,
    mm_left,
)

from .tuple_solver import TupleSolver


class TwoDoubleMatchesSolver(TupleSolver):

    def __init__(self, season: Season):
        super().__init__(season)
        if season.match_model != "two_double_matches":
            raise ValueError(
                "TwoDoubleMatchesSolver must be instantiated with season with match_model=two_double_matches"
            )

   
    @override
    def find_multiple_match_violation(
        self, sol: PairSet, episode: int
    ) -> Violation | None:
        # VIP2025 allows two double matches, one of those must include mm_person
        knowledge = self.knowledge_cache[(episode, True)]
        mm_person = knowledge.mm
        seated_lefts = [l for l, _ in sol]
        seated_rights = [r for _, r in sol]
        sol_dict = dict_rep(sol)

        mult_lefts = [
            l for l, rs in sol_dict.items() if len(rs) > 1
        ]  # lefts with multiple partners
        mult_rights = [
            e for l in mult_lefts for e in sol_dict[l]
        ]  # rights part of multi match

        if len(mult_lefts) > 2:
            return Violation.TOO_MANY_MULTIPLE_MATCHES

        # if have two double matches, mm must be part of one of them
        if len(mult_lefts) == 2 and (
            (mm_person in seated_rights and mm_person not in mult_rights)
            or (mm_person is not None and mm_person not in seated_rights)
        ):
            return Violation.MM_NOT_IN_MULTIPLE_MATCH

        r_counter = Counter(seated_lefts)
        # no triple matches
        if any(v > 2 for v in r_counter.values()):
            return Violation.MULTIPLE_MATCH_TOO_BIG
        return None

    @override
    def merge_mm_not_in_solution(
        self,
        sol: Solution,
        partial_solutions: list[tuple[Solution, set[Person]]],
        episode: int,
        include_night: bool,
    ) -> list[Solution]:
        knowledge = self.knowledge_cache[(episode, include_night)]
        mm_person = knowledge.mm

        sitting_no_matches = knowledge.get_sitting_no_matches(sol)
        addable_lefts = {
            r: [
                l
                for l in self.season.lefts
                if not (
                    self.no_match(l, r, episode, include_night)
                    or (l, r) in sitting_no_matches
                )
            ]
            for r in self.season.rights
        }

        solutions: set[Solution] = set()
        _, sitting_rights, _ = get_candidates(sol)
        full = set(self.season.rights)
        free_base = full - sitting_rights

        for partial, used in partial_solutions:
            base = sol | partial
            free = free_base - used

            if len(free) == 2:
                # add two matches
                r1, r2 = free
                if r1 == mm_person or r2 == mm_person:
                    for l1 in addable_lefts[r1]:
                        for l2 in addable_lefts[r2]:
                            if l1 == l2:
                                continue

                            x = base | {(l1, r1), (l2, r2)}
                            solutions.add(x)
                else:
                    mm_person_partner = next(l for (l, r) in base if r == mm_person)
                    if mm_person_partner in addable_lefts[r1]:
                        solutions.update(
                            base | {(mm_person_partner, r1), (l2, r2)}
                            for l2 in addable_lefts[r2]
                            if l2 != mm_person_partner
                        )
                    if mm_person_partner in addable_lefts[r2]:
                        solutions.update(
                            base | {(mm_person_partner, r2), (l1, r1)}
                            for l1 in addable_lefts[r1]
                            if l1 != mm_person_partner
                        )
            elif len(free) == 1:
                mr = next(iter(free))
                mml = mm_left(base)
                if mr == mm_person:
                    solutions.update(
                        base | {(l, mr)} for l in addable_lefts[mr] if l != mml
                    )
                else:
                    mm_person_partner = next(l for (l, r) in base if r == mm_person)
                    d = dict_rep(base)
                    # dont add to mm_person if he's already part of double match
                    if len(d[mm_person_partner]) == 2:
                        solutions.update(
                            base | {(l, mr)}
                            for l in addable_lefts[mr]
                            if l != mm_person_partner
                        )
                    else:
                        if mm_person_partner not in addable_lefts[mr]:
                            continue
                        solutions.add(base | {(mm_person_partner, mr)})
        return list(solutions)


class TwoDoubleMatchesBitMaskSolver(BitMaskSolver):
    def __init__(self, season: Season):
        super().__init__(season)
        if season.match_model != "two_double_matches":
            raise ValueError(
                "TwoDoubleMatchesBitMaskSolver must be instantiated with season with match_model=two_double_matches"
            )
    @profile
    @override
    def find_multiple_match_violation(
        self, sol: Mask, episode: int
    ) -> Violation | None:
        codec = self.codec
        R, full = codec.R, codec.full_row

        seated_rights: RightBits = 0
        mult_rights: RightBits = 0
        n_multi = 0
        has_triple = False
        for l in range(codec.L):
            row = (sol >> (l * R)) & full  # partners of left l
            seated_rights |= row
            if row.bit_count() > 1:
                n_multi += 1
                mult_rights |= row
                has_triple |= row.bit_count() > 2
        if n_multi > 2:
            return Violation.TOO_MANY_MULTIPLE_MATCHES

        mm_person = self.knowledge_cache[(episode, True)].mm_mask
        if n_multi == 2 and (
            mm_person & seated_rights
            and not (mm_person & mult_rights)
            or not (mm_person > 0 and mm_person & seated_rights)
        ):
            return Violation.MM_NOT_IN_MULTIPLE_MATCH
        if has_triple:
            return Violation.MULTIPLE_MATCH_TOO_BIG
        return None


    @override
    def merge_mm_not_in_solution(
        self,
        sol: Mask,
        partial_solutions: list[Partial],
        episode: int,
        include_night: bool,
    ) -> list[Mask]:
        knowledge = self.knowledge_cache[(episode, include_night)]
        codec = self.codec
        sitting_no_matches = knowledge.get_sitting_no_matches_mask(sol)

        addable = (
            codec.full_mask
            & ~self.no_match_masks[(episode, include_night)]
            & ~sitting_no_matches
        )
        addable_pairs = [
            [
                (codec.left_of_pair_bit(p), p)
                for p in iter_bits(codec.partners_of_right(addable, r))
            ]
            for r in self.season.rights
        ]

        solutions: list[Mask] = []
        mm_bit = knowledge.mm_mask
        mm_person_idx = mm_bit.bit_length() - 1
        full = codec.full_row
        sitting_rights = codec.rights_in(sol)
        free_base = full & ~(sitting_rights)

        for partial, used in partial_solutions:
            base = sol | partial
            free = free_base & ~used
            n = free.bit_count()

            if n == 2:
                # index of free
                # r1, r2 = codec.members(free)
                low = free & -free  # returns lowest set bit as mask
                r1 = low.bit_length() - 1  # index of lowest bit
                r2 = (free ^ low).bit_length() - 1

                if r2 == mm_person_idx:
                    r1, r2 = r2, r1

                if free & mm_bit:
                    # r1 is mm_person
                    for l1, p1 in addable_pairs[r1]:
                        base1 = base | p1
                        solutions.extend([base1 | p2 for l2, p2 in addable_pairs[r2] if l2 != l1])
                else:

                    mm_person_pair = codec.partners_of_right(base, mm_person_idx)
                    mm_person_partner = codec.left_of_pair_bit(
                        mm_person_pair
                    )  # left with mm_person_
                    new1 = codec.bit(mm_person_partner, r1)
                    new2 = codec.bit(mm_person_partner, r2)
                    if addable & new1:
                        solutions.extend(
                            base | new1 | p2
                            for l2, p2 in addable_pairs[r2]
                            if l2 != mm_person_partner
                        )
                    if addable & new2:
                        solutions.extend(
                            base | new2 | p1
                            for l1, p1 in addable_pairs[r1]
                            if l1 != mm_person_partner
                        )
            elif n == 1:
                mr = free.bit_length() - 1  # free right
                mml = codec.multi_lefts(base)  # left that has double match
                if mr == mm_person_idx:
                    solutions.extend(
                        base | p
                        for l, p in addable_pairs[mr]
                        if not ((1 << l) & mml)
                    )
                else:
                    mm_person_pair = codec.partners_of_right(base, mm_person_idx)
                    mm_person_partner = codec.left_of_pair_bit(
                        mm_person_pair
                    )  # left with mm_person_
                    # dont add to mm_person if he's already part of double match
                    if codec.partners_of_left(base, mm_person_partner).bit_count() == 2:
                        solutions.extend(
                            base | p
                            for l, p in addable_pairs[mr]
                            if l != mm_person_partner
                        )
                    else:
                        new = codec.bit(mm_person_partner, mr)
                        if not (new & addable):
                            continue
                        solutions.append(base | new)
        return solutions

    @override
    def merge_mm_not_in_solution_without_duplicates(
        self,
        sol: Mask,
        partial_solutions: list[Partial],
        episode: int,
        include_night: bool,
    ) -> list[Mask]:
        knowledge = self.knowledge_cache[(episode, include_night)]
        codec = self.codec
        sitting_no_matches = knowledge.get_sitting_no_matches_mask(sol)

        addable = (
            codec.full_mask
            & ~self.no_match_masks[(episode, include_night)]
            & ~sitting_no_matches
        )
        addable_pairs = [
            [
                (codec.left_of_pair_bit(p), p)
                for p in iter_bits(codec.partners_of_right(addable, r))
            ]
            for r in self.season.rights
        ]

        solutions: list[Mask] = []
        mm_bit = knowledge.mm_mask
        mm_person_idx = mm_bit.bit_length() - 1
        full = codec.full_row
        sitting_rights = codec.rights_in(sol)
        free_base = full & ~(sitting_rights)

        for partial, used in partial_solutions:
            base = sol | partial
            free = free_base & ~used
            n = free.bit_count()

            if n == 2:
                # index of free
                # r1, r2 = codec.members(free)
                low = free & -free  # returns lowest set bit as mask
                r1 = low.bit_length() - 1  # index of lowest bit
                r2 = (free ^ low).bit_length() - 1

                if r2 == mm_person_idx:
                    r1, r2 = r2, r1

                bad_r2 = codec.lefts_in(
                    partial & codec.higher_pairs[r2]
                )  # lefts that must not get r2

                ok_p2 = [
                    (l2, p2) for l2, p2 in addable_pairs[r2] if not (1 << l2) & bad_r2
                ]

                if free & mm_bit:
                    # r1 is mm_person
                    for l1, p1 in addable_pairs[r1]:
                        base1 = base | p1
                        solutions.extend([base1 | p2 for l2, p2 in ok_p2 if l2 != l1])
                else:
                    bad_r1 = codec.lefts_in(partial & codec.higher_pairs[r1])
                    ok_p1 = [
                        (l2, p2)
                        for l2, p2 in addable_pairs[r1]
                        if not (1 << l2) & bad_r1
                    ]

                    mm_person_pair = codec.partners_of_right(base, mm_person_idx)
                    mm_person_partner = codec.left_of_pair_bit(
                        mm_person_pair
                    )  # left with mm_person_
                    new1 = codec.bit(mm_person_partner, r1)
                    new2 = codec.bit(mm_person_partner, r2)
                    if addable & new1:
                        solutions.extend(
                            base | new1 | p2
                            for l2, p2 in ok_p2  # addable_pairs[r2]
                            if l2 != mm_person_partner
                        )
                    if addable & new2:
                        solutions.extend(
                            base | new2 | p1
                            for l1, p1 in ok_p1  # addable_pairs[r1]
                            if l1 != mm_person_partner
                        )
            elif n == 1:
                mr = free.bit_length() - 1  # free right
                mml = codec.multi_lefts(base)  # left that has double match
                if mr == mm_person_idx:
                    solutions.extend(
                        base | p
                        for l, p in addable_pairs[mr]
                        if not ((1 << l) & mml)
                        # base | {(l, mr)} for l in addable_pairs[mr] if l != mml
                    )
                else:
                    mm_person_pair = codec.partners_of_right(base, mm_person_idx)
                    mm_person_partner = codec.left_of_pair_bit(
                        mm_person_pair
                    )  # left with mm_person_
                    # dont add to mm_person if he's already part of double match
                    if codec.partners_of_left(base, mm_person_partner).bit_count() == 2:
                        bad = codec.lefts_in(partial & codec.higher_pairs[mr])
                        ok_p = [
                            (l2, p2)
                            for l2, p2 in addable_pairs[mr]
                            if not (1 << l2) & bad
                        ]
                        solutions.extend(
                            base | p
                            for l, p in ok_p  # addable_pairs[mr]
                            if l != mm_person_partner
                        )
                    else:
                        new = codec.bit(mm_person_partner, mr)
                        if not (new & addable):
                            continue
                        solutions.append(base | new)
        return solutions
