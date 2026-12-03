# aytogermany

`aytogermany` berechnet die Perfect Match Wahrscheinlichkeiten für die deutsche RTL+ Shows *Are You the One* und *Are You the One Realitystars in Love*. Auf meiner [Webpage](https://proxophy.github.io/ayto/) findet ihr die berechneten Warscheinlichkeiten für alle 13 Staffeln.

`aytogermany` computes the perfect match probabilities from the German RTL+ shows *Are You the One* und *Are You the One Realitystars in Love*. On my [Webpage](https://proxophy.github.io/ayto/) you find the computed probabilities for all 13 seasons. 


## Installation and use

The packet manager [`uv`](https://docs.astral.sh/uv/) is used for this project.
To download all the necessary packages, call

```shell
uv sync
```

Run the programm_person via `main.py`. Available seasons are: `"normalo2020","normalo2021", "normalo2022", "normalo2023",  "normalo2024",   "normalo2025", "normalo2026", "vip2021", "vip2022",  "vip2023", "vip2024", "vip2025",  "vip2026"`. By default all seasons constraints are used, set the flag `--end` to compute the results until a chosen week, the weeks are indexed starting from 0.

```shell
# All seasons constraints are used
uv run main.py vip2026 

# Use information from up to week 3 (starting from week 0)
uv run main.py vip2026 --end 3

# Print out further information about the generated solutions
uv run main.py vip2026 --analyze 

# Plot the match probabilities
uv run main.py vip2026 --plot
```

### Tests

There are three test files:

- test_numsols.py: compare the number of solutions from the solver to precomputed and tested numbers
- test_seasonsolution.py: tests if the season's solution is possible with the constraints for a simple sanity check
- test_solver_logic.py: Tests that cover smaller pieces of the logic, not covering everything currently

```shell
 uv run python -m unittest discover -s tests -v
```
