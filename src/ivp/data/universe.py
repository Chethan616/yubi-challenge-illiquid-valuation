"""Static domain vocabulary shared by the simulator, loaders and model."""

from __future__ import annotations

RATINGS: tuple[str, ...] = ("AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-")
RATING_INDEX = {r: i for i, r in enumerate(RATINGS)}

# Coarse rating groups used for dynamic market factors and Mondrian calibration.
RATING_GROUPS: tuple[str, ...] = ("AAA", "AA", "A", "BBB")


def rating_group(rating: str) -> int:
    r = rating.rstrip("+-")
    return RATING_GROUPS.index(r)


SECTORS: tuple[str, ...] = (
    "PSU",
    "Banking",
    "Infrastructure",
    "Power",
    "Manufacturing",
    "NBFC",
    "Housing Finance",
    "Microfinance",
)

SENIORITIES: tuple[str, ...] = ("secured", "unsecured", "subordinated")

# Shift used by the shifted-log spread transform x = log(s + S0). Allows
# slightly negative Z-spreads (quasi-sovereign PSU paper) while keeping
# spread dynamics multiplicative / heteroskedastic in level.
SPREAD_SHIFT = 0.0025
