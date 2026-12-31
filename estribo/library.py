"""The library screen's question (phase 23): the drones that come with Jineta, compared.

As the other questions, it changes nothing; putting one of them to use is Builder's
(`library-drone`), as opening any other file.

    library:list    every drone of the library: what it is for, its numbers with their
                    origins, its sources, why it cannot be opened in the hangar
"""

from functools import cache
from typing import Any

from taller.library import FLOWN, ORIGINS, compared

MOST = 3  # drones side by side


@cache
def _shown() -> dict[str, Any]:
    return dict(drones=compared(), origins=[*ORIGINS, FLOWN], most=MOST)


def shelf(app, arg) -> dict[str, Any]:
    return _shown()


QUESTIONS = {"library:list": shelf}
