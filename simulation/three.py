"""Select count-three episodes by the requested goal, independent of policy outcomes."""

import json
import re
import sys
from pathlib import Path

OUT = Path("outputs/robomme_counting_three")
K = {"StopCube": 4, "PickXtimes": 7, "SwingXtimes": 9, "BinFill": 7}
WORDS = "zero one two three four five".split()


def count(task, goal):
    if task == "StopCube":
        return (
            "first second third fourth fifth".split().index(
                re.search(r"(?:the|its) (\w+) (?:time|visit)", goal)[1]
            )
            + 1
        )
    if task == "BinFill":
        numbers = re.findall(r"(\w+) (?:red|blue|green) cubes?\b", goal)
        assert numbers, goal
        return sum(WORDS.index(n) for n in numbers)
    m = re.search(r"(\w+) times", goal)
    return WORDS.index(m[1]) if m else 1


def target(task, base):
    if task == "StopCube":
        return int(base.stop_time)
    if task == "BinFill":
        return sum(int(getattr(base, f"{c}_cubes_target_number")) for c in ("red", "green", "blue"))
    return int(base.num_repeats)


