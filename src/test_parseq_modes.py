from adapters import STRHubAdapter
from parseq_modes import MODES, get_mode, set_mode

print("Loading PARSeq...")

adapter = STRHubAdapter("parseq")

default = get_mode(adapter)

print("DEFAULT MODE:", default)

for mode, expected in MODES.items():
    actual = set_mode(adapter, mode)

    assert actual["decode_ar"] == expected[0]
    assert actual["refine_iters"] == expected[1]

    print(mode, actual, "OK")

print("ALL MODE CHECKS PASSED")
