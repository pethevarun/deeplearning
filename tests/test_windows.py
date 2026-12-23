from tsbench.baselines import usable_windows


def test_usable_windows_guard():
    ok, skipped = usable_windows([14, 252, 400], 8640)
    assert ok == [14, 252]
    assert skipped == [400]
    assert all(d * 24 <= 8640 for d in ok)