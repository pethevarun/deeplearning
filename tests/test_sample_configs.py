import json
from pathlib import Path
import pytest
from tsbench.deep.common import ModelSpec, get_spec, sample_configs

D_VARIANTS = ["nbeats", "nbeats_norm", "dlinear", "dlinear_norm"]
FIXTURE = json.loads(Path(__file__).parent.joinpath("fixtures", "d_sample_configs.json").read_text())

@pytest.mark.parametrize("variant", D_VARIANTS)
def test_d_draws_identical_to_pre_hook_snapshot(variant):
    got = json.loads(json.dumps(sample_configs(get_spec(variant), n=12)))
    assert got == FIXTURE[variant]

def _spec(check):
    return ModelSpec(build=None, default_cfg=dict(a=0, b=0), space=dict(a=[0, 1, 2], b=[0, 1]), check_cfg=check)

def test_rejected_configs_never_returned_and_count_reached(capsys):
    check = lambda c: f"a={c['a']} not allowed" if c["a"] == 2 and c["b"] == 1 else None
    cfgs = sample_configs(_spec(check), n=5)
    assert len(cfgs) == 5 and all(check(c) is None for c in cfgs)
    assert "rejected cfg" in capsys.readouterr().out

def test_loop_is_bounded_and_short_list_is_reported(capsys):
    check = lambda c: None if c == dict(a=0, b=0) else "no"
    cfgs = sample_configs(_spec(check), n=12)
    assert cfgs == [dict(a=0, b=0)]
    assert "WARNING: only 1 of 12" in capsys.readouterr().out

def test_invalid_default_raises():
    with pytest.raises(ValueError):
        sample_configs(_spec(lambda c: "bad"), n=3)
