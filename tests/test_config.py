"""Config files are valid and point at things that exist."""

from pathlib import Path

from tests.conftest import PROJECT_ROOT


def test_config_loads(config):
    for section in ("sensor", "detector", "depth_filter", "tracking", "counting", "logging"):
        assert section in config, f"config.json missing section '{section}'"


def test_exp_file_exists(config):
    assert (PROJECT_ROOT / config.detector["exp_file"]).is_file()


def test_input_size_is_stride_aligned(config):
    h, w = config.detector["input_size"]
    assert h % 32 == 0 and w % 32 == 0, "YOLOX input size must be a multiple of 32"


def test_config_num_classes_matches_exp(config):
    from yolox.exp import get_exp

    exp = get_exp(str(PROJECT_ROOT / config.detector["exp_file"]), None)
    assert config.detector["num_classes"] == exp.num_classes


def test_zones_load_and_are_well_formed(config):
    zones = config.load_zones()
    assert zones, "zones.json defines no gates"
    for gate_id, gate in zones.items():
        line = gate["counting_line"]
        assert len(line["start"]) == 2 and len(line["end"]) == 2, gate_id
        assert len(gate["roi_zone"]["polygon"]) >= 3, gate_id
