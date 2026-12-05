import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opendecoy.catchers import CATCHER_NAMES, format_catcher_name


def test_catcher_names_lookup_known_catchers():
    assert CATCHER_NAMES[543309] == "Kyle Higashioka"
    assert CATCHER_NAMES[592663] == "J.T. Realmuto"
    assert CATCHER_NAMES[608348] == "Carson Kelly"
    assert CATCHER_NAMES[669134] == "Luis Campusano"
    assert CATCHER_NAMES[695600] == "Carter Jensen"


def test_format_catcher_name_handles_int_str_and_unknown():
    assert format_catcher_name(543309) == "Kyle Higashioka"
    assert format_catcher_name("592663") == "J.T. Realmuto"
    assert format_catcher_name(" 608348 ") == "Carson Kelly"
    assert format_catcher_name(9999999) == "Catcher 9999999"
    assert format_catcher_name("unknown") == "Catcher unknown"
