from datetime import datetime, timezone
import math

import pytest

from dart_sim.tycho2 import (
    Tycho2ParseError,
    johnson_v_magnitude,
    parse_tycho2_line,
    propagate_j2000,
)


def _row(
    *,
    source_id: str = "0001 00013 1",
    ra: str = "1.12558209",
    dec: str = "2.26739400",
    pm_ra: str = "27.7",
    pm_dec: str = "-0.5",
    bt: str = "10.488",
    vt: str = "8.670",
) -> str:
    fields = [""] * 32
    fields[0] = source_id
    fields[1] = " "
    fields[2] = ra
    fields[3] = dec
    fields[4] = pm_ra
    fields[5] = pm_dec
    fields[17] = bt
    fields[19] = vt
    return "|".join(fields)


def test_parse_tycho2_main_catalog_fields():
    record = parse_tycho2_line(_row(), source_name="fixture", line_number=12)

    assert record.catalog_id == "TYC 1-13-1"
    assert record.ra_deg == pytest.approx(1.12558209)
    assert record.dec_deg == pytest.approx(2.267394)
    assert record.pm_ra_cosdec_mas_yr == pytest.approx(27.7)
    assert record.pm_dec_mas_yr == pytest.approx(-0.5)
    assert record.bt_mag == pytest.approx(10.488)
    assert record.vt_mag == pytest.approx(8.670)
    assert record.johnson_v_mag == pytest.approx(8.670 - 0.09 * (10.488 - 8.670))


def test_johnson_v_requires_vt_and_uses_bt_color_when_available():
    assert johnson_v_magnitude(10.0, 9.0) == pytest.approx(8.91)
    assert johnson_v_magnitude(None, 9.0) == pytest.approx(9.0)
    assert johnson_v_magnitude(10.0, None) is None


def test_parse_tycho2_allows_missing_motion_and_photometry():
    record = parse_tycho2_line(
        _row(pm_ra="", pm_dec="", bt="", vt=""),
        source_name="fixture",
        line_number=2,
    )

    assert record.pm_ra_cosdec_mas_yr is None
    assert record.pm_dec_mas_yr is None
    assert record.johnson_v_mag is None


def test_x_flag_uses_observed_position_and_its_reference_epochs():
    fields = [""] * 32
    fields[0] = "0001 00041 1"
    fields[1] = "X"
    fields[17] = "13.035"
    fields[19] = "12.235"
    fields[24] = "1.80874194"
    fields[25] = "2.31573611"
    fields[26] = "1.75"
    fields[27] = "1.77"

    record = parse_tycho2_line("|".join(fields))

    assert record.ra_deg == pytest.approx(1.80874194)
    assert record.dec_deg == pytest.approx(2.31573611)
    assert record.ra_epoch_year == pytest.approx(1991.75)
    assert record.dec_epoch_year == pytest.approx(1991.77)
    assert propagate_j2000(record, 2022.0) == pytest.approx(
        (1.80874194, 2.31573611)
    )


def test_parse_tycho2_reports_malformed_rows_with_location():
    with pytest.raises(Tycho2ParseError, match="CAT-E001.*fixture:7"):
        parse_tycho2_line("not-a-catalog-row", source_name="fixture", line_number=7)


def test_proper_motion_propagates_from_j2000():
    record = parse_tycho2_line(
        _row(ra="120", dec="60", pm_ra="3600000", pm_dec="1800000")
    )

    ra, dec = propagate_j2000(record, 2001.0)

    assert ra == pytest.approx(122.0)
    assert dec == pytest.approx(60.5)


def test_datetime_epoch_is_converted_to_decimal_year():
    record = parse_tycho2_line(_row(pm_ra="3600000", pm_dec="0"))

    ra, _ = propagate_j2000(
        record,
        datetime(2000, 7, 2, tzinfo=timezone.utc),
    )

    assert math.isclose(
        ra - record.ra_deg,
        0.5 / math.cos(math.radians(record.dec_deg)),
        rel_tol=0.01,
    )
