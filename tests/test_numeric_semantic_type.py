import json
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from oribi import inspect


def test_same_numeric_values_can_have_different_meanings_without_losing_roles():
    values = [1, 2, 3, 4]
    frame = pd.DataFrame({name: values for name in (
        "latitude", "longitude", "household_count", "district_id", "mean_income", "opaque",
    )})

    context = inspect(frame)
    expected = {
        "latitude": "latitude",
        "longitude": "longitude",
        "household_count": "count",
        "district_id": "identifier",
        "mean_income": "summary_statistic",
        "opaque": None,
    }
    assert {name: context.get_column(name).semantic.semantic_type for name in expected} == expected
    assert context.get_column("district_id").semantic.role == "identifier"
    assert context.get_column("mean_income").semantic.role == "measure"
    assert all(context.get_column(name).logical_type == "numeric" for name in expected)
    assert all(context.get_column(name).semantic.semantic_type_evidence for name in expected if expected[name])

    exported = context.to_dict()
    assert json.loads(context.to_json()) == exported
    by_name = {column["name"]: column for column in exported["columns"]}
    assert by_name["household_count"]["semantic"]["semantic_type"] == "count"
    assert by_name["district_id"]["semantic"]["role"] == "identifier"
    assert "semantic type: count" in context.to_markdown().lower()
    assert "semantic type: count" in context.to_context().lower()


def test_source_declarations_support_opaque_columns_without_changing_the_role():
    frame = pd.DataFrame({name: [1, 2, 3, 4] for name in ("a", "b", "c", "d")})
    frame.attrs["oribi_semantic_types"] = {
        "a": "count", "b": "identifier", "c": "latitude", "d": "summary_statistic",
    }
    declared = inspect(frame)
    plain = inspect(pd.DataFrame({name: frame[name].tolist() for name in frame.columns}))

    for name, meaning in frame.attrs["oribi_semantic_types"].items():
        semantic = declared.get_column(name).semantic
        assert semantic.semantic_type == meaning
        assert semantic.role == plain.get_column(name).semantic.role
        assert "semantic_type_declared" in {item.code for item in semantic.semantic_type_evidence}
    frame.attrs["oribi_semantic_types"]["a"] = "identifier"
    assert declared.get_column("a").semantic.semantic_type == "count"


@pytest.mark.parametrize("values", [
    [1, 2, 2.5, 4],
    [1, 2, -3, 4],
    [1, 2, np.inf, 4],
    [1, 2, None, None],
    [1, 1, 1, 1],
])
def test_invalid_or_sparse_count_values_leave_the_type_unresolved(values):
    frame = pd.DataFrame({"item_count": values})
    frame.attrs["oribi_semantic_types"] = {"item_count": "count"}
    assert inspect(frame).get_column("item_count").semantic.semantic_type is None


def test_conflicting_hints_and_invalid_declarations_remain_unresolved():
    frame = pd.DataFrame({
        "event_count_id": list(range(20)),
        "region_code": [0, 1, 2, 0] * 5,
        "event_id": list(range(20)),
        "item_count": list(range(20)),
    })
    frame.attrs["oribi_semantic_types"] = {"event_id": "count", "item_count": "unsupported"}
    context = inspect(frame)
    for name in frame.columns:
        assert context.get_column(name).semantic.semantic_type is None
    assert {item.code for item in context.get_column("event_count_id").semantic.semantic_type_evidence} == {
        "semantic_type_conflict",
    }
    assert {item.code for item in context.get_column("item_count").semantic.semantic_type_evidence} == {
        "semantic_type_unsupported",
    }


def test_coordinate_names_need_a_valid_matching_axis_and_bounds():
    frame = pd.DataFrame({
        "station_latitude": [1.0, 2.0, 3.0, 4.0],
        "station_longitude": [1.0, 2.0, 3.0, 181.0],
        "other_latitude": [1.0, 2.0, 3.0, 4.0],
    })
    context = inspect(frame)
    assert all(context.get_column(name).semantic.semantic_type is None for name in frame.columns)


def test_count_like_codes_and_misleading_names_do_not_supply_a_type():
    frame = pd.DataFrame({
        "state_count": [0, 1, 2, 0] * 5,
        "county": list(range(20)),
        "latitude_error": list(range(20)),
        "count_unit_price": list(range(20)),
        "id_amount": list(range(20)),
    })
    context = inspect(frame)
    assert all(context.get_column(name).semantic.semantic_type is None for name in frame.columns)

    small = inspect(pd.DataFrame({"state_count": [0, 1, 0, 1]}))
    assert small.get_column("state_count").semantic.semantic_type is None


def test_matching_axes_require_joint_observations():
    frame = pd.DataFrame({
        "lat": [1, 2, 3, None],
        "lon": [None, 1, 2, 3],
    })
    context = inspect(frame)
    assert context.get_column("lat").semantic.semantic_type is None
    assert context.get_column("lon").semantic.semantic_type is None


def test_bounds_and_nullable_counts_are_supported():
    frame = pd.DataFrame({
        "station_lat_deg": pd.array([-90, 0, 90, None], dtype="Float64"),
        "station_lon_deg": pd.array([-180, 0, 180, None], dtype="Float64"),
        "unit_count": pd.array([0, 1, 2, None], dtype="Int64"),
    })
    context = inspect(frame)
    assert context.get_column("station_lat_deg").semantic.semantic_type == "latitude"
    assert context.get_column("station_lon_deg").semantic.semantic_type == "longitude"
    assert context.get_column("unit_count").semantic.semantic_type == "count"
    codes = {e.code for e in context.get_column("station_lat_deg").semantic.semantic_type_evidence}
    assert {"semantic_type_name_hint", "semantic_type_axis_range", "semantic_type_axis_pair"} <= codes


def test_fractional_decimal_counts_are_not_rounded_to_whole_values():
    frame = pd.DataFrame({"item_count": [Decimal("1"), Decimal("2"), Decimal("3.0000000000000001")]})
    assert inspect(frame).get_column("item_count").semantic.semantic_type is None


def test_existing_summary_declaration_supports_an_opaque_column():
    frame = pd.DataFrame({"x": [3, 4, 5]})
    frame.attrs["oribi_summary_statistics"] = {"x": {"statistic": "mean"}}
    context = inspect(frame)
    assert context.get_column("x").semantic.semantic_type == "summary_statistic"
    assert context.get_column("x").semantic.role == "measure"
    assert "semantic_type_declared" in {e.code for e in context.get_column("x").semantic.semantic_type_evidence}


def test_conflicting_summary_declarations_do_not_get_a_numeric_type():
    frame = pd.DataFrame({"x": [3, 4, 5]})
    frame.attrs["oribi_summary_statistics"] = {"x": {"statistic": "mean"}}
    frame.attrs["oribi_semantic_types"] = {"x": "count"}
    assert inspect(frame).get_column("x").semantic.semantic_type is None
