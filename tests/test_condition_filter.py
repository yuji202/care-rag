from care_rag.retrievers import ConditionFilter


def test_condition_filter_rejects_temperature_mismatch() -> None:
    result = ConditionFilter().match(
        record_conditions={
            "gas_system": "CO2/CH4",
            "feed_composition": "50/50",
            "temperature": "273 K",
            "pressure": "1 bar",
            "method": "IAST",
        },
        target_conditions={
            "gas_system": "CO2/CH4",
            "feed_composition": "50/50",
            "temperature": "298 K",
            "pressure": "1 bar",
            "method": "IAST",
        },
    )

    assert not result.is_comparable
    assert "temperature" in result.mismatched


def test_condition_filter_accepts_matched_record() -> None:
    result = ConditionFilter().match(
        record_conditions={
            "gas_system": "CO2/CH4",
            "feed_composition": "50/50",
            "temperature": "298 K",
            "pressure": "1 bar",
            "method": "IAST",
        },
        target_conditions={
            "gas_system": "CO2/CH4",
            "feed_composition": "50/50",
            "temperature": "298 K",
            "pressure": "1 bar",
            "method": "IAST",
        },
    )

    assert result.is_comparable
    assert result.score == 1.0
