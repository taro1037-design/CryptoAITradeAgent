"""Primitives must fail fast on invalid values (design principle 16)."""

from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from core.domain.primitives import Price, Quantity, UnixNanos, to_decimal


class TestToDecimal:
    def test_float_does_not_route_through_binary_representation(self) -> None:
        assert to_decimal(0.1) == Decimal("0.1")
        assert to_decimal(0.1) != Decimal(0.1)  # noqa: RUF032 — the point of the test

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_rejects_non_finite(self, bad: float) -> None:
        with pytest.raises(ValueError, match="non-finite"):
            to_decimal(bad)

    def test_rejects_unparseable_string(self) -> None:
        with pytest.raises(ValueError, match="not a decimal"):
            to_decimal("not-a-number")

    def test_rejects_wrong_type(self) -> None:
        with pytest.raises(TypeError):
            to_decimal([1])


class TestPrice:
    def test_quantizes_to_precision(self) -> None:
        assert str(Price("100.126", 2)) == "100.13"
        assert str(Price("100.124", 2)) == "100.12"

    def test_is_immutable(self) -> None:
        p = Price("1", 2)
        with pytest.raises(AttributeError):
            p.foo = 1  # type: ignore[attr-defined]

    def test_negative_prices_allowed(self) -> None:
        # Some instruments legitimately trade below zero; rejecting here would be a
        # domain assumption, not a correctness guarantee.
        assert Price("-5", 2).value == Decimal("-5.00")

    def test_arithmetic_preserves_type_and_precision(self) -> None:
        result = Price("100", 2) + Price("0.005", 2)
        assert isinstance(result, Price)
        assert result.precision == 2

    def test_comparison_against_plain_numbers(self) -> None:
        assert Price("100", 2) > 99
        assert Price("100", 2) == Decimal("100")

    @pytest.mark.parametrize("bad_precision", [-1, 19, 2.5, True])
    def test_rejects_invalid_precision(self, bad_precision: object) -> None:
        with pytest.raises((ValueError, TypeError)):
            Price("1", bad_precision)  # type: ignore[arg-type]


class TestQuantity:
    def test_rejects_negative(self) -> None:
        with pytest.raises(ValueError, match="must not be negative"):
            Quantity(-1)

    def test_subtraction_below_zero_raises_rather_than_wrapping(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            Quantity(1) - Quantity(2)

    def test_is_zero(self) -> None:
        assert Quantity(0).is_zero
        assert not Quantity("0.00000001").is_zero

    @given(a=st.decimals(min_value=0, max_value=10**6, places=4))
    def test_roundtrip_through_decimal_is_exact(self, a: Decimal) -> None:
        assert Quantity(a, 4).value == a.quantize(Decimal("0.0001"))


class TestUnixNanos:
    def test_rejects_seconds_passed_as_nanos(self) -> None:
        # The single most common timestamp bug: passing epoch seconds where nanos
        # are expected silently produces a 1970 date.
        with pytest.raises(ValueError, match="outside plausible range"):
            UnixNanos(1_700_000_000)

    def test_rejects_millis_passed_as_nanos(self) -> None:
        with pytest.raises(ValueError, match="outside plausible range"):
            UnixNanos(1_700_000_000_000)

    def test_accepts_zero_as_sentinel(self) -> None:
        assert int(UnixNanos(0)) == 0

    def test_rejects_negative(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            UnixNanos(-1)

    def test_rejects_bool(self) -> None:
        with pytest.raises(TypeError):
            UnixNanos(True)

    def test_naive_datetime_is_rejected_as_ambiguous(self) -> None:
        with pytest.raises(ValueError, match="naive datetime"):
            UnixNanos.from_iso("2024-01-01T00:00:00")

    def test_iso_roundtrip(self) -> None:
        text = "2024-06-15T12:30:45+00:00"
        assert UnixNanos.from_iso(text).to_iso() == text

    def test_arithmetic_is_plain_int(self) -> None:
        t = UnixNanos.from_iso("2024-01-01T00:00:00+00:00")
        assert int(t) + 1 == int(t) + 1
        assert UnixNanos(int(t) + 1) > t

    def test_conversions(self) -> None:
        t = UnixNanos.from_millis(1_704_067_200_000)
        assert t.as_millis == 1_704_067_200_000
        assert t.as_seconds == 1_704_067_200.0
