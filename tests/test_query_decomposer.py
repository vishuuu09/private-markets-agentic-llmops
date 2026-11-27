
import pytest

from app.services.query_decomposer import QueryDecomposer


def test_decomposes_two_part_question():
    decomposer = QueryDecomposer()

    result = decomposer.decompose(
        "What should teams document during valuation, "
        "and what financial risks should they assess?"
    )

    assert len(result) == 2
    assert "document during valuation" in result[0]
    assert "financial risks" in result[1]


def test_keeps_single_part_question():
    decomposer = QueryDecomposer()

    result = decomposer.decompose(
        "What financial risks should investors assess?"
    )

    assert len(result) == 1


def test_rejects_empty_question():
    decomposer = QueryDecomposer()

    with pytest.raises(ValueError):
        decomposer.decompose("   ")
