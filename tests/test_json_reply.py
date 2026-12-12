import pytest

from arrcheck.json_reply import estimate_tokens, parse_json_response


@pytest.mark.parametrize(
    "text",
    [
        '{"a": [1, 2]}',
        '  {"a": [1, 2]}\n',
        '```json\n{"a": [1, 2]}\n```',
        '```\n{"a": [1, 2]}\n```',
        '```JSON\n{"a": [1, 2]}\n```\n',
        'Here is the result:\n```json\n{"a": [1, 2]}\n```',
    ],
)
def test_parse_json_tolerates_code_fences(text):
    assert parse_json_response(text) == ({"a": [1, 2]}, None)


@pytest.mark.parametrize("text", ["", "no json here", '```json\n{"a": [1, 2\n```', '{"a": 1'])
def test_parse_json_reports_error(text):
    value, error = parse_json_response(text)
    assert value is None
    assert error


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ('{"verdict": "SUPPORTED", "verdict": "POTENTIAL_CONTRADICTION"}', "verdict"),
        ('{"results": [{"item_id": "A1", "confidence": 0.1, "confidence": 0.9}]}', "confidence"),
        ('```json\n{"a": 1, "a": 1}\n```', "a"),
    ],
)
def test_parse_json_rejects_duplicate_object_keys(text, key):
    assert parse_json_response(text) == (None, f"duplicate object key '{key}'")


def test_parse_json_accepts_the_same_key_in_different_objects():
    text = '{"results": [{"item_id": "A1"}, {"item_id": "B6"}], "item_id": "top"}'
    value, error = parse_json_response(text)
    assert error is None
    assert [row["item_id"] for row in value["results"]] == ["A1", "B6"]


@pytest.mark.parametrize(("n_chars", "tokens"), [(0, 0), (1, 1), (4, 1), (5, 2)])
def test_estimate_tokens_rounds_up(n_chars, tokens):
    assert estimate_tokens(n_chars) == tokens
