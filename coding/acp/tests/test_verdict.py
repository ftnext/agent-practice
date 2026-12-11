from acp_duo.verdict import parse_review_verdict


def test_parse_plain_approve_json():
    verdict = parse_review_verdict('{"verdict":"approve","issues":[]}')
    assert verdict.approved
    assert verdict.parse_error is None


def test_parse_fenced_json_with_surrounding_text():
    verdict = parse_review_verdict(
        'Review result:\n```json\n{"verdict":"revise","issues":[{"file":"a.py","detail":"fix it"}]}\n```'
    )
    assert not verdict.approved
    assert verdict.issues[0].file == "a.py"
    assert verdict.issues[0].detail == "fix it"


def test_invalid_output_is_revise_with_parse_error():
    verdict = parse_review_verdict("looks good")
    assert not verdict.approved
    assert verdict.parse_error is not None
