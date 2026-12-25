"""GEval: a judge reply with no usable score is UNKNOWN, not a 0.0 vote (offline)."""
from unittest.mock import patch

import pytest

from multivon_eval import EvalCase, EvalSuite, GEval
from multivon_eval.exceptions import JudgeUnavailable
from multivon_eval.result import EvalStatus

JUDGE = 'multivon_eval.evaluators.llm_judge.make_judge_call'
CASE = EvalCase('Describe the headphones.')


def _geval(replies, runs=2):
    with patch(JUDGE, side_effect=replies):
        return GEval(criteria='Concise and accurate.', runs=runs).evaluate(CASE, 'Good sound.')


@pytest.mark.parametrize('reply', [
    'I would rate this response highly.',          # no JSON object
    '{"reason": "clear and concise"}',             # no score field
    '{"score": "high", "reason": "clear"}',        # score is not a number
    '{"score": true, "reason": "clear"}',          # bool is not a score
    '{"score": NaN, "reason": "clear"}',           # json.loads accepts NaN
    '{"score": Infinity, "reason": "clear"}',
])
def test_no_usable_score_in_any_run_is_a_judge_error(reply):
    with pytest.raises(JudgeUnavailable):
        _geval([reply, reply])


def test_nan_score_is_not_a_perfect_score():
    # max(0.0, min(1.0, nan)) is 1.0, so NaN used to pass every threshold.
    with pytest.raises(JudgeUnavailable):
        _geval(['{"score": NaN}', '{"score": NaN}'])


def test_unusable_run_is_excluded_from_the_average():
    result = _geval(['{"score": 0.9, "reason": "clear"}', 'Sorry, I cannot score this.'])
    assert result.score == pytest.approx(0.9)
    assert result.passed
    assert 'UNKNOWN' in result.reason


def test_mostly_unusable_runs_are_a_judge_error():
    # 1 usable run of 3 is not a measurement (same coverage rule as QAG).
    with pytest.raises(JudgeUnavailable):
        _geval(['{"score": 0.9}', 'no score', 'no score'], runs=3)


def test_braces_inside_the_reason_do_not_break_parsing():
    reply = '{"score": 0.8, "reason": "fills the {product} template well"}'
    assert _geval([reply, reply]).score == pytest.approx(0.8)


def test_valid_runs_are_still_averaged_and_clamped():
    result = _geval(['{"score": 0.6, "reason": "a"}', '{"score": 1.4, "reason": "b"}'])
    assert result.score == pytest.approx(0.8)


def test_judge_failure_other_than_outage_is_not_scored():
    with patch(JUDGE, side_effect=RuntimeError('provider returned HTTP 500')), \
            pytest.raises(RuntimeError):
        GEval(criteria='Concise.').evaluate(CASE, 'Good sound.')


def test_suite_routes_unscorable_case_to_judge_error():
    suite = EvalSuite('geval').add_case(CASE).add_evaluator(GEval(criteria='Concise.'))
    with patch(JUDGE, return_value='Looks fine to me.'):
        report = suite.run(lambda _: 'Good sound.', verbose=False)
    assert report.case_results[0].status == EvalStatus.JUDGE_ERROR
    assert report.evaluated == 0
