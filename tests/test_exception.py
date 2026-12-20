import pytest

from digit_recognizer.exception import DataIngestionError, DigitRecognizerException, PredictionError


def test_wraps_original_error_with_location():
    try:
        _ = 1 / 0
    except ZeroDivisionError as e:
        err = DataIngestionError("Something broke", e)

    text = str(err)
    assert "[DataIngestionError] Something broke" in text
    assert "ZeroDivisionError" in text
    assert "test_exception.py" in text
    assert err.line_number is not None


def test_message_only():
    err = PredictionError("bad input")
    assert str(err) == "[PredictionError] bad input"
    assert err.file_name is None


def test_all_errors_share_a_base_class():
    with pytest.raises(DigitRecognizerException):
        raise PredictionError("caught by the base class")
