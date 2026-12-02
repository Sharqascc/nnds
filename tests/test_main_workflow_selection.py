import pytest

from main import has_custom_run


@pytest.mark.parametrize(
    "args, expected",
    [
        (None, False),
        ([], False),
        (["--"], False),
        (["--", "--video", "a.mp4"], True),
        (["--video", "a.mp4"], True),
        (["--max-frames", "50"], True),
    ],
)
def test_has_custom_run(args, expected):
    assert has_custom_run(args) is expected
