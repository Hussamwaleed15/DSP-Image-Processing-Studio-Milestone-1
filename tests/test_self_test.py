"""Release smoke-test coverage."""

from self_test import run_self_test


def test_packaged_self_test(capsys):
    run_self_test()
    output = capsys.readouterr().out
    assert '"status": "PASS"' in output
    assert '"check_count": 23' in output
