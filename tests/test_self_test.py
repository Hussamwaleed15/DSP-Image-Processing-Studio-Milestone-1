"""Release smoke-test coverage."""

from self_test import run_self_test


def test_packaged_self_test(capsys):
    run_self_test()
    assert '"status": "PASS"' in capsys.readouterr().out
