from tests.manual_client import parse_args


def test_skip_load_test_flag_is_opt_in() -> None:
    assert parse_args([]).skip_load_test is False
    assert parse_args(["--skip-load-test"]).skip_load_test is True
