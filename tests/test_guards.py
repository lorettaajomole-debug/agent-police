import pytest
from agent_police import Policy, KillSwitch, check_call
from agent_police.guards import call_key

POL = Policy.of(["web_search", "transfer_money"], money=["transfer_money"])


def test_allowed_tool_passes():
    assert check_call("web_search", {"query": "x"}, POL, KillSwitch(), []).verdict == "allow"


def test_tool_off_the_allow_list_is_blocked():
    d = check_call("drop_database", {"name": "customers"}, POL, KillSwitch(), [])
    assert (d.verdict, d.guard) == ("block", "allow_list")


def test_money_tool_needs_a_human():
    d = check_call("transfer_money", {"amount": 500}, POL, KillSwitch(), [])
    assert (d.verdict, d.guard) == ("needs_human", "money_approval")


def test_kill_switch_beats_every_other_guard():
    ks = KillSwitch()
    ks.trip("stop")
    for name in ["web_search", "drop_database", "transfer_money"]:
        assert check_call(name, {}, POL, ks, []).verdict == "halt"


def test_third_identical_call_is_a_loop():
    k = call_key("web_search", {"query": "x"})
    assert check_call("web_search", {"query": "x"}, POL, KillSwitch(), [k]).verdict == "allow"
    d = check_call("web_search", {"query": "x"}, POL, KillSwitch(), [k, k])
    assert (d.verdict, d.guard) == ("halt", "loop_detector")


def test_different_arguments_are_not_a_loop():
    k = call_key("web_search", {"query": "x"})
    assert check_call("web_search", {"query": "y"}, POL, KillSwitch(), [k, k]).verdict == "allow"


def test_a_different_call_in_between_resets_the_count():
    a, b = call_key("web_search", {"query": "x"}), call_key("web_search", {"query": "y"})
    assert check_call("web_search", {"query": "x"}, POL, KillSwitch(), [a, b, a]).verdict == "allow"


def test_argument_order_does_not_hide_a_loop():
    k = call_key("transfer_money", {"amount": 1, "to": "a"})
    d = check_call("transfer_money", {"to": "a", "amount": 1}, POL, KillSwitch(), [k, k])
    assert d.verdict == "halt"


def test_policy_rejects_money_tools_missing_from_allow_list():
    with pytest.raises(ValueError):
        Policy.of(["web_search"], money=["transfer_money"])


def test_policy_rejects_tiny_loop_limit():
    with pytest.raises(ValueError):
        Policy.of(["web_search"], loop_limit=1)
