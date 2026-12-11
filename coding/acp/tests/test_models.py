import pytest
from acp.schema import (
    NewSessionResponse,
    SessionConfigOptionSelect,
    SessionConfigSelectGroup,
    SessionConfigSelectOption,
)

from acp_duo.errors import ModelSelectionError
from acp_duo.models import apply_model_selection, describe_model_options


class Conn:
    def __init__(self):
        self.calls = []

    async def set_config_option(self, config_id, session_id, value):
        self.calls.append((config_id, session_id, value))


def response(*values, grouped=False):
    options = [SessionConfigSelectOption(value=value, name=value) for value in values]
    if grouped:
        options = [SessionConfigSelectGroup(group="models", name="Models", options=options)]
    return NewSessionResponse(
        sessionId="s1",
        configOptions=[
            SessionConfigOptionSelect(
                id="model", name="Model", category="model", currentValue=values[0], options=list(options)
            )
        ],
    )


async def test_apply_exact_model():
    conn = Conn()
    selection = await apply_model_selection(conn, response("a", "b"), "b")
    assert selection is not None
    assert not selection.already_selected
    assert conn.calls == [("model", "s1", "b")]


async def test_current_model_is_noop():
    conn = Conn()
    selection = await apply_model_selection(conn, response("a", "b"), "a")
    assert selection is not None
    assert selection.already_selected
    assert conn.calls == []


async def test_grouped_values_are_supported():
    conn = Conn()
    selection = await apply_model_selection(conn, response("a", "b", grouped=True), "b")
    assert selection is not None
    assert conn.calls == [("model", "s1", "b")]


async def test_partial_match_is_rejected():
    with pytest.raises(ModelSelectionError):
        await apply_model_selection(conn=Conn(), response=response("gpt-6.2-sol"), desired="gpt-6.2")


def test_describe_model_options_ignores_non_model_options():
    assert describe_model_options(response("a"))[0].values == ["a"]
