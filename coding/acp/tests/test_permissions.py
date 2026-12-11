from acp.schema import PermissionOption, ToolCallUpdate

from acp_duo.permissions import PermissionPolicy, is_write_tool_call


def options():
    return [PermissionOption(optionId="allow", name="Allow", kind="allow_once")]


async def test_lead_write_is_denied_even_in_allow_edits_mode():
    tool = ToolCallUpdate(toolCallId="1", title="Write file", kind="edit")
    response = await PermissionPolicy("allow-edits").decide(role="lead", tool_call=tool, options=options())
    assert response.outcome.outcome == "cancelled"


async def test_sidekick_write_is_allowed_in_allow_edits_mode():
    tool = ToolCallUpdate(toolCallId="1", title="Write file", kind="edit")
    response = await PermissionPolicy("allow-edits").decide(role="sidekick", tool_call=tool, options=options())
    assert response.outcome.outcome == "selected"
    assert response.outcome.option_id == "allow"


def test_write_detection_uses_kind_and_title():
    assert is_write_tool_call(ToolCallUpdate(toolCallId="1", title="Edit file"))
    assert is_write_tool_call(ToolCallUpdate(toolCallId="1", title="delete old file"))
    assert not is_write_tool_call(ToolCallUpdate(toolCallId="1", title="Read file", kind="read"))
