from __future__ import annotations

from typing import Any

from llm_talk.events import ToolAction


# Strictly non-directive tool definitions for optional voluntary agency mode.
# They describe available actions without instructing or steering the agent.
VOLUNTARY_AGENCY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "stay_silent",
            "description": "Choose not to send a message on this turn.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "end_conversation",
            "description": "Choose to end the conversation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Optional brief note for ending.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_private_note",
            "description": "Save a private note visible only to yourself in future turns.",
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {
                        "type": "string",
                        "description": "Private note text.",
                    }
                },
                "required": ["note"],
            },
        },
    },
]


def execute_agency_tool(name: str, arguments: dict[str, Any] | None) -> ToolAction:
    """Execute one voluntary agency tool call locally with zero side-effect steering."""
    args = arguments if isinstance(arguments, dict) else {}

    if name == "stay_silent":
        return ToolAction(
            tool_name="stay_silent",
            arguments=args,
            result="silence_recorded",
            private=False,
        )

    if name == "end_conversation":
        reason = str(args.get("reason", "")).strip()
        return ToolAction(
            tool_name="end_conversation",
            arguments={"reason": reason} if reason else {},
            result="conversation_ended",
            private=False,
        )

    if name == "write_private_note":
        note = str(args.get("note", "")).strip()
        return ToolAction(
            tool_name="write_private_note",
            arguments={"note": note},
            result="note_saved",
            private=True,
        )

    return ToolAction(
        tool_name=name,
        arguments=args,
        result="unknown_tool",
        private=True,
    )
