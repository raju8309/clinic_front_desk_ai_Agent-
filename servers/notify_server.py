"""Notify MCP server: sends SMS to patients (mock: writes to outbox.txt instead of Twilio)."""
from datetime import datetime
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

OUTBOX = Path(__file__).parent / "outbox.txt"
mcp = MCPServer("notify")


@mcp.tool()
def send_sms(phone: str, message: str) -> str:
    """Send an SMS to a patient, e.g. an appointment confirmation or reminder.

    Args:
        phone: 10-digit phone number, digits only.
        message: Text to send, max 300 characters.
    """
    if not (phone.isdigit() and len(phone) == 10):
        raise ToolError("phone must be exactly 10 digits. Ask the patient for the full number.")
    if len(message) > 300:
        raise ToolError("message too long; keep it under 300 characters.")
    # Real version: Twilio API call here, with the Twilio key kept on THIS server.
    with OUTBOX.open("a") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M} -> {phone}: {message}\n")
    return f"SMS sent to {phone}."


if __name__ == "__main__":
    mcp.run(transport="stdio")