"""A read-only stdio MCP server for the offline benchmark."""

from mcp.server import MCPServer


server = MCPServer("sterlet-eval-fixture")


@server.tool()
def office_hours(team: str) -> str:
    """Return the fixture team's support hours."""
    if team.casefold() == "support":
        return "Support lab opens 09:00-17:00 UTC on weekdays."
    return "No office hours on record for this team."


if __name__ == "__main__":
    server.run()
