"""Insurance MCP server: checks if a patient's plan covers a visit (mock data)."""
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

mcp = MCPServer("insurance")

# Real version: call the insurer's eligibility API with a key stored on this server.
PLANS = {
    "aetna": {"General Medicine": 20, "Pediatrics": 15, "Dermatology": 40},
    "bluecross": {"General Medicine": 25, "Pediatrics": 25},
    "medicaid": {"General Medicine": 0, "Pediatrics": 0, "Dermatology": 0},
}


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def check_coverage(plan: str, specialty: str) -> str:
    """Check whether an insurance plan covers a specialty and what the copay is.

    Args:
        plan: Insurance plan name, e.g. "Aetna", "BlueCross", "Medicaid".
        specialty: "General Medicine", "Pediatrics" or "Dermatology".
    """
    covered = PLANS.get(plan.strip().lower())
    if covered is None:
        return f"Plan '{plan}' is not accepted. Accepted plans: Aetna, BlueCross, Medicaid."
    if specialty not in covered:
        return f"{plan} does not cover {specialty} at this clinic."
    return f"{plan} covers {specialty}. Patient copay: ${covered[specialty]}."


if __name__ == "__main__":
    mcp.run(transport="stdio")