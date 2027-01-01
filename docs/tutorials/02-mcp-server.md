# Tutorial 2: Expose tools as an MCP server

The Model Context Protocol (MCP) lets LLM clients such as desktop assistants and IDEs call your tools. In this tutorial you will publish a tool over stdio and over SSE with authentication.

**You need:** `pip install "ai-rag-common-framework[mcp,api]"`

## 1. Write the server

```python
# mcp_app.py
from common_framework import create_mcp_server

server = create_mcp_server(
    name="health-analytics",
    version="0.1.0",
    instructions="Analytical tools for fitness metrics.",
)

def bmi_report(weight_kg: float, height_m: float) -> dict[str, float | str]:
    """Plain function with the logic. Easy to unit test."""
    if height_m <= 0:
        raise ValueError("height_m must be greater than 0")
    bmi = round(weight_kg / (height_m ** 2), 2)
    category = "Normal" if 18.5 <= bmi < 25 else "Underweight" if bmi < 18.5 else "Overweight"
    return {"bmi": bmi, "category": category}

server.tool(name="calculate_bmi", description="Calculates Body Mass Index from weight (kg) and height (m).")(bmi_report)

if __name__ == "__main__":
    server.run_stdio()
```

`server.tool(...)` registers the function with the MCP server and with the framework's global tool registry, so a `ReActAgent` can use it too. Its return value is a `Tool` object, not your function, so keep the logic in a plain function (`bmi_report`) and test that function.

## 2. Connect a client over stdio

Point your MCP client at the script. For example, in a client configuration file:

```json
{
  "mcpServers": {
    "health-analytics": {
      "command": "python",
      "args": ["mcp_app.py"]
    }
  }
}
```

Stdio servers are local processes, so the client's launch configuration controls who can run them.

## 3. Serve over SSE with authentication

When the server is reachable over the network, serve it over SSE and require authentication. Add this to the same `mcp_app.py` file. `create_app` mounts the MCP endpoint with a bearer token check:

```python
from common_framework import create_app

app = create_app(
    title="Health MCP",
    mcp_server=server,
    mcp_api_key="replace-with-a-long-random-secret",  # load from a secret store, not from source
)
```

Run it with `ai-rag run-server --app mcp_app:app --port 8080`. Clients must send `Authorization: Bearer <key>`. Without a key, the server rejects requests. Do not serve it without TLS in front of it.

You can also run the standalone SSE transport with `ai-rag run-mcp --transport sse --port 8080`.

## 4. Test the tool without a client

Test the plain function directly. It needs no MCP client:

```python
from mcp_app import bmi_report

def test_bmi_category():
    assert bmi_report(70, 1.75)["category"] == "Normal"
```

## Security notes

- Tool inputs come from an LLM, so validate them. Use type hints and explicit checks, as shown above.
- Mark tools that change state with `@tool(requires_approval=True)` and route them through an approval hook (see the chatbot tutorial).
- Keep DNS rebinding protection enabled unless you have a specific reason to turn it off. `create_app(mcp_disable_dns_protection=True)` disables it.
