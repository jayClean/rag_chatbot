#!/usr/bin/env bash
# Generates real random values for MCP_SERVER_AUTH_TOKEN and CLIENT_API_KEYS,
# in the exact .env format expected by mcp_server/mcp_client's Settings classes.
#
# Usage:
#   ./scripts/generate_secrets.sh
#   # paste the printed lines into your .env, replacing the changeme-* placeholders
set -euo pipefail

auth_token=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
client_key=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")

echo "MCP_SERVER_AUTH_TOKEN=${auth_token}"
echo "CLIENT_API_KEYS=[\"${client_key}\"]"
