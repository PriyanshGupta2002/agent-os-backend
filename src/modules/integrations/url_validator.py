import ipaddress
import socket
from urllib.parse import urlparse


def validate_mcp_server_url(server_url: str) -> str:
    parsed = urlparse(server_url)

    # Allow HTTPS only
    if parsed.scheme != "https":
        raise ValueError("MCP server URL must use HTTPS")

    # Require a valid hostname
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("Invalid MCP server URL")

    # Block credentials embedded in URL
    if parsed.username or parsed.password:
        raise ValueError("Credentials in MCP server URL are not allowed")

    # Allow only standard HTTPS port
    if parsed.port not in (None, 443):
        raise ValueError("MCP server URL uses an unsupported port")

    # Resolve hostname and validate every returned IP
    try:
        addresses = socket.getaddrinfo(
            hostname,
            443,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise ValueError("Unable to resolve MCP server hostname") from exc

    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])

        if not ip.is_global:
            raise ValueError("MCP server URL resolves to a non-public IP address")

    return server_url
