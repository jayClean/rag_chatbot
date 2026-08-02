import ipaddress
import socket
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup


class SSRFError(Exception):
    pass


# NOTE: Known limitation - DNS rebinding TOCTOU gap:
# This function validates DNS resolution at check-time, but requests.get() in fetch_page_text
# will re-resolve independently. A DNS-rebinding attack could theoretically bypass this check
# between validation and fetch. Full IP-pinning mitigation is deferred.
def _assert_public_host(url: str) -> None:
    hostname = urlparse(url).hostname
    if not hostname:
        raise SSRFError(f"URL has no hostname: {url}")
    try:
        addr_info = socket.getaddrinfo(hostname, None)
    except socket.gaierror as e:
        raise SSRFError(f"Could not resolve host: {hostname}") from e
    for family, _, _, _, sockaddr in addr_info:
        ip = ipaddress.ip_address(sockaddr[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise SSRFError(f"Refusing to fetch private/internal address: {ip}")


def fetch_page_text(url: str, timeout: int = 15) -> str:
    _assert_public_host(url)
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "rag-mcp-server/1.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    parts = [el.get_text(strip=True) for el in soup.find_all(["p", "li", "h1", "h2", "h3"])]
    return "\n".join(p for p in parts if p)
