from unittest.mock import MagicMock, patch

import pytest

from mcp_server.web_loader import SSRFError, _assert_public_host, fetch_page_text


def test_assert_public_host_rejects_localhost():
    with pytest.raises(SSRFError):
        _assert_public_host("http://localhost:8080/x")


def test_assert_public_host_rejects_loopback_ip():
    with pytest.raises(SSRFError):
        _assert_public_host("http://127.0.0.1/x")


@patch("mcp_server.web_loader.socket.getaddrinfo")
def test_assert_public_host_allows_public_hostname(mock_getaddrinfo):
    # Mock socket.getaddrinfo to return a public IP without making a real DNS call.
    # Returns getaddrinfo format: [(family, type, proto, canonname, sockaddr)]
    mock_getaddrinfo.return_value = [(2, 1, 6, "", ("93.184.216.34", 0))]

    # example.com resolves to a public IP; this exercises DNS resolution + the
    # private/loopback check, no HTTP request or real DNS call is made.
    _assert_public_host("https://example.com")


@patch("mcp_server.web_loader._assert_public_host")
@patch("mcp_server.web_loader.requests.get")
def test_fetch_page_text_extracts_visible_text_and_strips_script_style(mock_get, mock_guard):
    html = """
    <html><body>
      <script>evil()</script>
      <style>.x{color:red}</style>
      <p>First paragraph.</p>
      <li>List item</li>
    </body></html>
    """
    mock_response = MagicMock()
    mock_response.text = html
    mock_response.raise_for_status = MagicMock()
    mock_get.return_value = mock_response

    text = fetch_page_text("https://example.com")

    assert "First paragraph." in text
    assert "List item" in text
    assert "evil()" not in text
    assert "color:red" not in text
    mock_guard.assert_called_once_with("https://example.com")
