"""Step 4a: A web-page reader that can't be turned against private networks (SSRF).

A tool that fetches any URL is dangerous on a server: a prompt or page could
make it request http://localhost:..., http://192.168.1.1/..., or the cloud
metadata service http://169.254.169.254/, which can hand out credentials.

Protections, in order:
  1. Only http/https, only ports 80/443, no usernames/passwords in the URL.
  2. Resolve the host name; EVERY address must be a public (global) IP.
  3. Redirects are followed manually (max 3) and every hop is checked again,
     so a public page can't bounce us to a private address.
  4. After connecting, check the IP we ACTUALLY connected to. This defeats
     DNS rebinding (a name that resolves to a public IP when checked, then
     to a private one when connecting).
  5. Only HTML/plain text, at most 2 MB, with a timeout.
"""

import ipaddress
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import requests

from src.tools import USER_AGENT, Source, ToolError

MAX_BYTES = 2_000_000
MAX_REDIRECTS = 3
MAX_TEXT_CHARS = 6000
MAX_LINKS = 15
TIMEOUT = 15
ALLOWED_TYPES = ("text/html", "text/plain", "application/xhtml+xml")


class UnsafeURLError(ToolError):
    """The URL points somewhere the reader must not go."""


def _is_public(ip: str) -> bool:
    addr = ipaddress.ip_address(ip.split("%")[0])  # drop IPv6 zone index
    mapped = getattr(addr, "ipv4_mapped", None)    # ::ffff:127.0.0.1 hides an IPv4 address
    return addr.is_global and (mapped is None or mapped.is_global)


def check_url(url: str) -> str:
    """Raise UnsafeURLError unless the URL is http(s) to a public host. Returns the host."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https"):
        raise UnsafeURLError(f"Only http and https URLs are allowed (got '{parts.scheme or 'none'}').")
    if parts.username or parts.password:
        raise UnsafeURLError("URLs with usernames or passwords are not allowed.")
    host = parts.hostname
    if not host:
        raise UnsafeURLError("The URL has no host name.")
    try:
        port = parts.port
    except ValueError as e:
        raise UnsafeURLError("The URL has an invalid port.") from e
    if port not in (None, 80, 443):
        raise UnsafeURLError(f"Port {port} is not allowed (only 80 and 443).")
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, port or 443, proto=socket.IPPROTO_TCP)}
    except (socket.gaierror, UnicodeError) as e:
        raise UnsafeURLError(f"Could not resolve host '{host}'.") from e
    if not addresses:
        raise UnsafeURLError(f"Could not resolve host '{host}'.")
    private = sorted(a for a in addresses if not _is_public(a))
    if private:
        raise UnsafeURLError(f"'{host}' points to a non-public address ({private[0]}), which is not allowed.")
    return host


def _connected_ip(response: requests.Response) -> str | None:
    try:
        return response.raw._connection.sock.getpeername()[0]
    except AttributeError:
        return None


def fetch(url: str, session: requests.Session | None = None) -> tuple[str, str]:
    """Safely download a page. Returns (final_url, text)."""
    session = session or requests.Session()
    for _ in range(MAX_REDIRECTS + 1):
        check_url(url)
        try:
            response = session.get(url, stream=True, timeout=TIMEOUT, allow_redirects=False,
                                   headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain"})
        except requests.RequestException as e:
            raise ToolError(f"Could not fetch {url}: {e}") from e
        with response:
            peer = _connected_ip(response)
            if peer is None or not _is_public(peer):
                raise UnsafeURLError("The connection went to a non-public address, so it was stopped.")
            if response.is_redirect:
                url = urljoin(url, response.headers.get("Location", ""))
                continue
            if response.status_code >= 400:
                raise ToolError(f"The page returned HTTP {response.status_code}.")
            ctype = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if ctype not in ALLOWED_TYPES:
                raise ToolError(f"Only web pages can be read (this is '{ctype or 'unknown'}').")
            body = b""
            for chunk in response.iter_content(64_000):
                body += chunk
                if len(body) > MAX_BYTES:
                    raise ToolError("The page is larger than 2 MB.")
            return url, body.decode(response.encoding or "utf-8", errors="replace")
    raise ToolError(f"Too many redirects (more than {MAX_REDIRECTS}).")


class _TextExtractor(HTMLParser):
    """Keep visible text, the <title>, and links. Skip scripts, styles, navigation."""

    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "template"}
    BLOCK = {"p", "div", "li", "h1", "h2", "h3", "h4", "br", "tr", "section", "article"}

    def __init__(self, base_url: str):
        super().__init__(convert_charrefs=True)
        self.base_url, self.title, self.parts, self.links = base_url, "", [], []
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "a" and not self._skip:
            href = dict(attrs).get("href") or ""
            full = urljoin(self.base_url, href).split("#")[0]
            if full.startswith(("http://", "https://")) and full not in self.links:
                self.links.append(full)
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def extract(html_text: str, base_url: str) -> tuple[str, str, list[str]]:
    """Return (title, readable text, links) from HTML."""
    parser = _TextExtractor(base_url)
    parser.feed(html_text)
    lines = [" ".join(line.split()) for line in "".join(parser.parts).splitlines()]
    text = "\n".join(line for line in lines if len(line) > 1)
    return " ".join(parser.title.split()), text, parser.links


def read_webpage(url: str) -> tuple[Source, list[str]]:
    """Read a public web page. Returns the page as a Source, plus the links found on it."""
    final_url, body = fetch(url)
    title, text, links = extract(body, final_url)
    if not text.strip():
        raise ToolError("The page has no readable text.")
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS].rsplit(" ", 1)[0] + " [...]"
    return Source("web", title or final_url, final_url, text), links[:MAX_LINKS]
