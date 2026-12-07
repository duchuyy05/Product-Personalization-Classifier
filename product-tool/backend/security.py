"""Public-network-only image transport, including pinned DNS and every redirect.

The IP is validated and used for the connection itself; TLS still validates the
original hostname. A second library DNS lookup cannot rebind it to a private IP.
"""
from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
import time
from urllib.parse import urljoin, urlsplit


# Bump when download semantics change so invalid responses from an older
# transport are not reused as terminal URL failures after a deployment.
IMAGE_TRANSPORT_VERSION = "pinned-https-v2"


class UnsafeURL(ValueError):
    pass


def checked_url(url: str):
    if not isinstance(url, str) or len(url) > 8192 or any(ord(c) < 33 for c in url):
        raise UnsafeURL("Image URL contains whitespace/control characters or is too long")
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise UnsafeURL("Malformed image URL") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise UnsafeURL("Only public HTTP/HTTPS image URLs are allowed")
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeURL("URL credentials are not allowed")
    if parsed.fragment:
        raise UnsafeURL("URL fragments are not allowed")
    if port is not None and not 1 <= port <= 65535:
        raise UnsafeURL("Invalid URL port")
    host = parsed.hostname.rstrip(".")
    if host.lower() == "localhost" or host.lower().endswith((".localhost", ".local", ".internal")):
        raise UnsafeURL("Local/internal image hosts are not allowed")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        raise UnsafeURL("Non-public image IP addresses are not allowed")
    return parsed


def public_addresses(host: str, port: int) -> list[str]:
    try:
        answers = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeURL("Image hostname could not be resolved") from exc
    ips = list(dict.fromkeys(item[4][0] for item in answers))
    if not ips or any(not ipaddress.ip_address(ip).is_global for ip in ips):
        raise UnsafeURL("Image hostname resolves to a non-public address")
    return ips


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host: str, port: int, address: str, timeout: float):
        super().__init__(host, port=port, timeout=timeout)
        self.address = address

    def connect(self):
        self.sock = socket.create_connection((self.address, self.port), self.timeout)


class _PinnedHTTPS(_PinnedHTTP):
    # HTTPConnection's default is 80. Without this, it emits Host: example:443
    # for HTTPS, which some image CDNs route to a 404 virtual host.
    default_port = http.client.HTTPSConnection.default_port

    def connect(self):
        raw = socket.create_connection((self.address, self.port), self.timeout)
        try:
            self.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=self.host)
        except BaseException:
            raw.close()
            raise


class SafeResponse:
    def __init__(self, connection, response, deadline: float, read_timeout: float):
        self.connection, self.response = connection, response
        self.deadline, self.read_timeout = deadline, read_timeout

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.response.close()
        self.connection.close()

    def raise_for_status(self):
        if not 200 <= self.response.status < 300:
            raise ValueError(f"Image server returned HTTP {self.response.status}")

    def iter_content(self, chunk_size: int):
        while True:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Image download deadline exceeded")
            if self.connection.sock is not None:
                self.connection.sock.settimeout(min(self.read_timeout, remaining))
            chunk = self.response.read(chunk_size)
            if not chunk:
                break
            yield chunk


class PublicImageSession:
    """Small requests-compatible interface used by the existing ImageStore."""

    def __init__(self, *, deadline_seconds=12, max_bytes=25 * 1024 * 1024,
                 resolver=public_addresses, connection_factory=None):
        self.deadline_seconds, self.max_bytes = deadline_seconds, max_bytes
        self.resolver, self.connection_factory = resolver, connection_factory

    def get(self, url: str, *, stream=True, timeout=(3, 4)) -> SafeResponse:
        deadline = time.monotonic() + self.deadline_seconds
        current = url
        for redirect in range(3):
            parsed = checked_url(current)
            host = parsed.hostname.encode("idna").decode("ascii")
            port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
            addresses = self.resolver(host, port)
            if not addresses or any(not ipaddress.ip_address(ip).is_global for ip in addresses):
                raise UnsafeURL("Image hostname resolves to a non-public address")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Image download deadline exceeded")
            cls = _PinnedHTTPS if parsed.scheme.lower() == "https" else _PinnedHTTP
            connection = (self.connection_factory or cls)(host, port, addresses[0], min(timeout[0], remaining))
            try:
                path = parsed.path or "/"
                if parsed.query:
                    path += "?" + parsed.query
                connection.request("GET", path, headers={"User-Agent": "Product-Personalizer/1.0", "Accept": "image/*"})
                if connection.sock is not None:
                    connection.sock.settimeout(min(timeout[1], max(.01, deadline - time.monotonic())))
                response = connection.getresponse()
                if response.status in {301, 302, 303, 307, 308}:
                    location = response.getheader("Location")
                    response.close()
                    connection.close()
                    if not location or redirect == 2:
                        raise UnsafeURL("Image redirect limit exceeded or Location is missing")
                    current = urljoin(current, location)
                    continue
                length = response.getheader("Content-Length")
                if length and int(length) > self.max_bytes:
                    raise ValueError("Image exceeds download byte limit")
                return SafeResponse(connection, response, deadline, timeout[1])
            except BaseException:
                connection.close()
                raise
        raise UnsafeURL("Image redirect limit exceeded")
