"""
tests/test_head_support.py
HTTP HEAD compatibility for the single-server SPA/static routes.

Crawlers (e.g. Googlebot sitemap/robots fetchers) may probe with HEAD. HEAD must
return the same status and relevant headers as GET with an empty body, while
unmatched /api/ paths keep returning a JSON 404 and GET behaviour is unchanged.
"""

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app

INDEX_HTML = '<!doctype html><html><head><title>t</title></head><body><div id="root"></div></body></html>'
ROBOTS = "User-agent: *\nAllow: /\n"
SITEMAP = '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"></urlset>\n'


@pytest.fixture
def client(tmp_path):
    dist = tmp_path / "frontend" / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_bytes(INDEX_HTML.encode("utf-8"))
    (dist / "robots.txt").write_bytes(ROBOTS.encode("utf-8"))
    (dist / "sitemap.xml").write_bytes(SITEMAP.encode("utf-8"))
    with TestClient(create_app(tmp_path)) as c:
        yield c


@pytest.mark.parametrize("path", ["/", "/robots.txt", "/sitemap.xml", "/overview"])
def test_head_matches_get_without_body(client, path):
    get = client.get(path)
    head = client.head(path)
    assert get.status_code == 200
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["content-type"] == get.headers["content-type"]
    assert head.headers["content-length"] == get.headers["content-length"]
    assert head.headers.get("etag") == get.headers.get("etag")
    assert head.headers.get("last-modified") == get.headers.get("last-modified")


def test_get_bodies_unchanged(client):
    assert client.get("/robots.txt").text == ROBOTS
    assert client.get("/sitemap.xml").text == SITEMAP
    assert client.get("/").text == INDEX_HTML


def test_unmatched_api_path_still_json_404(client):
    res = client.get("/api/does-not-exist")
    assert res.status_code == 404
    assert "application/json" in res.headers["content-type"]


def test_head_on_get_only_api_route_keeps_405(client):
    for path in ("/api/health", "/api/models"):
        get = client.get(path)
        head = client.head(path)
        assert get.status_code == 200, path
        assert head.status_code == 405, path
        assert "GET" in head.headers.get("allow", "")


def test_head_on_unknown_api_path_is_404_not_html(client):
    head = client.head("/api/does-not-exist")
    assert head.status_code == 404
    assert head.content == b""
