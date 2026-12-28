"""Check the initial HTML a link crawler receives, before JavaScript or guest login."""

import hashlib
import os
import re
import struct
from html.parser import HTMLParser
from pathlib import Path

import httpx
from streamlit.file_util import get_static_dir

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
ORIGIN = "https://weather-risk.duckdns.org"


class ShareTags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = {}

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        prop = fields.get("property", "")
        if tag == "meta" and prop.startswith("og:"):
            assert prop not in self.tags
            self.tags[prop] = fields["content"]


def test_chat_share_preview():
    config = (DEPLOY / "chat-preview.conf").read_text()
    marker, replacement = re.search(r"sub_filter '([^']+)' '([^']+)';", config).groups()
    template = (Path(get_static_dir()) / "index.html").read_text()
    assert template.count(marker) == 1
    html = template.replace(marker, replacement)
    assert "location = /chat {" in config
    parser = ShareTags()
    parser.feed(html.split("</head>")[0])
    tags = parser.tags
    assert tags["og:url"] == ORIGIN + "/chat"
    assert tags["og:title"] == "Weather Risk Agent | Live AI Demo"
    assert "10 U.S. logistics hubs" in tags["og:description"]
    assert tags["og:type"] == "website"
    assert tags["og:image:alt"] and tags["og:image:type"] == "image/png"
    image, = (DEPLOY / "social").glob("weather-risk-agent-*.png")
    data = image.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert image.stem.endswith(hashlib.sha256(data).hexdigest()[:8])
    assert struct.unpack(">II", data[16:24]) == (int(tags["og:image:width"]), int(tags["og:image:height"]))
    assert tags["og:image"] == f"{ORIGIN}/social/{image.name}"
    assert f"location = /social/{image.name} {{" in config

    if os.getenv("WEATHER_PREVIEW_LIVE") == "1":
        with httpx.Client(headers={"User-Agent": "LinkedInBot/1.0"}, timeout=20) as client:
            page = client.get(tags["og:url"]).raise_for_status()
            live = ShareTags()
            live.feed(page.text.split("</head>")[0])
            assert live.tags == tags
            assert 'id="root"' in page.text
            png = client.get(tags["og:image"]).raise_for_status()
            assert png.headers["content-type"].startswith("image/png")
            assert png.content == data
