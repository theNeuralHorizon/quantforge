"""A self-hosted UI must talk to the server it came from.

web/index.html names the public API host, because on Vercel the page and the API
live on different hosts. When this server delivers the same page, that name made
the browser open its live feeds, with the local API key, on the public server.
"""
import re

import pytest
from fastapi.testclient import TestClient

from quantforge.api.app import create_app


@pytest.mark.parametrize("path", ["/ui", "/ui/", "/ui/index.html"])
def test_served_page_names_no_other_api_host(path):
    response = TestClient(create_app()).get(path)
    assert response.status_code == 200
    assert "QuantForge" in response.text
    assert re.findall(r'<meta name="qf-api-host" content="(.*?)"', response.text) == [""]
