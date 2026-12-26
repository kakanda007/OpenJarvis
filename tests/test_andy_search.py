"""Unit tests for ANDY Phase 3.3: Hybrid Web Search (ddgs)."""

from __future__ import annotations

from openjarvis.stive.cli import _extract_forced_search_query, _handle_chat_slash_command
from openjarvis.stive.router import HybridRouter
from openjarvis.stive.search import (
    AndyWebSearch,
    detect_search_intent,
    region_for_language,
    strip_search_prefix,
)
from openjarvis.stive.voice import clean_text_for_tts


class _FakeDDGS:
    def __init__(self, *, text_rows=None, news_rows=None, news_error=None, text_error=None):
        self._text_rows = text_rows if text_rows is not None else []
        self._news_rows = news_rows if news_rows is not None else []
        self._news_error = news_error
        self._text_error = text_error
        self.calls: list[tuple[str, str, dict]] = []

    def text(self, query: str, **kwargs):
        self.calls.append(("text", query, kwargs))
        if self._text_error:
            raise self._text_error
        return self._text_rows

    def news(self, query: str, **kwargs):
        self.calls.append(("news", query, kwargs))
        if self._news_error:
            raise self._news_error
        return self._news_rows


def test_region_for_language_and_prefix_strip():
    assert region_for_language("id") == "id-id"
    assert region_for_language("jv") == "id-id"
    assert region_for_language("ja") == "jp-jp"
    assert region_for_language("en") == "wt-wt"
    assert region_for_language("id", override="us-en") == "us-en"
    assert strip_search_prefix("@web OpenJarvis") == "OpenJarvis"
    assert strip_search_prefix("@cari cuaca Jakarta") == "cuaca Jakarta"
    assert strip_search_prefix("halo dunia") == "halo dunia"


def test_detect_search_intent_explicit_implicit_and_privacy():
    # Explicit prefix
    i_pref = detect_search_intent("@web OpenJarvis Stanford")
    assert i_pref.should_search and i_pref.explicit and i_pref.clean_query == "OpenJarvis Stanford"

    # Explicit Indonesian natural trigger
    i_nat = detect_search_intent("cari di internet jadwal kereta bandara")
    assert i_nat.should_search and i_nat.explicit and "jadwal kereta bandara" in i_nat.clean_query

    # Explicit news trigger
    i_news = detect_search_intent("berita hari ini tentang AI")
    assert i_news.should_search and i_news.explicit and i_news.mode == "news" and i_news.timelimit == "d"

    # Implicit real-time triggers (text queries omit automatic timelimit to avoid ISP-blocked DDGS paths)
    i_weather = detect_search_intent("cuaca di Jakarta hari ini")
    assert i_weather.should_search and not i_weather.explicit and i_weather.timelimit is None

    i_fx = detect_search_intent("kurs dollar ke rupiah hari ini")
    assert i_fx.should_search and not i_fx.explicit

    # auto_enabled=False suppresses implicit triggers but keeps explicit
    assert not detect_search_intent("cuaca di Jakarta hari ini", auto_enabled=False).should_search
    assert detect_search_intent("@web cuaca di Jakarta hari ini", auto_enabled=False).should_search

    # Privacy/local guard blocks search even for real-time keywords
    i_priv = detect_search_intent("catatan pribadi harga emas")
    assert not i_priv.should_search and i_priv.reason == "privacy/local"
    i_local = detect_search_intent("@local berita terbaru")
    assert not i_local.should_search and i_local.reason == "privacy/local"

    # Normal conversational queries stay off search
    assert not detect_search_intent("halo apa kabar").should_search
    assert not detect_search_intent("jelaskan apa itu API dalam 2 kalimat").should_search


def test_andy_web_search_text_dedup_and_truncation():
    long_body = "x" * 600
    fake = _FakeDDGS(
        text_rows=[
            {"title": "Result 1", "href": "https://example.com/1", "body": long_body},
            {"title": "Dup 1", "href": "https://example.com/1", "body": "duplicate"},
            {"title": "Result 2", "href": "https://example.com/2", "body": "ringkas sekali"},
        ]
    )
    engine = AndyWebSearch(max_results=5, ddgs_factory=lambda: fake)
    res = engine.search("OpenJarvis", language="id")
    assert not res.error
    assert res.mode == "text"
    assert res.region == "id-id"
    assert len(res.results) == 2
    assert len(res.results[0].snippet) <= 400
    assert res.results[0].snippet.endswith("…")

    prompt_ctx = engine.format_for_prompt(res)
    assert "[1] Result 1 (example.com)" in prompt_ctx
    assert "https://example.com/1" not in prompt_ctx
    assert "2–4 kalimat" in prompt_ctx
    assert "Instruksi:" in prompt_ctx

    raw_out = engine.format_raw_display(res)
    assert "1. Result 1" in raw_out and "2. Result 2" in raw_out

    footer = engine.format_sources_footer(res)
    assert "Sumber:" in footer and "https://example.com/2" in footer


def test_andy_web_search_news_fallback_and_error_handling():
    fake_fb = _FakeDDGS(
        news_error=RuntimeError("news unavailable"),
        text_rows=[{"title": "Fallback", "href": "https://example.com/fb", "body": "ok"}],
    )
    res_fb = AndyWebSearch(ddgs_factory=lambda: fake_fb).search("AI", mode="news", language="en")
    assert not res_fb.error
    assert res_fb.mode == "text"
    assert res_fb.region == "wt-wt"
    assert len(res_fb.results) == 1
    assert fake_fb.calls[0][0] == "news" and fake_fb.calls[-1][0] == "text"

    fake_err = _FakeDDGS(text_error=RuntimeError("network down"))
    res_err = AndyWebSearch(ddgs_factory=lambda: fake_err).search("AI", mode="text")
    assert res_err.error == "network down"
    assert res_err.results == []
    assert "Gagal mencari" in AndyWebSearch().format_raw_display(res_err)


def test_clean_text_for_tts_strips_bare_urls():
    raw = "Info lengkap di https://example.com/artikel?id=123 atau [OpenJarvis](https://openjarvis.stanford.edu/)."
    cleaned = clean_text_for_tts(raw)
    assert "https://" not in cleaned
    assert "example.com" not in cleaned
    assert "OpenJarvis" in cleaned


def test_web_slash_commands_and_forced_query():
    import os

    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: True,
    )
    prev = os.environ.get("ANDY_WEB_SEARCH")
    try:
        handled, _m, _ov, _l, _s, reply = _handle_chat_slash_command(
            "/web off", mode="auto", model_override=None, router=router
        )
        assert handled and os.environ["ANDY_WEB_SEARCH"] == "off" and "off" in (reply or "")

        handled, _m, _ov, _l, _s, reply = _handle_chat_slash_command(
            "/web auto", mode="auto", model_override=None, router=router
        )
        assert handled and os.environ["ANDY_WEB_SEARCH"] == "auto" and "auto" in (reply or "")

        handled, _m, _ov, _l, _s, _reply = _handle_chat_slash_command(
            "/web OpenJarvis", mode="auto", model_override=None, router=router
        )
        assert handled is False
        assert _extract_forced_search_query("/web OpenJarvis") == "OpenJarvis"
        assert _extract_forced_search_query("/search kurs yen hari ini") == "kurs yen hari ini"
        assert _extract_forced_search_query("/web off") is None
    finally:
        if prev is None:
            os.environ.pop("ANDY_WEB_SEARCH", None)
        else:
            os.environ["ANDY_WEB_SEARCH"] = prev


def test_mixed_id_en_freshness_regex_and_redirect_url_filter():
    intent = detect_search_intent("coba cek release python yang terbaru")
    assert intent.should_search and not intent.explicit and intent.timelimit is None

    fake = _FakeDDGS(
        text_rows=[
            {"title": "Redirected", "href": "/go/v1/OPAQUE_TOKEN_12345", "body": "Cuaca cerah 30C"},
            {"title": "Redirected", "href": "/go/v1/ANOTHER_TOKEN", "body": "Duplicate title"},
            {"title": "BMKG Resmi", "href": "https://www.bmkg.go.id/cuaca", "body": "Jakarta cerah berawan"},
        ]
    )
    engine = AndyWebSearch(ddgs_factory=lambda: fake)
    res = engine.search("cuaca Jakarta hari ini", language="id")
    assert len(res.results) == 2
    assert res.results[0].url == ""
    assert res.results[1].url == "https://www.bmkg.go.id/cuaca"

    footer = engine.format_sources_footer(res)
    assert "/go/v1/" not in footer
    assert "https://www.bmkg.go.id/cuaca" in footer

    prompt_ctx = engine.format_for_prompt(res)
    assert "/go/v1/" not in prompt_ctx
    assert "bmkg.go.id" in prompt_ctx


def test_text_search_isp_fallback_drops_timelimit():
    class _IspBlockedDDGS:
        def __init__(self):
            self.calls = []

        def text(self, query: str, **kwargs):
            self.calls.append((query, dict(kwargs)))
            if "timelimit" in kwargs:
                raise RuntimeError("ConnectError: html.duckduckgo.com refused")
            if "backend" not in kwargs:
                return []
            return [{"title": "Cuaca Jakarta", "href": "https://bmkg.go.id", "body": "Cerah 31C"}]

    fake = _IspBlockedDDGS()
    res = AndyWebSearch(ddgs_factory=lambda: fake).search("cuaca Jakarta", mode="text", timelimit="d")
    assert not res.error
    assert len(res.results) == 1
    assert fake.calls[0][1].get("timelimit") == "d"
    assert "timelimit" not in fake.calls[-1][1]
    assert "brave" in fake.calls[-1][1]["backend"]
    assert "duckduckgo" not in fake.calls[-1][1]["backend"]


def test_open_meteo_weather_and_city_extraction():
    import httpx
    from openjarvis.stive.search import extract_weather_city

    assert extract_weather_city("cuaca di Jakarta hari ini") == "Jakarta"
    assert extract_weather_city("Kalau di Manado cuacanya gimana?") == "Manado"
    assert extract_weather_city("Kalau di Medan gimana kondisinya?") == "Medan"
    assert extract_weather_city("di Medan kondisinya gimana?") == "Medan"
    assert extract_weather_city("di Bandung suhunya berapa sekarang?") == "Bandung"
    assert extract_weather_city("Manado cuacanya gimana?") == "Manado"
    assert extract_weather_city("cuaca gimana ya") == "Jakarta"
    assert extract_weather_city("kabar saya baik, kondisi hari ini di jakarta gimana") == "jakarta"
    assert extract_weather_city("lihat kondisi di Manado") == "Manado"
    assert extract_weather_city("suhu di Bandung sekarang") == "Bandung"
    assert extract_weather_city("apakah di Surabaya lagi hujan") == "Surabaya"
    assert extract_weather_city("coba cek cuacah di Medan gimana") == "Medan"
    assert extract_weather_city("cuacanya di Bandung sekarang") == "Bandung"
    assert extract_weather_city("weather in Tokyo today") == "Tokyo"
    assert extract_weather_city("cuaca hari ini") == "Jakarta"
    assert extract_weather_city("kurs dollar hari ini") is None
    assert extract_weather_city("kondisi baterai macbook") is None
    assert extract_weather_city("kondisi pasar saham hari ini") is None
    assert detect_search_intent("coba cek cuacah di Medan gimana").should_search is True
    assert detect_search_intent("kabar saya baik, kondisi hari ini di jakarta gimana").should_search is True
    assert detect_search_intent("Kalau di Medan gimana kondisinya?").should_search is True
    assert detect_search_intent("di Medan kondisinya gimana?").should_search is True
    assert detect_search_intent("lihat kondisi di Manado").should_search is True
    assert detect_search_intent("suhu di Bandung sekarang").should_search is True

    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(
                200,
                json={"results": [{"name": "Jakarta", "country": "Indonesia", "latitude": -6.2, "longitude": 106.8}]},
            )
        return httpx.Response(
            200,
            json={
                "current": {
                    "temperature_2m": 31.2,
                    "apparent_temperature": 35.0,
                    "relative_humidity_2m": 68,
                    "wind_speed_10m": 11.4,
                    "weather_code": 2,
                },
                "daily": {
                    "temperature_2m_max": [33.0],
                    "temperature_2m_min": [25.5],
                    "precipitation_probability_max": [40],
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as mock_client:
        engine = AndyWebSearch(http_client=mock_client)
        res = engine.search("cuaca di Jakarta hari ini", language="id")
    assert not res.error
    assert res.backend == "open-meteo"
    assert res.mode == "weather"
    assert len(res.results) == 1
    assert "31.2°C" in res.results[0].snippet
    assert "berawan sebagian" in res.results[0].snippet
    assert "68%" in res.results[0].snippet


def test_ddgs_single_backend_wt_fallback():
    class _EmptyIdDDGS:
        def __init__(self):
            self.calls = []

        def text(self, query: str, **kwargs):
            self.calls.append(dict(kwargs))
            if kwargs.get("region") == "wt-wt" and kwargs.get("backend") == "yahoo":
                return [{"title": "Global Hit", "href": "https://example.org", "body": "found"}]
            return []

    fake = _EmptyIdDDGS()
    res = AndyWebSearch(ddgs_factory=lambda: fake).search("topik langka", language="id")
    assert not res.error
    assert len(res.results) == 1
    assert res.results[0].title == "Global Hit"
    assert any(c.get("region") == "wt-wt" and c.get("backend") == "yahoo" for c in fake.calls)


def test_voice_exit_phrase():
    from openjarvis.stive.cli import _is_voice_exit_phrase

    assert _is_voice_exit_phrase("Exit.") is True
    assert _is_voice_exit_phrase("keluar") is True
    assert _is_voice_exit_phrase("selesai!") is True
    assert _is_voice_exit_phrase("bagaimana cara keluar dari vim") is False


def test_format_direct_weather_answer_id_en_and_passthrough():
    from openjarvis.stive.search import SearchItem, SearchResponse

    engine = AndyWebSearch()
    wx_id = SearchResponse(
        query="cuaca di Surabaya gimana",
        mode="weather",
        backend="open-meteo",
        region="id-id",
        results=[
            SearchItem(
                title="Cuaca Surabaya, Indonesia (Open-Meteo)",
                url="https://open-meteo.com/",
                snippet=(
                    "Kondisi saat ini di Surabaya, Indonesia: gerimis sedang, suhu 28°C "
                    "(terasa seperti 33°C), kelembapan 79%, angin 10.7 km/jam. "
                    "Rentang hari ini: 25.7°C–31.6°C, peluang hujan maks 100%."
                ),
                source="Open-Meteo",
            )
        ],
    )
    ans_id = engine.format_direct_answer(wx_id, language="id")
    assert ans_id is not None
    assert ans_id.endswith(", Ka.")
    assert "°C sampai " in ans_id
    assert "hingga 100%" in ans_id
    assert "maks " not in ans_id
    assert "°C–" not in ans_id
    assert ", terasa seperti 33°C, kelembapan" in ans_id

    wx_en = SearchResponse(
        query="weather in Tokyo today",
        mode="weather",
        backend="open-meteo",
        region="wt-wt",
        results=[
            SearchItem(
                title="Weather in Tokyo, Japan (Open-Meteo)",
                url="https://open-meteo.com/",
                snippet="Current conditions in Tokyo, Japan: rain, 6°C. Today's range: 4°C–8°C, rain chance up to 90%.",
                source="Open-Meteo",
            )
        ],
    )
    ans_en = engine.format_direct_answer(wx_en, language="en")
    assert ans_en is not None and "°C to 8°C" in ans_en

    assert engine.format_direct_answer(wx_id, language="ja") is None

    ddgs_res = SearchResponse(
        query="rilis Python terbaru",
        mode="text",
        backend="ddgs",
        region="id-id",
        results=[SearchItem(title="Python", url="https://python.org", snippet="Python 3.15")],
    )
    assert engine.format_direct_answer(ddgs_res, language="id") is None
