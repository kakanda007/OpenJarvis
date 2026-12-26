"""Hybrid Web Search for ANDY using the installed ``ddgs`` package (zero API key).

Provides:
- Indonesian/multilingual search intent detection (explicit & implicit freshness queries)
- Privacy guard so ``@local`` / ``pribadi`` / ``rahasia`` queries never leave the MacBook
- Compact prompt formatting for small local LLMs (e.g. ``qwen2.5:3b``) and cloud LLMs
- Safe raw terminal formatting and source footer (excluded from TTS voice output)
"""

from __future__ import annotations

import importlib.util
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional
from urllib.parse import urlparse

_PREFIX_LOCAL_RE = re.compile(r"^@(?:local|lokal)\s+", re.IGNORECASE)
_PREFIX_SEARCH_RE = re.compile(r"^@(?:web|search|cari)\s+", re.IGNORECASE)

_PRIVACY_RE = re.compile(
    r"(?:\b(?:pribadi|rahasia|offline|lokal\s+saja|jangan\s+kirim\s+ke\s+cloud|"
    r"private|confidential|keep\s+local)\b|プライベート|秘密|ローカルのみ|オフライン)",
    re.IGNORECASE,
)

_EXPLICIT_NEWS_RE = re.compile(
    r"^(?:tolong\s+)?(?:cari(?:kan)?\s+berita|berita\s+(?:terbaru|terkini|hari\s+ini)|"
    r"latest\s+news|breaking\s+news|最新ニュース)\s*[:\-]?\s*(.*)$",
    re.IGNORECASE,
)

_EXPLICIT_SEARCH_RE = re.compile(
    r"^(?:tolong\s+)?(?:"
    r"cari(?:kan)?\s+(?:di\s+)?(?:web|internet|google)|"
    r"googling|"
    r"web\s+search|"
    r"search\s+(?:the\s+)?web|"
    r"search\s+for|"
    r"lookup|"
    r"ウェブ検索|"
    r"検索して|"
    r"goleki\s+(?:nang|ing)\s+internet"
    r")\s*[:\-]?\s*(.+)$",
    re.IGNORECASE,
)

_TEXT_FALLBACK_BACKEND = "brave,yahoo,mojeek,startpage,wikipedia"
_NEWS_FALLBACK_BACKEND = "bing,yahoo"
_TEXT_SINGLE_FALLBACKS = ("brave", "yahoo", "startpage")

_WEATHER_KEYWORD_RE = re.compile(
    r"(?:\b(?:prakiraan\s+cuaca(?:h|nya)?|cuaca(?:h|nya)?|weather|suhu(?:nya)?|temperatur|mendung|hujan)\b|"
    r"\bkondisi(?:nya)?\s+(?:(?:cuaca|langit|udara)\s+)?(?:(?:hari\s+ini|saat\s+ini|sekarang)\s+)?di\s+[A-Za-z]|"
    r"\bdi\s+(?:kota\s+|daerah\s+)?[A-Za-z][A-Za-z\s\-]{1,30}?\s+(?:(?:hari\s+ini|sekarang|saat\s+ini|gimana|bagaimana)\s+){0,2}kondisi(?:nya)?\b|"
    r"天気)",
    re.IGNORECASE,
)
_WEATHER_CITY_RE = re.compile(
    r"(?:(?:prakiraan\s+)?cuaca(?:h|nya)?(?:\s+(?:di|kota|daerah))?\s+|"
    r"(?:suhu(?:nya)?|temperatur|mendung|hujan)(?:\s+(?:hari\s+ini|sekarang|saat\s+ini))?(?:\s+(?:di|kota|daerah))?\s+|"
    r"kondisi\s+(?:(?:cuaca|langit|udara)\s+)?(?:(?:hari\s+ini|saat\s+ini|sekarang)\s+)?di\s+(?:kota\s+|daerah\s+)?|"
    r"weather(?:\s+(?:in|at|for))?\s+)([A-Za-z][A-Za-z\s\-]{1,40})",
    re.IGNORECASE,
)
_WEATHER_DI_CITY_RE = re.compile(
    r"\bdi\s+(?:kota\s+|daerah\s+)?([A-Za-z][A-Za-z\s\-]{1,40}?)(?:\s+(?:cuaca(?:h|nya)?|suhu(?:nya)?|temperatur|kondisi(?:nya)?|lagi|sedang|hari\s+ini|sekarang|saat\s+ini|besok|gimana|bagaimana|berapa|ya|dong|hujan|mendung|cerah|panas)\b|[?!.,]|$)",
    re.IGNORECASE,
)
_WEATHER_PREFIX_CITY_RE = re.compile(
    r"^(?:(?:kalau|kalo|cek|lihat)\s+)?([A-Za-z][A-Za-z\-]{2,30})\s+(?:cuaca(?:h|nya)?|suhu(?:nya)?|hujan|mendung)\b",
    re.IGNORECASE,
)
_WEATHER_INVALID_CITIES = frozenset(
    {
        "hari ini", "sekarang", "saat ini", "besok", "today", "now", "tomorrow",
        "bagaimana", "gimana", "berapa", "apakah", "ya", "dong", "lagi", "sedang",
        "itu", "ini", "sana", "sini", "kondisi", "cuaca", "cuacanya", "suhu", "suhunya",
    }
)
_WEATHER_TAIL_STRIP_RE = re.compile(
    r"\s+\b(?:hari\s+ini|sekarang|saat\s+ini|besok|malam\s+ini|siang\s+ini|pagi\s+ini|sore\s+ini|"
    r"today|now|tomorrow|tonight|ya|dong|tolong|bagaimana|gimana|lagi|sedang)\b.*$",
    re.IGNORECASE,
)

_WMO_CODES_ID: dict[int, str] = {
    0: "cerah",
    1: "sebagian besar cerah",
    2: "berawan sebagian",
    3: "berawan",
    45: "berkabut",
    48: "berkabut tebal",
    51: "gerimis ringan",
    53: "gerimis sedang",
    55: "gerimis lebat",
    56: "gerimis beku ringan",
    57: "gerimis beku lebat",
    61: "hujan ringan",
    63: "hujan sedang",
    65: "hujan lebat",
    66: "hujan beku ringan",
    67: "hujan beku lebat",
    71: "salju ringan",
    73: "salju sedang",
    75: "salju lebat",
    77: "butiran salju",
    80: "hujan lokal ringan",
    81: "hujan lokal sedang",
    82: "hujan lokal deras",
    85: "hujan salju ringan",
    86: "hujan salju lebat",
    95: "hujan petir",
    96: "hujan petir disertai es ringan",
    99: "hujan petir disertai es lebat",
}

_WMO_CODES_EN: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "dense fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "light rain showers",
    81: "moderate rain showers",
    82: "heavy rain showers",
    95: "thunderstorm",
    96: "thunderstorm with light hail",
    99: "thunderstorm with heavy hail",
}


def extract_weather_city(query: str) -> Optional[str]:
    """Extract city name from a weather query, or default city if unspecified."""
    raw = (query or "").strip()
    if not raw or not _WEATHER_KEYWORD_RE.search(raw):
        return None
    for pattern in (_WEATHER_CITY_RE, _WEATHER_DI_CITY_RE, _WEATHER_PREFIX_CITY_RE):
        m = pattern.search(raw)
        if not m:
            continue
        candidate = _WEATHER_TAIL_STRIP_RE.sub("", m.group(1)).strip(" ?!.,")
        if candidate and candidate.lower() not in _WEATHER_INVALID_CITIES:
            return candidate
    default_city = os.environ.get("ANDY_DEFAULT_CITY", "Jakarta").strip()
    return default_city or "Jakarta"

_IMPLICIT_SEARCH_RE = re.compile(
    r"(?:"
    r"\b(?:cuaca(?:h|nya)?|prakiraan\s+cuaca(?:h|nya)?|weather(?:\s+in)?|suhu(?:nya)?|temperatur|mendung|hujan|"
    r"kurs\s+(?:dollar|dolar|usd|rupiah|idr|yen|jpy|sgd|euro|eur)|nilai\s+tukar|exchange\s+rate|"
    r"harga\s+(?:bitcoin|btc|eth|ethereum|emas|saham|bbm|bensin|pertamax)|"
    r"current\s+price|stock\s+price|"
    r"skor\s+(?:pertandingan|bola)|hasil\s+pertandingan|klasemen|"
    r"rilis\s+terbaru|versi\s+terbaru|update\s+terbaru|kabar\s+terbaru|"
    r"berita\s+(?:terbaru|terkini|hari\s+ini)|terkini|"
    r"latest\s+release|latest\s+version)\b|"
    r"\bkondisi(?:nya)?\s+(?:(?:cuaca|langit|udara)\s+)?(?:(?:hari\s+ini|saat\s+ini|sekarang)\s+)?di\s+[A-Za-z]+\b|"
    r"\bdi\s+(?:kota\s+|daerah\s+)?[A-Za-z][A-Za-z\s\-]{1,30}?\s+(?:(?:hari\s+ini|sekarang|saat\s+ini|gimana|bagaimana)\s+){0,2}kondisi(?:nya)?\b|"
    r"\b(?:rilis|release|versi|version|update|berita|news)\b.{0,35}\b(?:terbaru|terkini|latest|hari\s+ini|today)\b|"
    r"\b(?:terbaru|terkini|latest)\b.{0,25}\b(?:rilis|release|versi|version|update)\b|"
    r"天気|最新ニュース|為替|最新リリース|最新バージョン"
    r")",
    re.IGNORECASE,
)

_NEWS_HINT_RE = re.compile(
    r"(?:\b(?:berita|news|kabar\s+terbaru|breaking)\b|ニュース)",
    re.IGNORECASE,
)

_TODAY_HINT_RE = re.compile(
    r"(?:\b(?:hari\s+ini|today|saiki)\b|今日)",
    re.IGNORECASE,
)

_WEEK_HINT_RE = re.compile(
    r"(?:\b(?:minggu\s+ini|terbaru|terkini|latest|this\s+week)\b|最新|今週)",
    re.IGNORECASE,
)

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class SearchItem:
    """Single normalized web or news search result."""

    title: str
    url: str
    snippet: str
    source: str = ""
    published: str = ""


@dataclass(frozen=True, slots=True)
class SearchResponse:
    """Aggregated result from :class:`AndyWebSearch`."""

    query: str
    mode: str
    backend: str
    region: str
    results: list[SearchItem] = field(default_factory=list)
    latency_ms: float = 0.0
    error: str = ""


@dataclass(frozen=True, slots=True)
class SearchIntent:
    """Decision on whether a prompt should trigger live web search."""

    should_search: bool
    clean_query: str
    mode: str = "text"
    timelimit: str | None = None
    explicit: bool = False
    reason: str = ""


def search_dependency_status() -> dict[str, bool]:
    """Return availability of web search packages."""
    return {
        "ddgs": importlib.util.find_spec("ddgs") is not None,
        "httpx": importlib.util.find_spec("httpx") is not None,
    }


def region_for_language(lang: str, override: str | None = None) -> str:
    """Map ANDY language preference to a DDGS region code."""
    ov = (override or "").strip().lower()
    if ov and ov != "auto":
        return ov
    norm = (lang or "id").strip().lower()
    if norm in ("id", "jv"):
        return "id-id"
    if norm == "ja":
        return "jp-jp"
    if norm == "en":
        return "wt-wt"
    return "id-id"


def strip_search_prefix(query: str) -> str:
    """Strip leading ``@web``, ``@search``, or ``@cari`` prefix if present."""
    text = (query or "").strip()
    if _PREFIX_SEARCH_RE.match(text):
        return _PREFIX_SEARCH_RE.sub("", text, count=1).strip()
    return text


def _infer_timelimit(text: str) -> str | None:
    if _TODAY_HINT_RE.search(text):
        return "d"
    if _WEEK_HINT_RE.search(text):
        return "w"
    return None


def _clean_http_url(raw_url: str) -> str:
    """Return URL only if it is an absolute ``http://`` or ``https://`` link."""
    url = (raw_url or "").strip()
    if url.startswith("http://") or url.startswith("https://"):
        return url
    return ""


def _domain_from_url(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def _normalize_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", (text or "").strip())


def _truncate(text: str, limit: int) -> str:
    clean = _normalize_whitespace(text)
    if len(clean) <= limit:
        return clean
    return clean[: max(0, limit - 1)].rstrip() + "…"


def detect_search_intent(query: str, *, auto_enabled: bool = True) -> SearchIntent:
    """Determine if *query* should trigger a live web/news search."""
    raw = (query or "").strip()
    if not raw:
        return SearchIntent(should_search=False, clean_query="")

    # Privacy/local guard: never send local or private prompts to the internet.
    if _PREFIX_LOCAL_RE.match(raw) or _PRIVACY_RE.search(raw):
        return SearchIntent(
            should_search=False,
            clean_query=raw,
            reason="privacy/local",
        )

    # 1. Explicit inline prefix: @web / @search / @cari
    if _PREFIX_SEARCH_RE.match(raw):
        cleaned = strip_search_prefix(raw)
        if not cleaned:
            return SearchIntent(should_search=False, clean_query="")
        mode = "news" if _NEWS_HINT_RE.search(cleaned) else "text"
        return SearchIntent(
            should_search=True,
            clean_query=cleaned,
            mode=mode,
            timelimit=_infer_timelimit(cleaned),
            explicit=True,
            reason="prefix eksplisit (@web/@search/@cari)",
        )

    # 2. Explicit news request
    news_match = _EXPLICIT_NEWS_RE.match(raw)
    if news_match:
        tail = news_match.group(1).strip()
        cleaned = tail or raw
        tl = "d" if _TODAY_HINT_RE.search(raw) else "w"
        return SearchIntent(
            should_search=True,
            clean_query=cleaned,
            mode="news",
            timelimit=tl,
            explicit=True,
            reason="permintaan berita eksplisit",
        )

    # 3. Explicit natural-language web search trigger
    exp_match = _EXPLICIT_SEARCH_RE.match(raw)
    if exp_match:
        cleaned = exp_match.group(1).strip()
        mode = "news" if _NEWS_HINT_RE.search(cleaned) else "text"
        return SearchIntent(
            should_search=True,
            clean_query=cleaned or raw,
            mode=mode,
            timelimit=_infer_timelimit(cleaned),
            explicit=True,
            reason="permintaan pencarian web eksplisit",
        )

    # 4. Implicit freshness/real-time query (only when auto search is enabled)
    if auto_enabled and _IMPLICIT_SEARCH_RE.search(raw):
        mode = "news" if _NEWS_HINT_RE.search(raw) else "text"
        return SearchIntent(
            should_search=True,
            clean_query=raw,
            mode=mode,
            timelimit=_infer_timelimit(raw) if mode == "news" else None,
            explicit=False,
            reason="butuh data real-time / terkini",
        )

    return SearchIntent(should_search=False, clean_query=raw)


def _clamp_max_results(value: int | None, default: int = 5) -> int:
    try:
        parsed = int(value) if value is not None else default
    except (TypeError, ValueError):
        parsed = default
    return max(1, min(10, parsed))


class AndyWebSearch:
    """Zero-key web & news search backed by ``ddgs``."""

    def __init__(
        self,
        *,
        max_results: int | None = None,
        region: str | None = None,
        ddgs_factory: Callable[[], Any] | None = None,
        http_client: Any = None,
    ) -> None:
        env_max = os.environ.get("ANDY_WEB_MAX_RESULTS", "5").strip()
        default_max = _clamp_max_results(env_max, default=5)
        self.max_results = _clamp_max_results(max_results, default=default_max)
        self.region = (region or os.environ.get("ANDY_WEB_REGION") or "auto").strip()
        self._ddgs_factory = ddgs_factory
        self._http_client = http_client

    def _search_open_meteo(self, query: str, *, language: str = "id") -> Optional[SearchResponse]:
        """Fetch live weather via free, keyless Open-Meteo geocoding + forecast APIs."""
        city = extract_weather_city(query)
        if not city:
            return None
        t0 = time.perf_counter()
        chosen_region = region_for_language(language, override=self.region)

        def _fetch_with(client: Any) -> Optional[SearchResponse]:
            geo_resp = client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": city, "count": 1, "language": "id", "format": "json"},
            )
            geo_resp.raise_for_status()
            geo_data = geo_resp.json()
            results = geo_data.get("results") if isinstance(geo_data, dict) else None
            if not results:
                return None
            place = results[0]
            lat = place["latitude"]
            lon = place["longitude"]
            resolved_name = str(place.get("name") or city)
            country = str(place.get("country") or "").strip()
            location_label = f"{resolved_name}, {country}" if country else resolved_name

            wx_resp = client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "timezone": "auto",
                    "forecast_days": 1,
                },
            )
            wx_resp.raise_for_status()
            wx = wx_resp.json()
            current = wx.get("current") or {}
            daily = wx.get("daily") or {}

            temp = current.get("temperature_2m")
            feels = current.get("apparent_temperature")
            humidity = current.get("relative_humidity_2m")
            wind = current.get("wind_speed_10m")
            wmo_code = int(current.get("weather_code", 0) or 0)

            tmax_list = daily.get("temperature_2m_max") or []
            tmin_list = daily.get("temperature_2m_min") or []
            pop_list = daily.get("precipitation_probability_max") or []
            tmax = tmax_list[0] if tmax_list else None
            tmin = tmin_list[0] if tmin_list else None
            pop = pop_list[0] if pop_list else None

            if (language or "id").lower() == "en":
                cond = _WMO_CODES_EN.get(wmo_code, f"weather code {wmo_code}")
                snippet = (
                    f"Current conditions in {location_label}: {cond}, {temp}°C (feels like {feels}°C), "
                    f"humidity {humidity}%, wind {wind} km/h."
                )
                if tmin is not None and tmax is not None:
                    snippet += f" Today's range: {tmin}°C–{tmax}°C"
                if pop is not None:
                    snippet += f", rain chance up to {pop}%."
                title = f"Weather in {location_label} (Open-Meteo)"
            else:
                cond = _WMO_CODES_ID.get(wmo_code, f"kode cuaca {wmo_code}")
                snippet = (
                    f"Kondisi saat ini di {location_label}: {cond}, suhu {temp}°C (terasa seperti {feels}°C), "
                    f"kelembapan {humidity}%, angin {wind} km/jam."
                )
                if tmin is not None and tmax is not None:
                    snippet += f" Rentang hari ini: {tmin}°C–{tmax}°C"
                if pop is not None:
                    snippet += f", peluang hujan maks {pop}%."
                title = f"Cuaca {location_label} (Open-Meteo)"

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SearchResponse(
                query=query,
                mode="weather",
                backend="open-meteo",
                region=chosen_region,
                results=[
                    SearchItem(
                        title=title,
                        url="https://open-meteo.com/",
                        snippet=snippet,
                        source="Open-Meteo",
                    )
                ],
                latency_ms=elapsed_ms,
            )

        try:
            if self._http_client is not None:
                return _fetch_with(self._http_client)
            import httpx

            with httpx.Client(timeout=8.0) as tmp_client:
                return _fetch_with(tmp_client)
        except Exception:
            return None

    def _create_client(self) -> Any:
        if self._ddgs_factory is not None:
            return self._ddgs_factory()
        from ddgs import DDGS

        return DDGS()

    def _normalize_items(self, raw_items: list[dict[str, Any]], limit: int) -> list[SearchItem]:
        seen_keys: set[str] = set()
        items: list[SearchItem] = []
        for entry in raw_items or []:
            if not isinstance(entry, dict):
                continue
            url = _clean_http_url(str(entry.get("href") or entry.get("url") or ""))
            title = _normalize_whitespace(str(entry.get("title") or "")) or "Tanpa Judul"
            dedup_key = f"u:{url}" if url else f"t:{title.lower()}"
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            snippet = _truncate(str(entry.get("body") or entry.get("snippet") or ""), 400)
            source = _normalize_whitespace(str(entry.get("source") or ""))
            published = _normalize_whitespace(str(entry.get("date") or entry.get("published") or ""))
            items.append(
                SearchItem(
                    title=title,
                    url=url,
                    snippet=snippet,
                    source=source,
                    published=published,
                )
            )
            if len(items) >= limit:
                break
        return items

    def search(
        self,
        query: str,
        *,
        mode: str = "text",
        max_results: int | None = None,
        language: str = "id",
        region: str | None = None,
        timelimit: str | None = None,
    ) -> SearchResponse:
        """Execute a live web or news search and return normalized results."""
        q = strip_search_prefix(query)
        target_mode = "news" if (mode or "").strip().lower() == "news" else "text"
        limit = _clamp_max_results(max_results, default=self.max_results)
        chosen_region = region_for_language(language, override=region or self.region)

        t0 = time.perf_counter()
        if not q:
            return SearchResponse(
                query="",
                mode=target_mode,
                backend="ddgs",
                region=chosen_region,
                results=[],
                latency_ms=0.0,
                error="Kata kunci pencarian kosong.",
            )

        if (
            target_mode == "text"
            and extract_weather_city(q) is not None
            and (self._ddgs_factory is None or self._http_client is not None)
        ):
            wx_res = self._search_open_meteo(q, language=language)
            if wx_res is not None and wx_res.results:
                return wx_res

        try:
            client = self._create_client()
            raw_rows: list[dict[str, Any]] = []
            used_mode = target_mode

            kwargs: dict[str, Any] = {"region": chosen_region, "max_results": limit}
            if timelimit:
                kwargs["timelimit"] = timelimit

            last_err: Exception | None = None

            def _try_call(fn: Callable[..., Any], call_kwargs: dict[str, Any]) -> list[dict[str, Any]]:
                nonlocal last_err
                try:
                    return list(fn(q, **call_kwargs) or [])
                except TypeError:
                    # Simple test fakes may not accept optional backend kwargs.
                    if "backend" in call_kwargs:
                        return []
                    raise
                except Exception as exc:
                    last_err = exc
                    return []

            def _run_text_cascade() -> list[dict[str, Any]]:
                rows = _try_call(client.text, kwargs)
                if not rows and "timelimit" in kwargs:
                    no_tl = {k: v for k, v in kwargs.items() if k != "timelimit"}
                    rows = _try_call(client.text, no_tl)
                if not rows:
                    rows = _try_call(
                        client.text,
                        {"region": chosen_region, "max_results": limit, "backend": _TEXT_FALLBACK_BACKEND},
                    )
                if not rows:
                    for single_backend in _TEXT_SINGLE_FALLBACKS:
                        rows = _try_call(
                            client.text,
                            {"region": "wt-wt", "max_results": limit, "backend": single_backend},
                        )
                        if rows:
                            break
                return rows

            if target_mode == "news":
                raw_rows = _try_call(client.news, kwargs)
                if not raw_rows:
                    raw_rows = _try_call(client.news, {**kwargs, "backend": _NEWS_FALLBACK_BACKEND})
                if not raw_rows:
                    used_mode = "text"
                    raw_rows = _run_text_cascade()
            else:
                raw_rows = _run_text_cascade()

            items = self._normalize_items(raw_rows, limit)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if not items and last_err is not None:
                return SearchResponse(
                    query=q,
                    mode=used_mode,
                    backend="ddgs",
                    region=chosen_region,
                    results=[],
                    latency_ms=elapsed_ms,
                    error=str(last_err),
                )
            return SearchResponse(
                query=q,
                mode=used_mode,
                backend="ddgs",
                region=chosen_region,
                results=items,
                latency_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SearchResponse(
                query=q,
                mode=target_mode,
                backend="ddgs",
                region=chosen_region,
                results=[],
                latency_ms=elapsed_ms,
                error=str(exc),
            )

    def format_direct_answer(
        self,
        response: SearchResponse,
        *,
        language: str = "id",
    ) -> Optional[str]:
        """Return a polished 0-token answer for structured Open-Meteo weather results."""
        if response.backend != "open-meteo" or response.mode != "weather" or not response.results:
            return None
        lang = (language or "id").strip().lower()
        if lang not in ("id", "en"):
            return None
        snippet = response.results[0].snippet.strip()
        if not snippet:
            return None
        if lang == "id":
            polished = (
                snippet.replace("°C–", "°C sampai ")
                .replace("maks ", "hingga ")
                .replace(" (terasa seperti ", ", terasa seperti ")
                .replace("), ", ", ")
                .rstrip(".")
            )
            return f"{polished}, Ka."
        return snippet.replace("°C–", "°C to ")

    def format_for_prompt(
        self,
        response: SearchResponse,
        *,
        max_snippet_chars: int = 260,
    ) -> str:
        """Format search results into a compact context block for the LLM (without raw URLs)."""
        if not response.results:
            return ""
        today = datetime.now().strftime("%Y-%m-%d")
        lines = [
            f"[Hasil Pencarian Web Terkini — tanggal {today} — query: \"{response.query}\"]"
        ]
        for idx, item in enumerate(response.results, start=1):
            snippet = _truncate(item.snippet, max_snippet_chars)
            host = item.source or _domain_from_url(item.url)
            meta_bits = [b for b in (host, item.published) if b]
            meta = f" ({', '.join(meta_bits)})" if meta_bits else ""
            lines.append(f"[{idx}] {item.title}{meta}\n    {snippet}")
        lines.append(
            "Instruksi: Rangkum jawaban dalam 2–4 kalimat padat dan alami berdasarkan hasil di atas. "
            "Jangan menyalin daftar URL mentah karena sumber sudah ditampilkan terpisah. "
            "Jangan mengarang angka atau fakta di luar hasil pencarian."
        )
        return "\n".join(lines)

    def format_raw_display(self, response: SearchResponse) -> str:
        """Format search results cleanly for terminal ``--raw`` output."""
        if response.error:
            return f"Gagal mencari '{response.query}': {response.error}"
        if not response.results:
            return f"Tidak ada hasil ditemukan untuk '{response.query}'."
        lines: list[str] = []
        for idx, item in enumerate(response.results, start=1):
            meta_bits = [b for b in (item.source, item.published) if b]
            meta = f" — {', '.join(meta_bits)}" if meta_bits else ""
            lines.append(f"{idx}. {item.title}{meta}")
            if item.snippet:
                lines.append(f"   {item.snippet}")
            if item.url:
                lines.append(f"   {item.url}")
        return "\n".join(lines)

    def format_sources_footer(self, response: SearchResponse, limit: int = 4) -> str:
        """Format a compact sources footer for display (clean HTTP URLs only, not fed to TTS)."""
        shown = [item for item in response.results if _clean_http_url(item.url)][: max(1, limit)]
        if not shown:
            return ""
        lines = ["Sumber:"]
        for item in shown:
            lines.append(f"- {item.title} ({item.url})")
        return "\n".join(lines)

    def status(self) -> dict[str, Any]:
        """Return web search status summary for ``status`` subcommand."""
        deps = search_dependency_status()
        raw_mode = os.environ.get("ANDY_WEB_SEARCH", "auto").strip().lower()
        mode = "off" if raw_mode in ("off", "false", "0", "mati") else "auto"
        return {
            "mode": mode,
            "ddgs": deps["ddgs"],
            "max_results": self.max_results,
            "region": self.region,
        }


__all__ = [
    "AndyWebSearch",
    "SearchIntent",
    "SearchItem",
    "SearchResponse",
    "detect_search_intent",
    "extract_weather_city",
    "region_for_language",
    "search_dependency_status",
    "strip_search_prefix",
]
