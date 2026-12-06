"""Trích xuất tóm tắt truyện an toàn từ đường dẫn (URL) cho ứng dụng Streamlit."""

from __future__ import annotations

import ipaddress
import socket
from typing import Any
from urllib.parse import urlparse

import lxml.html
import requests

from src.crawl.crawler import (
    _block_text,
    _clean_whitespace,
    _extract_jsonld_book,
    fetch_page,
    parse_story_html,
)
from src.crawl.merge_data import normalize_genres

_BLOCKED_HOSTS: frozenset[str] = frozenset({"localhost", "localhost.localdomain"})
_BLOCKED_SUFFIXES: tuple[str, ...] = (".local", ".internal", ".localhost")
_COMMON_SUMMARY_XPATHS: tuple[str, ...] = (
    '//div[@itemprop="description"]',
    '//*[contains(@class, "desc-text")]',
    '//*[contains(@class, "book-detail__summary")]',
    '//*[contains(@class, "story-summary")]',
    '//*[contains(@class, "synopsis")]',
)


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    )


def validate_story_url(url: str) -> str:
    """Kiểm tra tính hợp lệ và chặn truy cập địa chỉ nội bộ/riêng tư."""
    cleaned = str(url or "").strip()
    if not cleaned:
        raise ValueError("Vui lòng nhập đường dẫn trang truyện.")

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Đường dẫn không hợp lệ. Chỉ hỗ trợ liên kết bắt đầu bằng http:// hoặc https://.")

    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname or hostname in _BLOCKED_HOSTS or hostname.endswith(_BLOCKED_SUFFIXES):
        raise ValueError("Không hỗ trợ truy cập địa chỉ nội bộ.")

    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_forbidden_ip(ip_literal):
            raise ValueError("Không hỗ trợ truy cập địa chỉ IP nội bộ hoặc riêng tư.")
        return cleaned

    try:
        addr_infos = socket.getaddrinfo(hostname, parsed.port or (443 if scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise RuntimeError(
            "Không thể phân giải tên miền của liên kết. Vui lòng kiểm tra lại đường dẫn hoặc kết nối mạng."
        ) from exc

    for _, _, _, _, sockaddr in addr_infos:
        if not sockaddr:
            continue
        try:
            resolved_ip = ipaddress.ip_address(sockaddr[0].split("%")[0])
        except ValueError:
            continue
        if _is_forbidden_ip(resolved_ip):
            raise ValueError("Không hỗ trợ truy cập địa chỉ IP nội bộ hoặc riêng tư.")

    return cleaned


def _extract_fallback_fields(html_text: str) -> tuple[str, str]:
    """Lấy tiêu đề và đoạn giới thiệu dự phòng từ JSON-LD, thẻ phổ biến hoặc thẻ meta."""
    doc = lxml.html.fromstring(html_text)
    ld_info = _extract_jsonld_book(doc)

    title = _clean_whitespace(str(ld_info.get("title", "")))
    if not title:
        for xp in ("//h1", '//meta[@property="og:title"]/@content', "//title"):
            nodes = doc.xpath(xp)
            if not nodes:
                continue
            raw = nodes[0] if isinstance(nodes[0], str) else nodes[0].text_content()
            candidate = _clean_whitespace(str(raw))
            if candidate:
                title = candidate
                break

    summary = _clean_whitespace(str(ld_info.get("description", "")))
    if not summary:
        for xp in _COMMON_SUMMARY_XPATHS:
            els = doc.xpath(xp)
            if els:
                candidate = _block_text(els[0])
                if candidate:
                    summary = candidate
                    break

    if not summary:
        for xp in ('//meta[@property="og:description"]/@content', '//meta[@name="description"]/@content'):
            nodes = doc.xpath(xp)
            if nodes:
                candidate = _clean_whitespace(str(nodes[0]))
                if candidate:
                    summary = candidate
                    break

    return title, summary


def extract_story_from_html(html_text: str, url: str) -> dict[str, Any]:
    """Trích xuất tiêu đề, văn án và thẻ thể loại chuẩn (nếu có) từ HTML trang truyện."""
    parsed_url = urlparse(url)
    host = (parsed_url.hostname or parsed_url.netloc or "").lower()
    if not str(html_text or "").strip():
        return {
            "title": "",
            "author": "",
            "summary": "",
            "url": url,
            "source": host,
            "web_genres": [],
            "web_genres_raw": "",
        }

    rec = parse_story_html(html_text, url=url, source_name=host)
    title = _clean_whitespace(str(rec.get("title", "")))
    summary = _clean_whitespace(str(rec.get("summary", "")))
    genres_raw = str(rec.get("genres_raw", "") or "")
    author = _clean_whitespace(str(rec.get("author", "")))
    source = str(rec.get("source", "") or host)

    if not summary or not title:
        fb_title, fb_summary = _extract_fallback_fields(html_text)
        if not title:
            title = fb_title
        if not summary:
            summary = fb_summary

    web_genres = normalize_genres(genres_raw) if genres_raw else []
    return {
        "title": title,
        "author": author,
        "summary": summary,
        "url": url,
        "source": source,
        "web_genres": web_genres,
        "web_genres_raw": genres_raw,
    }


def fetch_story_from_url(url: str, timeout: int = 12) -> dict[str, Any]:
    """Tải trang truyện từ URL và trích xuất văn án sạch để đưa vào bộ phân loại."""
    clean_url = validate_story_url(url)
    try:
        html_text = fetch_page(clean_url, delay=0.0, timeout=timeout)
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status in (403, 429):
            raise RuntimeError(
                "Trang web này đang chặn truy cập tự động — vui lòng sao chép và dán đoạn giới thiệu trực tiếp vào ô văn bản."
            ) from exc
        if status == 404:
            raise RuntimeError("Không tìm thấy trang truyện (404). Vui lòng kiểm tra lại đường dẫn.") from exc
        raise RuntimeError(
            f"Không thể tải nội dung từ liên kết (mã HTTP {status or 'lỗi'}). Vui lòng dán đoạn giới thiệu trực tiếp."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "Trang web phản hồi quá chậm (hết thời gian chờ) — vui lòng thử lại hoặc dán văn bản trực tiếp."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            "Không thể kết nối tới liên kết này — vui lòng kiểm tra mạng hoặc dán đoạn giới thiệu trực tiếp."
        ) from exc

    story = extract_story_from_html(html_text, clean_url)
    if len(story["summary"].split()) < 5:
        raise RuntimeError(
            "Không tìm thấy đoạn giới thiệu truyện trên trang này. Vui lòng sao chép và dán trực tiếp vào ô văn bản."
        )
    return story
