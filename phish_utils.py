
import re
import numpy as np
from urllib.parse import urlparse

URL_RE = re.compile(r"https?://[^\s\"'<>\)\]]+", re.I)
TAG_RE = re.compile(r"<[^>]+>")
NONALPHA_RE = re.compile(r"[^a-z\s]")
SPACE_RE = re.compile(r"\s+")
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly",
              "is.gd", "buff.ly", "cutt.ly", "rb.gy"}
TEXT_MAX_CHARS = 5000     # نقص النص الطويل جداً
URL_MAX_CHARS = 20000     # الحد الأقصى للنص المفحوص لاستخراج الروابط

URL_FEATURE_NAMES = ["n_urls", "mean_url_len", "max_url_len", "n_ip_urls",
                     "n_at_urls", "mean_dots_in_host", "https_ratio",
                     "n_shorteners", "mean_hyphens_in_host"]


def clean_text(raw):
    t = str(raw)[:TEXT_MAX_CHARS]
    t = TAG_RE.sub(" ", t)
    t = URL_RE.sub(" urltoken ", t)
    t = t.lower()
    t = NONALPHA_RE.sub(" ", t)
    return SPACE_RE.sub(" ", t).strip()


def url_features(raw):
    urls = URL_RE.findall(str(raw)[:URL_MAX_CHARS])
    n = len(urls)
    if n == 0:
        return [0.0] * len(URL_FEATURE_NAMES)
    lens = [len(u) for u in urls]
    n_ip = n_at = n_short = n_https = 0
    dots, hyph = [], []
    for u in urls:
        try:
            host = (urlparse(u).hostname or "").lower()
        except ValueError:
            host = ""
        if IP_RE.match(host):
            n_ip += 1
        if "@" in u:
            n_at += 1
        if host in SHORTENERS:
            n_short += 1
        if u.lower().startswith("https"):
            n_https += 1
        dots.append(host.count("."))
        hyph.append(host.count("-"))
    return [float(n), float(np.mean(lens)), float(max(lens)), float(n_ip),
            float(n_at), float(np.mean(dots)), n_https / n, float(n_short),
            float(np.mean(hyph))]


def url_matrix(raws):
    M = np.array([url_features(r) for r in raws], dtype=float)
    keep = [i for i, n in enumerate(URL_FEATURE_NAMES) if n != "https_ratio"]
    M[:, keep] = np.log1p(M[:, keep])
    return M
