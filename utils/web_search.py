# utils/web_search.py
import os, requests
from config import config as cfg

def bing_search(query, count=3):
    key = os.getenv("BING_SEARCH_API_KEY") or cfg.BING_SEARCH_API_KEY
    if not key:
        return []
    endpoint = "https://api.bing.microsoft.com/v7.0/search"
    headers = {"Ocp-Apim-Subscription-Key": key}
    params = {"q": query, "textDecorations": True, "textFormat": "HTML", "count": count}
    r = requests.get(endpoint, headers=headers, params=params, timeout=10)
    data = r.json()
    results = []
    for item in data.get("webPages", {}).get("value", [])[:count]:
        results.append({"name": item.get("name"), "url": item.get("url"), "snippet": item.get("snippet")})
    return results