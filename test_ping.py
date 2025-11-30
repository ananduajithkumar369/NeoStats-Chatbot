import requests

try:
    r = requests.get("https://api.openai.com/v1/models", timeout=10)
    print("Status:", r.status_code)
    print("Response:", r.text)
except Exception as e:
    print("Ping Error:", e)
