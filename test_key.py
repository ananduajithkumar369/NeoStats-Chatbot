from openai import OpenAI

client = OpenAI(api_key="YOUR_FULL_KEY_HERE")

try:
    print(client.models.list())
except Exception as e:
    print(e)
