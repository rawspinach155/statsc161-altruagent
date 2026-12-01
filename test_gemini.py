
import os
import httpx
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
model = os.getenv("OPENAI_MODEL")
base_url = os.getenv("OPENAI_BASE_URL")

response = httpx.post(
    f"{base_url.rstrip('/')}/chat/completions",
    headers={"Authorization": f"Bearer {api_key}"},
    json={
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "Say hello and name one Pokemon."
            }
        ]
    },
    timeout=60
)

if response.status_code == 200:
    print("Gemini connection successful!")
    print(response.json()["choices"][0]["message"]["content"])
else:
    print("Error:", response.status_code)
    print(response.text)
