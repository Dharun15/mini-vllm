import requests

response = requests.post(
    "http://127.0.0.1:8000/stream",
    json={
        "prompt": "Explain transformers in one paragraph.",
        "max_new_tokens": 128,
        "temperature": 0.7,
    },
    stream=True,
)

for chunk in response.iter_content(chunk_size=None):
    if chunk:
        print(chunk.decode(), end="", flush=True)