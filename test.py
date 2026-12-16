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
'''
from engine.sequence import Sequence

seq = Sequence(
    prompt="Hello",
    token_ids=[1, 2, 3],
)

print(seq)

seq.append_token(4)
seq.append_token(5)

print(seq.get_all_tokens())

seq.set_running()
print(seq)

seq.set_finished()
print(seq)'''
'''
from engine.sequence import Sequence
from engine.request_queue import RequestQueue

queue = RequestQueue()

for i in range(3):

    seq = Sequence(
        prompt=f"Prompt {i}",
        token_ids=[1, 2, 3],
    )

    queue.add(seq)

print(queue)

while not queue.empty():

    seq = queue.pop()

    print(seq)

print(queue)'''