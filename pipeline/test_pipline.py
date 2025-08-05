import requests

res = requests.post(
    "http://localhost:8000/v1/chat/completions",
    headers={"Content-Type": "application/json"},
    json={
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that gives a score between 0 and 1."},
            {"role": "user", "content": "Question: Who is the president of France? \nAnswer: Emmanuel Macron."}
        ],
        "temperature": 0.0
    }
)
print(res.json())