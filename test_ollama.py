import requests

# Test chat
payload = {
    'model': 'llama3.2:3b',
    'messages': [{'role': 'user', 'content': 'Hello, what is 2+2?'}]
}
try:
    response = requests.post('http://localhost:11434/v1/chat/completions', json=payload, timeout=30)
    print('Chat Status:', response.status_code)
    if response.status_code == 200:
        content = response.json()['choices'][0]['message']['content']
        print('Chat Response:', content[:200] + '...' if len(content) > 200 else content)
    else:
        print('Error:', response.text)
except Exception as e:
    print('Chat Error:', e)