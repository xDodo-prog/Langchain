from dotenv import load_dotenv

from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model(
    model = 'gpt-4.1-mini'
)

message = {
    'role': 'user',
    'content': [
        {'type': 'text', 'text': 'Describe the content od this image'},
        {'type': 'image', 'url': 'https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/640px-PNG_transparency_demonstration_1.png'}
        
    ]
}

response = model.invoke([message])

print(response.content)