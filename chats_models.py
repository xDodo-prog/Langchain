import requests 
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage , AIMessage, SystemMessage

load_dotenv()

model = init_chat_model(
    
    model = 'gpt-4.1-mini',
    temperature = 0.1
)

conversation = [
    SystemMessage("You are a helpful assistant that can provide weather information for any city in the world. You can use the get_weather tool to get the weather information for a specific city."),
    HumanMessage("What is the weather like in Paris?"),
    AIMessage("The weather in Paris is currently sunny with a temperature of 25 degrees Celsius.")
    ] #OPEN_AI_KEY needed

response = model.invoke('Hello, what is Python?')

print(response)
print(response.content)