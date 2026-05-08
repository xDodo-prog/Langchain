from dataclasses import dataclass

import requests
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver


load_dotenv()


@dataclass
class Context:
    user_id: str
    
@dataclass
class ResponseFormat:
    summary: str
    temperature_celsius: float
    temperature_fahrenheit: float
    humidity: float
    

@tool('get_weather' , description="Get the weather of a city", return_direct=False)

@tool('locale_user', description="Get the locale of the user")
def locale_user(runtime : ToolRuntime[Context]):
    match runtime.context.user_id:
        case 'ABC123':
            return 'Paris'
        case '456':
            return 'New York'
        case _:
            return 'Unknown'

def get_weather(city:str):
    response = requests.get(f"https://wttr.in/{city}?format=j1")
    return response.json()

model = init_chat_model(
    model = 'gpt-4.1-mini', #OPEN_AI_KEY needed
    temperature = 0.3
)

checkpointer = InMemorySaver()

#Ici on crée un agent avec le modèle, les outils, le prompt système, le schéma de contexte, le format de réponse et le checkpointer. Le checkpointer permet de sauvegarder les conversations pour une utilisation ultérieure.
agent = create_agent(
    model = model, #OPEN_AI_KEY needed
    tools = [get_weather , locale_user],
    system_prompt = "You are a helpful assistant that can provide weather information for any city in the world. You can use the get_weather tool to get the weather information for a specific city.",
    context_schema = Context,
    response_format = ResponseFormat,
    checkpointer = checkpointer
)

config = {'configurable': {'thread_id':1}}
response = agent.invoke({
    'message':[{
        'role': 'user',
        'content': 'What is the weather like?'       
    }]},
    
    config = config,
    context = Context(user_id='ABC123')
)

print(response['structured_response'])
