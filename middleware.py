from dotenv import load_dotenv
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, ModelResponse, dynamic_prompt

load_dotenv()

@dataclass
class Context:
    user_role: str


@dynamic_prompt
def user_role_prompt(request: ModelRequest) -> str:
    user_role = request.runtime.context.user_role
    
    base_prompt = "You are a helpful assistant that can provide information about the user's role. "
    
    match user_role:
        case 'admin':
            return base_prompt + "The user is an admin."
        case 'regular_user':
            return base_prompt + "The user is a regular user."
        case _:
            return base_prompt + "The user's role is unknown." 
        

agent = create_agent(
    model = 'gpt-4.1-mini',
    middleware = [user_role_prompt],
    context_schema = Context
)

response = agent.invoke({
    'message':[{'role': 'user', 'content': 'What is my role?'}]
    
}, context = Context(user_role='admin'))


print(response.content)