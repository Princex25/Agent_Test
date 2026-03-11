import os
import random

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
#from google.adk.tools import google_search

#https://docs.litellm.ai/docs/providers/openrouter
model = LiteLlm(
    model="openrouter/openai/gpt-oss-120b:free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)


# def get_dad_joke():
#     jokes = [
#         "Why did the chicken cross the road? To get to the other side!",
#         "What do you call a belt made of watches? A waist of time.",
#         "What do you call fake spaghetti? An impasta!",
#         "Why did the scarecrow win an award? Because he was outstanding in his field!",
#     ]
#     return random.choice(jokes)


root_agent = Agent(
    name="dad_joke_agent",
    model=model,
    description="Dad joke agent",
    instruction="""
    You are a helpful assistant
    """,
    #tools=[google_search],
)
