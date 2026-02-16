from flask import Blueprint, render_template, request, jsonify, session as flask_session
import asyncio
import pandas as pd
from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.tools.google_search_tool import GoogleSearchTool
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
import dotenv
from tools.pattern_model import get_market_prediction

dotenv.load_dotenv()

ai_bp = Blueprint("ask_ai", __name__, url_prefix="/ai")

# Constants
APP_NAME = "market_app"
USER_ID = "default_user"
SESSION_ID = "default_session"

session_service = InMemorySessionService()

retry_config = types.HttpRetryOptions(
    attempts=5,
    exp_base=7,
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504]
)

def init_agent_components(metrics_data=None, market_name="the market"):
    agent_description = (
        """You are a financial advisor. Your job is to answer questions about 
        the stock markets around the world only. Do not talk about anything else. 
        Your primary task is to understand the data and give its interpretation.
        If data is not present then use `google_search` function to get the information.
        Use `get_market_prediction` function to get the prediction for the market.
        """
    )
    
    if metrics_data:
        agent_description += f"\n\nMarket Data for {market_name}:\n{metrics_data}\n"

    market_agent = LlmAgent(
        name="market_expert",
        model=Gemini(model='gemini-2.5-flash', retry_options=retry_config),
        description=agent_description,
        tools=[GoogleSearchTool(bypass_multi_tools_limit=True), get_market_prediction]
    )
    
    
    runner = Runner(agent=market_agent, app_name=APP_NAME, session_service=session_service)
    # Return both as a tuple
    return runner, session_service

async def get_ai_response(prompt_text, metrics_data, market_name):
    # CORRECTED: Unpack the tuple into two separate variables
    runner, session_service = init_agent_components(metrics_data, market_name)
    
    # Ensure the session exists in this specific service instance
    try:
        await session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
        )
    except Exception:
        pass

    query = types.Content(role="user", parts=[types.Part(text=prompt_text)])
    response_text = ""
    
    # Now runner is the object, not a tuple
    async for event in runner.run_async(user_id=USER_ID, session_id=SESSION_ID, new_message=query):
        if event.content and event.content.parts:
            text_part = event.content.parts[0].text
            if text_part and text_part != "None":
                response_text += text_part
    return response_text

@ai_bp.route("/")
def ask_ai():
    return render_template("chat_page.html")

@ai_bp.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message")
    metrics = flask_session.get("Selected_metrics", "No data")
    market = flask_session.get("market_name", "Market")
    
    try:
        answer = asyncio.run(get_ai_response(user_message, metrics, market))
        return jsonify({"response": answer})
    except Exception as e:
        return jsonify({"response": f"Error: {str(e)}"}), 500