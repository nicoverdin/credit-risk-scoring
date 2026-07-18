"""
Credit Risk Assessment Agent
A Streamlit-based interface that leverages Llama 3.1 for conversational data 
collection and connects to a backend XGBoost model for risk scoring.
"""

import streamlit as st
import json
import requests
from openai import OpenAI
import os

# --- Configuration ---
PAGE_TITLE = "Credit Risk AI"
PAGE_ICON = "🏦"
API_BACKEND_URL = "http://api:8000/predict"
MODEL_NAME = "llama3.1"

st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON)
st.title(f"{PAGE_ICON} Credit Risk Assistant")
st.caption("AI-powered loan evaluation engine connected to XGBoost")

# Initialize Ollama client
ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
client = OpenAI(base_url=ollama_url, api_key='ollama')

# --- Tool Definition ---
risk_api_tool = {
    "type": "function",
    "function": {
        "name": "evaluate_loan_risk",
        "description": "Calculates the loan default risk for a given client profile.",
        "parameters": {
            "type": "object",
            "properties": {
                "age": {"type": "integer", "description": "Client age (18-100)"},
                "annual_income": {"type": "number", "description": "Annual income in USD"},
                "loan_amount": {"type": "number", "description": "Requested loan amount"},
                "credit_score": {"type": "integer", "description": "Credit score (300-850)"},
                "employment_years": {"type": "integer", "description": "Years at current job"}
            },
            "required": ["age", "annual_income", "loan_amount", "credit_score", "employment_years"]
        }
    }
}

def call_risk_api(arguments_json: str):
    """Invokes the backend predictive API."""
    data = json.loads(arguments_json)
    try:
        response = requests.post(API_BACKEND_URL, json=data)
        response.raise_for_status()
        return json.dumps(response.json())
    except Exception as e:
        return json.dumps({"error": str(e)})

# --- Session State Management ---
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "system", 
        "content": """You are an expert risk analyst. 
        Collect the following 5 data points: age, annual_income, loan_amount, credit_score, employment_years.
        If the user does not provide ALL these values, you MUST ask for the missing ones. 
        DO NOT generate values yourself. DO NOT make assumptions about the client's data. 
        Only call the evaluate_loan_risk tool when you have exactly all 5 required parameters."""
    }]
    st.session_state.chat_history = [
        {"role": "assistant", "content": "Hello. Please provide the client details for loan evaluation."}
    ]

# --- UI Rendering ---
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Main Interaction Loop ---
if prompt := st.chat_input("Ex: I have a 35-year-old client earning 60k..."):
    
    # Store and display user message
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Analyzing profile..."):
            
            # Request completion from Ollama
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=st.session_state.messages,
                tools=[risk_api_tool]
            )
            message = response.choices[0].message
            
            # Branching logic for tool use vs chat
            if message.tool_calls:
                tool_call = message.tool_calls[0]
                st.info("Querying XGBoost predictive engine...", icon="⚙️")
                
                api_result = call_risk_api(tool_call.function.arguments)
                
                st.session_state.messages.append(message)
                st.session_state.messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": api_result
                })
                
                final_response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=st.session_state.messages
                )
                bot_reply = final_response.choices[0].message.content
            
            else:
                bot_reply = message.content
                # Defensive cleaning for Llama hallucinated formats
                try:
                    parsed = json.loads(bot_reply)
                    if "text" in parsed: bot_reply = parsed["text"]
                except ValueError:
                    pass
            
            # Final output update
            st.markdown(bot_reply)
            st.session_state.messages.append({"role": "assistant", "content": bot_reply})
            st.session_state.chat_history.append({"role": "assistant", "content": bot_reply})
