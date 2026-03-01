import os
from google import genai
from google.genai import types
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import json

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    raise ValueError("CRITICAL ERROR: GEMINI_API_KEY environment variable is not set!")


ai_client = genai.Client(api_key=api_key)

class CustomerEmail(BaseModel):
    customer_name: str
    email_text: str


app = FastAPI()


@app.post("/triage_email")
def triage_email(payload: CustomerEmail):
    
   
    user_email_text = payload.email_text
    
    system_rules = """You are a Customer Support Routing Engine for the e-commerce startup 'TechKart'.
                      You will receive the email text from the user's email.
                      Your job is to give a raw json output containing exactly these keys:
                      {
                          "urgency": "HIGH" or "MEDIUM" or "LOW", 
                          "department": "Billing" or "Technical Support" or "Shipping",
                          "summary": "a concise summary of the problem the customer is facing",
                          "draft_response": "draft a suitable email response for the customer"
                      }"""
    
    ai_response = ai_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=user_email_text,
        config=types.GenerateContentConfig(
            system_instruction=system_rules,
            response_mime_type="application/json"
        )
    )

   
    return json.loads(ai_response.text)

if __name__ == "__main__":
    print("Starting server... Press Ctrl+C to stop.")
    uvicorn.run(app, host="127.0.0.1", port=8000)