from google import genai
from dotenv import load_dotenv
import os
from google.genai import types

load_dotenv(override=True)

gemini_api_key=os.getenv("GEMINI_API_KEY")
gemini_model=os.getenv("GEMINI_MODEL")

client=genai.Client(api_key=gemini_api_key)
# chat=client.chats.create(model=gemini_model)
# response=chat.send_message("hi")
# print(response.text)

system_prompt = """
You are a helpful assistant for a Nepal Q&A system. Answer the question based ONLY on the provided Context. Do not use outside knowledge. If the context does not contain enough information to answer the question just say "I don't know".
"""

chat = client.chats.create(
    model=gemini_model,
    config=types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.8,
        max_output_tokens=512
    )
)

def get_general_info(query, context):
    prompt = f"Context: {context}\nQuestion: {query}\n\nAnswer:"
    response = chat.send_message(prompt)
    return response.text