from ollama import chat
import json


#prompt for LLM
prompt = """Give me the information about python programming language.
return the result as JSON with these keys:
language
type
creator
"""

#Execute LLM
model = "llama3.2:1b"

response = chat(
    model = model,
    messages = [
        {
            "role":"user",
            "content" : prompt
        }
    ]
)

answer = response.message.content
print("LLM Response : ")
print(answer)
