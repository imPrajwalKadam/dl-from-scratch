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
    ],
    format = "json"
)

answer = response.message.content
print("LLM Response : ")
print(answer)

#convert jsone string into python dictonary
data = json.loads(answer)

print("Data fro disconary is : ",data)

print("Data from dictonary")

print("Language : ",data.get("language"))
print("Type : ",data.get("type"))
print("Creator : ",data.get("creator"))
