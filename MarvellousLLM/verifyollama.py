from ollama import chat
response =chat(
    model = "llama3.2:1b",
    messages = [
        {
            "role":"user",
            "content":"Hello , Explain Artificial Intelligience."

        }
    ] 
) 

print(response.message.content)