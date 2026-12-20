from ollama import chat

#Select the Local LLM
model = "llama3.2:1b"

#define prompts
prompts = [
    "explain recursion",
    "explain recursion in python in 3 simple points",
    """You are expericenced python teacher
    Explain resursion for beginner.
    Give one simple example.""",
    """Convert programming languages to uppercase.
    Example 1 :
    Input : python
    Output : PYTHON
    
    Example 2 :
        Input : Java
        Output : JAVA
        
    Input : javascript
    Output : """"""
    """    
]

#Execute every prompt 
for index,prompt in enumerate(prompts,start = 1):
    print("-"*40)
    print("Prompt number :",index)
    
    print("Input Prompt : ",prompt)
        
    response = chat(
        model = model,
        messages = [
            {
                "role":"user",
                "content" : prompt
            }
        ]
    )
    
    
    print("\n Response from LLM is  : ")
    
    print(response.message.content)
    
    

