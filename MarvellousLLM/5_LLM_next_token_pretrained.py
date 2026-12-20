import torch
from transformers import AutoTokenizer 
from transformers import AutoModelForCausalLM


model_name = "distilgpt2"

#Load Tokenizer 
tokenizer = AutoTokenizer.from_pretrained(model_name)
#load pretrained language model

model = AutoModelForCausalLM.from_pretrained(model_name)

#inout prompt

prompt = "I Love"

#convert input into token ids

inputs = tokenizer(
    prompt,
    return_tensors = "pt"
)

#enable evaluation model

model.eval()

#perform inference without gradient calculations
with torch.no_grad():
    outputs = model(**inputs)
    
    
#Extract logits for final input position
    
logits = outputs.logits[0,-1,:]

probablities = torch.softmax(
    logits,
    dim = -1
)


#select 5 highest probablity tokens
values,indices = torch.topk(
    probablities,
    5
)

print("Input : ",prompt)

for value,index in zip(values,indices):
    token = tokenizer.decode([index.item()])
    print(repr(token),round(value.item(),4))
    