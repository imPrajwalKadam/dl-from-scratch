import torch
from transformers import AutoTokenizer 
from transformers import AutoModelForCausalLM


model_name = "distilgpt2"

#Load Tokenizer 
tokenizer = AutoTokenizer.from_pretrained(model_name)
#load pretrained language model

model = AutoModelForCausalLM.from_pretrained(model_name)

#Input Sentence
sentence = "India is my country"


inputs = tokenizer(
    sentence,
    return_tensors ="pt" 
)


#Extract token ids
token_ids = inputs["input_ids"]

#Access the pretrained input embedding layer
embedding_layer = model.get_input_embeddings()

#Retrive the embedding vectors

embeddings = embedding_layer(token_ids)


print("Input sentence : ",sentence)

print("Token Ids :")
print(token_ids)

print("Embedding Shape : ")

print(embeddings.shape)

print("First Token Embedding")
print(embeddings[0,0, :10])

