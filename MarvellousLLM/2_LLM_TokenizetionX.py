from transformers import AutoTokenizer


#Load Pretrained Tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")

#Input Sentence
sentence  = "Python is easy programming language I love AI" 

#convert the sentence into tokens
tokens = tokenizer.tokenize(sentence)

token_ids = tokenizer.encode(
    sentence,
    add_special_tokens = False
)

# Convert Token ids back to text
decoded = tokenizer.decode(token_ids)

print("Original Sectence : ",sentence)

print("Tokens : ",tokens)

print("Token Ids : ",token_ids)

print("Decoded Sentence : ",decoded)






