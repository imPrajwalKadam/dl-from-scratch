from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM


#Download gpt 2 tokenizer
AutoTokenizer.from_pretrained("gpt2")


AutoTokenizer.from_pretrained("distilgpt2")

AutoModelForCausalLM.from_pretrained("distilgpt2")

print("Model Downloaded successfully")
