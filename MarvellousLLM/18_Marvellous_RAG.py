import chromadb

from sentence_transformers import SentenceTransformer,util
from ollama import chat

#Load pretrained model
model = SentenceTransformer("all-MiniLM-L6-v2")

#Connect to existing chromaDB Which we creaete in last program 17 file

client = chromadb.PersistentClient(path="./marvelousDB")

#open collection
collcetion = client.get_collection(name="marvellous_knowledge")


#Accept questions
query = input("Enter your question : ")

#generate query embedding
query_embedding = model.encode(query,convert_to_tensor = True)

#Retrive top 2 relevent results
results = collcetion.query(query_embeddings = [query_embedding.tolist()], n_results = 2)


#create context from retrived documents
documents = results["documents"][0]

context = "\n".join(documents)

print("Retrived context : ")
print(context)

