from sentence_transformers import SentenceTransformer
from sentence_transformers import util

#Load pretrained model
model = SentenceTransformer("all-MiniLM-L6-v2")

#knowledge Base (In future i add here PDF) 
documents = [
    "Python is used for machine learning"
    ,"Java is used for enterprised application",
    "SQL is used to manage databasees",
    "HTML is used to create web pages",
    "Tenserflow is used for deep learning"
]



#generate document embedding
document_embedding = model.encode(documents,convert_to_tensor = True)

#Accept questions
query = input("Enter your question : ")


#generate query embedding
query_embedding = model.encode(query,convert_to_tensor = True)


#Calculate similarity
scores = util.cos_sim(query_embedding,document_embedding)[0]

#Find top 2 maching document
top_result = scores.topk(2)

print("top 2 relevent documents")

for index in top_result.indices:
    print(documents[index.item()])
    
    
