import chromadb

from sentence_transformers import SentenceTransformer
from sentence_transformers import util

#Load pretrained model
model = SentenceTransformer("all-MiniLM-L6-v2")

#knowledge Base (In future i add here PDF) 
# documents = [
#     "Python is used for machine learning"
#     ,"Java is used for enterprised application",
#     "SQL is used to manage databasees",
#     "HTML is used to create web pages",
#     "Tenserflow is used for deep learning"
# ]


documents = [
    # Original sentences
    "Python is used for machine learning",
    "Java is used for enterprise applications",
    "SQL is used to manage databases",
    "HTML is used to create web pages",
    "TensorFlow is used for deep learning",

    # 40 Python, Machine Learning, and Software Engineering sentences
    "Python is a popular programming language for data science",
    "Python supports object oriented programming",
    "Python is widely used for automation",
    "Python provides libraries for data analysis",
    "Python is used to develop web applications",
    "Python supports functions and modules",
    "Python is useful for scripting and task automation",
    "Python provides NumPy for numerical computing",
    "Pandas is used for data manipulation and analysis",
    "Matplotlib is used to visualize data",
    "Scikit-learn provides tools for machine learning",
    "Machine learning enables computers to learn from data",
    "Supervised learning uses labeled training data",
    "Unsupervised learning discovers patterns in data",
    "Linear regression predicts continuous numerical values",
    "Logistic regression is used for classification tasks",
    "Decision trees make predictions using decision rules",
    "Random forests combine multiple decision trees",
    "K nearest neighbors classifies data based on nearby examples",
    "Support vector machines are used for classification and regression",
    "Neural networks are inspired by biological neurons",
    "Deep learning uses neural networks with multiple layers",
    "Convolutional neural networks are useful for image recognition",
    "Recurrent neural networks process sequential data",
    "Natural language processing helps computers understand human language",
    "Computer vision enables machines to analyze images",
    "Feature engineering improves machine learning model performance",
    "Data preprocessing prepares raw data for machine learning",
    "Train test split evaluates machine learning models",
    "Standardization scales features to a common distribution",
    "Model accuracy measures the proportion of correct predictions",
    "Overfitting occurs when a model memorizes training data",
    "Cross validation helps evaluate model generalization",
    "Gradient descent optimizes model parameters",
    "PyTorch is a framework for deep learning",
    "Transformers are widely used in natural language processing",
    "Git is used for version control",
    "Django is a Python framework for web development",
    "Pytest is used to test Python applications",

    # 5 sentences outside Software Engineering
    "The Earth revolves around the Sun",
    "Plants use sunlight to produce their food",
    "Water boils at approximately 100 degrees Celsius at standard atmospheric pressure",
    "Regular exercise supports physical health",
    "The Taj Mahal is a famous historical monument in India"
]

#generate document embedding
document_embedding = model.encode(documents,convert_to_tensor = True)

#Create ChromaDB Client 
client = chromadb.PersistentClient(path="./marvelousDB")

# create collection
collection = client.get_or_create_collection(
    name = "marvellous_knowledge",
    configuration = {"hnsw":{"space":"cosine"}}
)#hnsw = "Hirarchical Navigation Small Word"

#Store Documents and Embeddings
# collection.upsert(
#     ids = ["doc1","doc2","doc3","doc4","doc5"],
#     documents = documents,
#     embeddings = document_embedding.tolist()
# )


collection.upsert(
    ids=[f"doc{i+1}" for i in range(len(documents))],
    documents=documents,
    embeddings=document_embedding.tolist()
)
print("Total documents : ",collection.count())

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
    
    
