import os
from langchain_mongodb import MongoDBAtlasVectorSearch
#----changed imports to Gemini-compatible classes----#
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import key_param

# Set path to the service account JSON key located in the same folder as this script
current_dir = os.path.dirname(os.path.abspath(__file__))
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.join(current_dir, "rag-with-mongodb-b6718bd2b1f3.json")  # <-- Put your JSON filename here

dbName = "book_mongodb_chunks"
collectionName = "chunked_data"
index = "vector_index"

#----use Gemini embeddings model instead of OpenAI embeddings----#
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vectorStore = MongoDBAtlasVectorSearch.from_connection_string(
    key_param.MONGODB_URI,
    dbName + "." + collectionName,
    embeddings,
    index_name=index,
)

def query_data(query):
    retriever = vectorStore.as_retriever(
        search_type="similarity_score_threshold",  # supports threshold filtering for Gemini
        search_kwargs={
            "k": 3,
            "score_threshold": 0.01,  # example threshold to filter results
            # optionally add pre_filter: {"hasCode": {"$eq": False}} if needed
        },
    )

    results = retriever.invoke(query)
    print(results)
    
    # Return string representation of results for saving
    return str(results)

output = query_data("When did MongoDB begin supporting multi-document transactions?")

with open("output.txt", "w") as f:
    f.write(output)
 