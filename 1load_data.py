import os
from pymongo import MongoClient
#----changed import to use langchain_google_genai for Gemini----#
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import MongoDBAtlasVectorSearch
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_transformers.openai_functions import (
    create_metadata_tagger,
)
import key_param

#----ADDED: Set API key for Gemini from key_param----#
os.environ["GOOGLE_API_KEY"] = key_param.GOOGLE_API_KEY

# Set the MongoDB URI, DB, Collection Names
client = MongoClient(key_param.MONGODB_URI)
dbName = "book_mongodb_chunks"
collectionName = "chunked_data"
collection = client[dbName][collectionName]

loader = PyPDFLoader("./sample_files/mongodb.pdf")
pages = loader.load()

#----changed page filtering list comprehension style (minor)----#
cleaned_pages = [page for page in pages if len(page.page_content.split(" ")) > 20]

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=150)

schema = {
    "properties": {
        "title": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
        "hasCode": {"type": "boolean"},
    },
    "required": ["title", "keywords", "hasCode"],
}

#----replaced ChatOpenAI with ChatGoogleGenerativeAI for Gemini + added API key support----#
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash-lite",
    temperature=0
)

#----using Gemini-based LLM for metadata tagging----#
document_transformer = create_metadata_tagger(metadata_schema=schema, llm=llm)

docs = document_transformer.transform_documents(cleaned_pages)

split_docs = text_splitter.split_documents(docs)

#----replaced OpenAIEmbeddings with GoogleGenerativeAIEmbeddings for Gemini----#
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

#----Vector store setup with MongoDB Atlas + Gemini embeddings----#
vectorStore = MongoDBAtlasVectorSearch.from_documents(
    split_docs, embeddings, collection=collection
)
