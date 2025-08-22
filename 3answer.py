import os
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import key_param

# Set path to Google Cloud service account JSON
current_dir = os.path.dirname(os.path.abspath(__file__))
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.join(current_dir, "rag-with-mongodb-b6718bd2b1f3.json")

dbName = "book_mongodb_chunks"
collectionName = "chunked_data"
index = "vector_index"

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vectorStore = MongoDBAtlasVectorSearch.from_connection_string(
    key_param.MONGODB_URI,
    dbName + "." + collectionName,
    embeddings,
    index_name=index,
)

def query_data(query):
    try:
        retriever = vectorStore.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 3,
                "pre_filter": {"hasCode": {"$eq": False}},
                "score_threshold": 0.01,
            },
        )

        template = """
        Use the following context pieces to answer the question.
        If unknown or no relevant context, answer: 'I don't know the answer from the given information.'
        Only answer questions related to MongoDB.
        Context:
        {context}
        Question: {question}
        """

        custom_rag_prompt = PromptTemplate.from_template(template)

        retrieve = {
            "context": retriever | (lambda docs: "\n\n".join([d.page_content for d in docs]) if docs else ""),
            "question": RunnablePassthrough()
        }

        llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-lite", temperature=0)

        response_parser = StrOutputParser()

        rag_chain = (
            retrieve
            | custom_rag_prompt
            | llm
            | response_parser
        )

        answer = rag_chain.invoke(query)
        
        # Handle no context case explicitly
        if not answer.strip():
            return "I don't know the answer from the given information."
        return answer
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"An error occurred: {str(e)}"

if __name__ == "__main__":
    print(query_data("How did WW3 start"))  # Example query unrelated to context
