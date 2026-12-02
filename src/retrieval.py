from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_chroma import Chroma

load_dotenv()

# Init embeddings
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# Load existing vector store
vector_store = Chroma(
    persist_directory="vectorstore",
    embedding_function=embeddings
)

# Create retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

query = "What experience do I have of AI?"

results = retriever.invoke(query)

for doc in results:
    print("\nCategory:", doc.metadata["category"])
    print("Source:", doc.metadata["source"])
    print("Content:", doc.page_content)
