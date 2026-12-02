import os

from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# 1. Load documents
doc_folders = {
	"current_resume": "./documents/current_resumes",
	"experience": "./documents/experience_documents",
	"ideal_resume": "./documents/ideal_resumes"
}

documents = []

for cat, fol in doc_folders.items():
	for filename in os.listdir(fol):
		if filename.endswith(".pdf"):
			loader = PyPDFLoader(
				os.path.join(fol, filename)
			)

			docs = loader.load()

			# Add category metadata
			for doc in docs:
				doc.metadata["category"] = cat

			documents.extend(docs)

# 2. Split documents
splitter = RecursiveCharacterTextSplitter(
	chunk_size=1000,
	chunk_overlap=200
)

chunks = splitter.split_documents(documents)

# 3. Create embeddings
embeddings = OpenAIEmbeddings(
	model="text-embedding-3-small"
)

# 4. Store in ChromaDB
vector_store = Chroma.from_documents(
	documents=chunks,
	embedding=embeddings,
	persist_directory="./vectorstore"
)

print(f"Stored {len(chunks)} chunks in ChromaDB!")