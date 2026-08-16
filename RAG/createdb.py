#load, split, create embedding, store to chroma db
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_google_genai import GoogleGenerativeAIEmbeddings


load_dotenv()



data =  PyPDFLoader(r"C:\Users\riddh\Desktop\GENAI\RAG\DL.pdf")
docs=data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size= 1000,
    chunk_overlap= 200
)

chunks = splitter.split_documents(docs)

# embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
embeddings = MistralAIEmbeddings(model="mistral-embed")
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding =embeddings,
    persist_directory="./chroma_db",  # Where to save data locally, remove if not necessary
)
