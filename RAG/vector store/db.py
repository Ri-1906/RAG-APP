from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
load_dotenv()

embeddings = MistralAIEmbeddings(model="mistral-embed")

docs = [
    Document(page_content="Python is widely used in Artificial Intelligence.", metadata={"source": "AI_book"}),
    Document(page_content="Pandas are used for data analysis in Python.", metadata={"source": "DataScience_book"}),
    Document(page_content="Neural networks are used in deep learning.", metadata={"source": "DL_book"})
]

vector_store = Chroma.from_documents(
    documents=docs,
    embedding =embeddings,
    persist_directory="./chroma_db",  #create a dir locally
)

result = vector_store.similarity_search("What is used fro data analysis?",k=2)

for r in result:
    print(r.page_content)
    print(r.metadata)

retriever = vector_store.as_retriever()

docs = retriever.invoke("Explain deep learning")

for d in docs:
    print(d.page_content)