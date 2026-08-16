from langchain_community.document_loaders import TextLoader

data = TextLoader(r"C:\Users\riddh\Desktop\GENAI\RAG\document Loaders\test.txt")
docs =data.load()
print(docs[0])
