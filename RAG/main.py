from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
# from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
load_dotenv()

embeddings = MistralAIEmbeddings(model="mistral-embed")

vectortstore = Chroma(
    persist_directory="chroma_db",
    embedding = embeddings
)

retriever = vectortstore.as_retriever(
    search_type="mmr",
    search_kwargs = {
        "k" : 4,
        "fetch_k" : 10,
        "lambda_mult" : 0.5
    }
)

model = ChatMistralAI(model="mistral-small-2506")

#prompt template
prompt= ChatPromptTemplate.from_messages([
    ("system", 
     '''You are a helpful assistant
     USE ONLY the provided context to answer the question.messages=
     If the answer is not present in the context,
     say:"I could not find answer in the document."messages'''),
    ("human", 
     '''Context: {context}
     Question:{question}''')
])


# model = ChatGoogleGenerativeAI(
#     model="gemini-3.6-flash")

print("Rag system created ")

print("press 0 to exit ")

while True:
    query = input("You : ")
    if query == "0":
        break 
    
    docs = retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )
    
    final_prompt = prompt.invoke({
        "context" :context,
        "question": query
    })
    
    response = model.invoke(final_prompt)

    print(f"\n AI: {response.content}")