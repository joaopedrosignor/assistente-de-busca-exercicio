from langchain_community.llms import Ollama
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# We specify the model we pulled in Step 1
llm = Ollama(model="llama3:8b")

# This tool will run a web search
search = DuckDuckGoSearchRun()

# teste
# print(search.run("quem é o presidente do brasil"))

# This is the prompt template, our instruction manual for the LLM
prompt = ChatPromptTemplate.from_template(
    """You are a helpful AI assistant. You must answer the user's question 
    based *only* on the following search results. If the search results 
    are empty or do not contain the answer, say 'I could not find 
    any information on that.'

    Search Results:
    {context}

    Question:
    {question}
    """
)

# This is our RAG chain
def get_context(x):
    result = search.run(x["question"])
    print("\nDEBUG SEARCH: \n", result, "\n")  # Debugging line to see search results
    return result

chain = (
    RunnablePassthrough.assign(
        context=get_context
    )
    | prompt
    | llm
)

print("🤖 Hello! I'm a real-time AI assistant. What's new?")
while True:
    try:
        user_query = input("You: ")
        if user_query.lower() in ["exit", "quit"]:
            print("🤖 Goodbye!")
            break
        
        print("🤖 Thinking...")
        
        # This one line runs the whole RAG process
        response = chain.invoke({"question": user_query})
        
        print(f"🤖: {response}")

    except Exception as e:
        print(f"An error occurred: {e}")