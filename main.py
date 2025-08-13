import os
import pickle
import time
import langchain
import streamlit as st
from langchain.chat_models import init_chat_model
from langchain.document_loaders import UnstructuredURLLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
# from langchain.chains import RetrievalQAWithSourcesChain
from langchain.chains.qa_with_sources.retrieval import RetrievalQAWithSourcesChain
from dotenv import load_dotenv
import nltk
nltk.download('averaged_perceptron_tagger_eng')

load_dotenv()


llm = init_chat_model("gemini-2.5-flash", model_provider="google_genai")
langchain.debug = True

## Streamlit code ------
st.title("Aparecium")
st.subheader("Reveal hidden information in articles")

st.sidebar.title("Paste your Article links here:")

urls =[]
for i in range (3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Read These")
FILE_PATH = "pickle-file.pkl"

main_placeholder = st.empty()

if process_url_clicked:
    # load data
    main_placeholder.text("Data Loading ....")
    loader = UnstructuredURLLoader(urls = urls)
    data = loader.load()

    # split data
    main_placeholder.text("Data Splitting ....")
    r_splitter = RecursiveCharacterTextSplitter(
    separators = ["\n\n", "\n", "."],  
    chunk_size = 1000,  
    chunk_overlap  = 200,  
    length_function = len 
    )
    main_placeholder.text("Data Chunking ....")
    chunks = r_splitter.split_documents(data)

    # vectorize chunks
    main_placeholder.text("Create embeddings ....")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorindex = FAISS.from_documents(chunks, embeddings)
    time.sleep(2)

    with open(FILE_PATH, "wb") as f:
        pickle.dump(vectorindex, f)
    main_placeholder.text("")

question = st.text_input("Question :")

if question:
    if os.path.exists(FILE_PATH):
        with open(FILE_PATH, "rb") as f:
            vectorIndex = pickle.load(f)
    
            chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=vectorIndex.as_retriever())
            result = chain({"question": question}, return_only_outputs=True)

            st.session_state["last_answer"] = result["answer"]
            st.session_state["last_sources"] = result.get("sources", "")

            # Display answer if available
            if "last_answer" in st.session_state and st.session_state["last_answer"]:
                st.header("Answer :")
                st.write(st.session_state["last_answer"])

                sources = st.session_state.get("last_sources", "")
                if sources:
                    st.subheader("Sources :")
                    sources_list = sources.split("\n")
                    for i, source in enumerate(sources_list, start=1):
                        st.write(f"{i}. {source}")


# Clear button
if st.button("Clear"):
    st.session_state["question_input"] = ""
    st.session_state["last_answer"] = ""
    st.session_state["last_sources"] = ""
    st.experimental_rerun()
