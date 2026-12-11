import sys, os
sys.dont_write_bytecode = True

import time
from dotenv import load_dotenv

import pandas as pd
import streamlit as st
import openai
from streamlit_modal import Modal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.faiss import DistanceStrategy
from langchain_community.embeddings import HuggingFaceEmbeddings

from llm_agent import ChatBot
from ingest_data import ingest
from retriever import SelfQueryRetriever
import chatbot_verbosity as chatbot_verbosity

load_dotenv()

DATA_PATH = os.getenv("DATA_PATH")
FAISS_PATH = os.getenv("FAISS_PATH")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

print(DATA_PATH)
print(FAISS_PATH)

welcome_message = """
  #### Introduction 🚀

  The system is a RAG pipeline designed to assist hiring managers in searching for the most suitable candidates out of thousands of resumes more effectively. ⚡

  The idea is to use a similarity retriever to identify the most suitable applicants with job descriptions.
  This data is then augmented into an LLM generator for downstream tasks such as analysis, summarization, and decision-making. 

  #### Getting started 🛠️

  1. To set up, please add your OpenAI's API key. 🔑 
  2. Type in a job description query. 💬

  Hint: The knowledge base of the LLM has been loaded with a pre-existing vectorstore of [resumes](https://github.com/Hungreeee/Resume-Screening-RAG-Pipeline/blob/main/data/main-data/synthetic-resumes.csv) to be used right away. 
  In addition, you may also find example job descriptions to test [here](https://github.com/Hungreeee/Resume-Screening-RAG-Pipeline/blob/main/data/supplementary-data/job_title_des.csv).

  Please make sure to check the sidebar for more useful information. 💡
"""

info_message = """
  # Information

  ### 1. What if I want to use my own resumes?

  If you want to load in your own resumes file, simply use the uploading button above. 
  Please make sure to have the following column names: `Resume` and `ID`. 

  Keep in mind that the indexing process can take **quite some time** to complete. ⌛

  ### 2. What if I want to set my own parameters?

  You can change the RAG mode and the GPT's model type using the sidebar options above. 

  About the other parameters such as the generator's *temperature* or retriever's *top-K*, I don't want to allow modifying them for the time being to avoid certain problems. 
  FYI, the temperature is currently set at `0.1` and the top-K is set at `5`.  

  ### 3. Is my uploaded data safe? 

  Your data is not being stored anyhow by the program. Everything is recorded in a Streamlit session state and will be removed once you refresh the app. 

  However, it must be mentioned that the **uploaded data will be processed directly by OpenAI's GPT**, which I do not have control over. 
  As such, it is highly recommended to use the default synthetic resumes provided by the program. 

  ### 4. How does the chatbot work? 

  The Chatbot works a bit differently to the original structure proposed in the paper so that it is more usable in practical use cases.

  For example, the system classifies the intent of every single user prompt to know whether it is appropriate to toggle RAG retrieval on/off. 
  The system also records the chat history and chooses to use it in certain cases, allowing users to ask follow-up questions or tasks on the retrieved resumes.
"""

about_message = """
  # About

  This small program is a prototype designed out of pure interest as additional work for the author's Bachelor's thesis project. 
  The aim of the project is to propose and prove the effectiveness of RAG-based models in resume screening, thus inspiring more research into this field.

  The program is very much a work in progress. I really appreciate any contribution or feedback on [GitHub](https://github.com/Hungreeee/Resume-Screening-RAG-Pipeline).

  If you are interested, please don't hesitate to give me a star. ⭐
"""


st.set_page_config(
  page_title="Resume Screening Assistant",
  page_icon="📄",
  layout="wide",
  initial_sidebar_state="expanded",
)

st.markdown(
  """
  <style>
    .block-container {
      padding-top: 1.5rem;
      padding-bottom: 2rem;
      max-width: 1100px;
    }
    .hero-banner {
      background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f766e 100%);
      color: #f8fafc;
      padding: 1.5rem 1.75rem;
      border-radius: 14px;
      margin-bottom: 1rem;
      border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-banner h1 {
      margin: 0;
      font-size: 1.75rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .hero-banner p {
      margin: 0.4rem 0 0 0;
      color: #cbd5e1;
      font-size: 0.95rem;
    }
    .status-card {
      background: rgba(148, 163, 184, 0.08);
      border: 1px solid rgba(148, 163, 184, 0.2);
      border-radius: 10px;
      padding: 0.65rem 0.9rem;
      margin-bottom: 0.75rem;
    }
    .status-label {
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #94a3b8;
      margin-bottom: 0.15rem;
    }
    .status-value {
      font-size: 0.95rem;
      font-weight: 600;
    }
  </style>
  <div class="hero-banner">
    <h1>📄 Resume Screening Assistant</h1>
    <p>AI-powered candidate search, comparison, and screening using Adaptive RAG &amp; RAG Fusion</p>
  </div>
  """,
  unsafe_allow_html=True,
)

if "chat_history" not in st.session_state:
  st.session_state.chat_history = [AIMessage(content=welcome_message)]

if "df" not in st.session_state:
  st.session_state.df = pd.read_csv(DATA_PATH)

if "embedding_model" not in st.session_state:
  st.session_state.embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"})

if "rag_pipeline" not in st.session_state:
  vectordb = FAISS.load_local(FAISS_PATH, st.session_state.embedding_model, distance_strategy=DistanceStrategy.COSINE, allow_dangerous_deserialization=True)
  st.session_state.rag_pipeline = SelfQueryRetriever(vectordb, st.session_state.df)

if "resume_list" not in st.session_state:
  st.session_state.resume_list = []



def upload_file():
  modal = Modal(key="Demo Key", title="File Error", max_width=500)
  if st.session_state.uploaded_file != None:
    try:  
      df_load = pd.read_csv(st.session_state.uploaded_file)
    except Exception as error:
      with modal.container():
        st.markdown("The uploaded file returns the following error message. Please check your csv file again.")
        st.error(error)
    else:
      if "Resume" not in df_load.columns or "ID" not in df_load.columns:
        with modal.container():
          st.error("Please include the following columns in your data: \"Resume\", \"ID\".")
      else:
        with st.toast('Indexing the uploaded data. This may take a while...'):
          st.session_state.df = df_load
          vectordb = ingest(st.session_state.df, "Resume", st.session_state.embedding_model)
          st.session_state.rag_pipeline = SelfQueryRetriever(vectordb, st.session_state.df)
  else:
    st.session_state.df = pd.read_csv(DATA_PATH)
    vectordb = FAISS.load_local(FAISS_PATH, st.session_state.embedding_model, distance_strategy=DistanceStrategy.COSINE, allow_dangerous_deserialization=True)
    st.session_state.rag_pipeline = SelfQueryRetriever(vectordb, st.session_state.df)


def check_openai_api_key(api_key: str):
  openai.api_key = api_key
  try:
    _ = openai.chat.completions.create(
      model="gpt-4o-mini",  # Use a model you have access to
      messages=[{"role": "user", "content": "Hello!"}],
      max_tokens=3
    )
    return True
  except openai.AuthenticationError as e:
    return False
  else:
    return True
  
  
def check_model_name(model_name: str, api_key: str):
  openai.api_key = api_key
  model_list = [model.id for model in openai.models.list()]
  return True if model_name in model_list else False


def clear_message():
  st.session_state.resume_list = []
  st.session_state.chat_history = [AIMessage(content=welcome_message)]



if "pending_query" not in st.session_state:
  st.session_state.pending_query = None

user_query = st.chat_input("Paste a job description, ask for candidate comparisons, or enter applicant IDs...")
if st.session_state.pending_query:
  user_query = st.session_state.pending_query
  st.session_state.pending_query = None

with st.sidebar:
  st.markdown("## ⚙️ Control Panel")

  with st.container():
    st.markdown("### 🔑 Authentication")
    st.text_input("OpenAI API Key", type="password", key="api_key", placeholder="sk-...")

  st.divider()
  st.markdown("### 🧠 Retrieval & Model")
  st.selectbox("RAG Mode", ["Generic RAG", "RAG Fusion"], index=0, key="rag_selection")
  st.text_input("GPT Model", "gpt-4o-mini", key="gpt_selection")

  st.divider()
  st.markdown("### 📂 Resume Dataset")
  st.caption(f"Currently loaded: **{len(st.session_state.df)}** resumes")
  st.file_uploader("Upload custom resumes (CSV)", type=["csv"], key="uploaded_file", on_change=upload_file)

  st.divider()
  st.button("🗑️ Clear conversation", on_click=clear_message, use_container_width=True)

  with st.expander("ℹ️ How it works & Privacy"):
    st.markdown(info_message)

  with st.expander("📌 About"):
    st.markdown(about_message)
    st.markdown("Made by [Hungreeee](https://github.com/Hungreeee)")

# Top status bar
col1, col2, col3, col4 = st.columns(4)
with col1:
  st.markdown(
    f'<div class="status-card"><div class="status-label">Resumes Loaded</div><div class="status-value">{len(st.session_state.df)}</div></div>',
    unsafe_allow_html=True,
  )
with col2:
  st.markdown(
    f'<div class="status-card"><div class="status-label">RAG Mode</div><div class="status-value">{st.session_state.rag_selection}</div></div>',
    unsafe_allow_html=True,
  )
with col3:
  st.markdown(
    f'<div class="status-card"><div class="status-label">Model</div><div class="status-value">{st.session_state.gpt_selection}</div></div>',
    unsafe_allow_html=True,
  )
with col4:
  key_status = "Connected" if st.session_state.api_key else "Key Required"
  st.markdown(
    f'<div class="status-card"><div class="status-label">API Status</div><div class="status-value">{key_status}</div></div>',
    unsafe_allow_html=True,
  )


for message in st.session_state.chat_history:
  if isinstance(message, AIMessage):
    with st.chat_message("AI"):
      st.write(message.content)
  elif isinstance(message, HumanMessage):
    with st.chat_message("Human"):
      st.write(message.content)
  else:
    with st.chat_message("AI"):
      message[0].render(*message[1:])


if not st.session_state.api_key:
  st.info("Please add your OpenAI API key to continue. Learn more about [API keys](https://platform.openai.com/api-keys).")
  st.stop()

if not check_openai_api_key(st.session_state.api_key):
  st.error("The API key is incorrect. Please set a valid OpenAI API key to continue. Learn more about [API keys](https://platform.openai.com/api-keys).")
  st.stop()

if not check_model_name(st.session_state.gpt_selection, st.session_state.api_key):
  st.error("The model you specified does not exist. Learn more about [OpenAI models](https://platform.openai.com/docs/models).")
  st.stop()


retriever = st.session_state.rag_pipeline

llm = ChatBot(
  api_key=st.session_state.api_key,
  model=st.session_state.gpt_selection,
)

if len(st.session_state.chat_history) <= 1 and not user_query:
  st.markdown("#### Quick-Start Prompts")
  q_col1, q_col2, q_col3 = st.columns(3)
  sample_prompts = [
    ("🐍 Python Backend", "Find the top candidates for a Senior Python Backend Engineer role with REST APIs and SQL experience."),
    ("🤖 ML / AI Engineer", "Screen resumes for a Machine Learning Engineer skilled in PyTorch, NLP, and LLMs."),
    ("📊 Data Analyst", "Which candidates are the best fit for a Data Analyst role with SQL, Python, and dashboarding?"),
  ]
  for col, (label, prompt) in zip([q_col1, q_col2, q_col3], sample_prompts):
    with col:
      if st.button(label, use_container_width=True):
        st.session_state.pending_query = prompt
        st.rerun()

if user_query is not None and user_query != "":
  with st.chat_message("Human"):
    st.markdown(user_query)
    st.session_state.chat_history.append(HumanMessage(content=user_query))

  with st.chat_message("AI"):
    start = time.time()
    with st.spinner("Generating answers..."):
      document_list = retriever.retrieve_docs(user_query, llm, st.session_state.rag_selection)
      query_type = retriever.meta_data["query_type"]
      st.session_state.resume_list = document_list
      stream_message = llm.generate_message_stream(user_query, document_list, [], query_type)
    end = time.time()

    response = st.write_stream(stream_message)
    
    retriever_message = chatbot_verbosity
    retriever_message.render(document_list, retriever.meta_data, end-start)

    st.session_state.chat_history.append(AIMessage(content=response))
    st.session_state.chat_history.append((retriever_message, document_list, retriever.meta_data, end-start))