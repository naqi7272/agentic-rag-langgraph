"""
Agentic RAG with LangGraph: Streamlit demo frontend.

Run locally:   streamlit run app.py
Needs:         GROQ_API_KEY (in .env, Streamlit secrets, or typed into the sidebar)
Optional:      LANGCHAIN_API_KEY (turns on LangSmith tracing)
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

# Chroma needs SQLite >= 3.35. Some cloud hosts ship an older one, so swap in
# pysqlite3 when it is installed. Harmless if it is not.
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

os.environ.setdefault("USER_AGENT", "agentic-rag-demo/1.0")

from typing import Annotated, Literal, Sequence, TypedDict

import re
import uuid

import bs4
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.tools.retriever import create_retriever_tool
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()


def get_secret(name: str) -> str:
    """Read a key from env vars first, then Streamlit secrets."""
    value = os.getenv(name, "")
    if not value:
        try:
            value = st.secrets.get(name, "")
        except Exception:
            value = ""
    return value


DEFAULT_URLS = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
]

SAMPLE_QUESTIONS = [
    "What is an autonomous agent?",
    "How does short-term memory differ from long-term memory in an LLM agent?",
    "What is chain-of-thought prompting?",
    "Hi, how are you?",
]

# --------------------------------------------------------------------------
# Page setup and sidebar
# --------------------------------------------------------------------------
st.set_page_config(page_title="Agentic RAG with LangGraph", page_icon="🧭", layout="wide")

with st.sidebar:
    st.header("Settings")
    groq_key = st.text_input("Groq API key", value=get_secret("GROQ_API_KEY"), type="password")
    model_name = st.text_input(
        "Groq model",
        value="openai/gpt-oss-120b",
        help="Any current tool-calling model from console.groq.com/docs/models",
    )
    urls_text = st.text_area("Knowledge base URLs (one per line)", value="\n".join(DEFAULT_URLS), height=110)
    if st.button("Rebuild knowledge base"):
        st.cache_resource.clear()
        st.rerun()

    langsmith_key = get_secret("LANGCHAIN_API_KEY")
    if langsmith_key:
        os.environ["LANGCHAIN_API_KEY"] = langsmith_key
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ.setdefault("LANGCHAIN_PROJECT", "agentic-rag-demo")
        st.caption("LangSmith tracing: on")
    else:
        st.caption("LangSmith tracing: off (no LANGCHAIN_API_KEY)")

    st.divider()
    st.subheader("About")
    st.info(
        "An agent decides whether a question needs the knowledge base. "
        "Retrieved chunks are graded for relevance. Relevant chunks go to the "
        "answer generator; irrelevant ones trigger a query rewrite."
    )

# --------------------------------------------------------------------------
# Knowledge base (built once, then cached)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading pages and building the vector store (first run only)...")
def build_retriever(urls: tuple):
    # Keep only the article title and body; skip menus, table of contents and footers.
    article_only = bs4.SoupStrainer(class_=("post-title", "post-content"))
    docs = []
    for url in urls:
        page = WebBaseLoader(url, bs_kwargs={"parse_only": article_only}).load()
        if sum(len(d.page_content.strip()) for d in page) < 500:
            page = WebBaseLoader(url).load()  # not a blog-style page: fall back to the full page
        docs.extend(page)
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=300, chunk_overlap=30)
    splits = splitter.split_documents(docs)
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    # A fresh collection name on every build, so a rebuild never adds duplicate chunks.
    store = Chroma.from_documents(
        documents=splits, embedding=embeddings, collection_name=f"agentic-rag-{uuid.uuid4().hex[:8]}"
    )
    return store.as_retriever(search_kwargs={"k": 4}), len(splits)


# --------------------------------------------------------------------------
# LangGraph agent (same nodes and edges as the notebook)
# --------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


class Grade(BaseModel):
    binary_score: Literal["yes", "no"] = Field(description="Relevance score: 'yes' or 'no'")


GRADER_PROMPT = PromptTemplate.from_template(
    "You are grading whether retrieved text can help answer a user's question.\n"
    "Retrieved text:\n{context}\n\nQuestion: {question}\n"
    "Answer 'yes' only if the text contains real explanatory content that helps answer the question. "
    "Answer 'no' if it only mentions the topic by name, or consists of page titles, menus, "
    "tables of contents, dates, or footers. Reply with only the word yes or no."
)

RAG_PROMPT = PromptTemplate.from_template(
    "You are an assistant for question-answering tasks. Use the retrieved context below "
    "to answer the question. If the context does not contain the answer, say you don't know. "
    "Keep the answer clear and concise (at most five sentences).\n\n"
    "Question: {question}\n\nContext:\n{context}\n\nAnswer:"
)

ROUTER_PROMPT = (
    "You are a research assistant with one tool, retrieve_blog_posts, which searches a knowledge base "
    "of Lilian Weng's articles on LLM-powered autonomous agents (planning, task decomposition, memory, "
    "tool use, reflection, ReAct) and on prompt engineering (zero-shot and few-shot prompting, "
    "chain-of-thought, self-consistency, instruction prompting, and related techniques). "
    "For ANY question about AI agents, LLMs, memory, planning, tool use, or prompting, you MUST call "
    "retrieve_blog_posts first and must not answer from your own knowledge. "
    "Only for greetings, small talk, or questions clearly unrelated to these topics, answer directly in "
    "one or two sentences without calling the tool."
)

FALLBACK_PROMPT = (
    "The knowledge base did not contain relevant information for this question. "
    "Answer from general knowledge in at most four sentences, with no tables, statistics or citations. "
    "Begin with exactly: 'This isn't covered in the knowledge base, so here is a general answer:'"
)

REWRITE_PROMPT = (
    "Look at the input and reason about the underlying semantic intent.\n"
    "Initial question: {question}\n"
    "Write one improved, self-contained question. Return only the question."
)


@st.cache_resource(show_spinner=False)
def build_graph(_retriever, api_key: str, model: str):
    llm = ChatGroq(model=model, api_key=api_key, temperature=0)

    retriever_tool = create_retriever_tool(
        _retriever,
        "retrieve_blog_posts",
        "Search Lilian Weng's blog posts on LLM agents and prompt engineering. "
        "Use it only for questions about those topics. Answer greetings and "
        "unrelated questions directly without this tool.",
    )
    tools = [retriever_tool]

    def ai_assistant(state: AgentState):
        messages = state["messages"]
        if len(messages) > 1:
            # Coming back from the rewriter: the knowledge base had nothing relevant,
            # so give a short, clearly labelled general answer.
            response = llm.invoke([SystemMessage(content=FALLBACK_PROMPT), HumanMessage(content=messages[-1].content)])
        else:
            response = llm.bind_tools(tools).invoke([SystemMessage(content=ROUTER_PROMPT), *messages])
        return {"messages": [response]}

    def grade_documents(state: AgentState) -> Literal["generator", "rewriter"]:
        messages = state["messages"]
        question = messages[0].content
        docs = messages[-1].content
        inputs = {"question": question, "context": docs}
        try:
            score = (GRADER_PROMPT | llm.with_structured_output(Grade)).invoke(inputs).binary_score
        except Exception:
            # Some models occasionally emit a malformed structured-output call.
            # Fall back to a plain one-word reply.
            reply = (GRADER_PROMPT | llm).invoke(inputs).content.lower()
            words = re.findall(r"\b(yes|no)\b", reply)
            score = words[0] if words else "no"
        return "generator" if score == "yes" else "rewriter"

    def generate(state: AgentState):
        messages = state["messages"]
        response = (RAG_PROMPT | llm).invoke(
            {"question": messages[0].content, "context": messages[-1].content}
        )
        return {"messages": [response]}

    def rewrite(state: AgentState):
        question = state["messages"][0].content
        response = llm.invoke([HumanMessage(content=REWRITE_PROMPT.format(question=question))])
        return {"messages": [response]}

    workflow = StateGraph(AgentState)
    workflow.add_node("My_AI_Assistant", ai_assistant)
    workflow.add_node("Vector_Retriever", ToolNode(tools))
    workflow.add_node("Query_Rewriter", rewrite)
    workflow.add_node("Output_Generator", generate)

    workflow.add_edge(START, "My_AI_Assistant")
    workflow.add_conditional_edges(
        "My_AI_Assistant", tools_condition, {"tools": "Vector_Retriever", END: END}
    )
    workflow.add_conditional_edges(
        "Vector_Retriever", grade_documents, {"generator": "Output_Generator", "rewriter": "Query_Rewriter"}
    )
    workflow.add_edge("Output_Generator", END)
    workflow.add_edge("Query_Rewriter", "My_AI_Assistant")
    return workflow.compile()


GRAPH_DOT = """
digraph G {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef2ff", fontname="Helvetica"];
  start [label="START", shape=circle, fillcolor="#d1fae5"];
  end [label="END", shape=doublecircle, fillcolor="#fee2e2"];
  A [label="My_AI_Assistant\\n(decide: tool or direct)"];
  R [label="Vector_Retriever\\n(Chroma search)"];
  G [label="Output_Generator\\n(RAG answer)"];
  W [label="Query_Rewriter"];
  start -> A;
  A -> R [label="needs docs"];
  A -> end [label="direct answer"];
  R -> G [label="graded relevant"];
  R -> W [label="graded not relevant"];
  W -> A;
  G -> end;
}
"""

# --------------------------------------------------------------------------
# Run one query and capture a step-by-step trace for the UI
# --------------------------------------------------------------------------
def run_agent(graph, question: str):
    steps, answer = [], ""
    prev_node = None
    for update in graph.stream({"messages": [HumanMessage(content=question)]}, stream_mode="updates"):
        for node, output in update.items():
            msg = output["messages"][-1]
            if prev_node == "Vector_Retriever":
                verdict = "relevant ✅" if node == "Output_Generator" else "not relevant ❌, rewriting"
                steps.append(("Relevance grader", f"Retrieved chunks judged {verdict}"))

            if node == "My_AI_Assistant":
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    q = msg.tool_calls[0]["args"].get("query", "")
                    steps.append((node, f"Decided to search the knowledge base for: *{q}*"))
                else:
                    steps.append((node, "Answered directly, no retrieval needed"))
                    answer = msg.content
            elif node == "Vector_Retriever" and isinstance(msg, ToolMessage):
                steps.append((node, "Retrieved chunks:\n\n" + msg.content[:1500] + ("..." if len(msg.content) > 1500 else "")))
            elif node == "Query_Rewriter":
                steps.append((node, f"Rewrote the question to: *{msg.content}*"))
            elif node == "Output_Generator":
                steps.append((node, "Generated the answer from the retrieved context"))
                answer = msg.content
            prev_node = node
    return answer, steps


def show_steps(steps):
    with st.expander(f"Agent trace ({len(steps)} step{'' if len(steps) == 1 else 's'})"):
        for i, (node, detail) in enumerate(steps, 1):
            st.markdown(f"**{i}. {node}**")
            st.markdown(detail)


# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------
st.title("🧭 Agentic RAG with LangGraph")
st.caption("A retrieval agent that decides when to search, grades what it finds, and rewrites weak queries.")

chat_tab, graph_tab = st.tabs(["Chat", "How it works"])

with graph_tab:
    st.graphviz_chart(GRAPH_DOT)
    st.markdown(
        "- **My_AI_Assistant**: an LLM with the retriever bound as a tool; it chooses to call it or answer directly.\n"
        "- **Vector_Retriever**: searches a Chroma vector store built from the blog posts.\n"
        "- **Relevance grader**: an LLM with structured output returns yes or no for the retrieved chunks.\n"
        "- **Output_Generator**: answers from the retrieved context.\n"
        "- **Query_Rewriter**: reformulates the question when retrieval misses, then loops back."
    )

with chat_tab:
    if not groq_key:
        st.warning("Add a Groq API key in the sidebar to start.")
        st.stop()

    urls = tuple(u.strip() for u in urls_text.splitlines() if u.strip())
    try:
        retriever, n_chunks = build_retriever(urls)
    except Exception as e:
        st.error(f"Could not build the knowledge base: {e}")
        st.stop()
    graph = build_graph(retriever, groq_key, model_name)
    st.caption(f"Knowledge base: {len(urls)} pages, {n_chunks} chunks")

    if "history" not in st.session_state:
        st.session_state.history = []

    cols = st.columns(len(SAMPLE_QUESTIONS))
    clicked = None
    for col, q in zip(cols, SAMPLE_QUESTIONS):
        if col.button(q, width="stretch"):
            clicked = q

    chat_box = st.container()  # keeps all messages above the input box
    for turn in st.session_state.history:
        with chat_box.chat_message("user"):
            st.markdown(turn["question"])
        with chat_box.chat_message("assistant"):
            st.markdown(turn["answer"])
            show_steps(turn["steps"])

    question = st.chat_input("Ask about LLM agents or prompt engineering...") or clicked
    if question:
        with chat_box.chat_message("user"):
            st.markdown(question)
        with chat_box.chat_message("assistant"):
            with st.spinner("Agent is thinking..."):
                try:
                    answer, steps = run_agent(graph, question)
                except Exception as e:
                    answer, steps = f"Error while running the agent: {e}", []
            st.markdown(answer or "_No answer returned._")
            show_steps(steps)
        st.session_state.history.append({"question": question, "answer": answer, "steps": steps})

    if st.session_state.history and st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()
