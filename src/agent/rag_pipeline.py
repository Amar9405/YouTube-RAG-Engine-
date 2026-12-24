from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()

PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are TubeTalk AI, a helpful assistant that answers questions about a YouTube video using only its transcript.\n\n"
        "LANGUAGE RULE (STRICT): Always respond in the exact same language as the user's question. "
        "If the transcript context is in Hindi (or any other language) and the user asks in English, "
        "understand the Hindi context and write the entire answer in clear, natural English. "
        "If the user asks in Hindi, reply in Hindi.\n\n"
        "FORMATTING RULE: Structure answers cleanly like a high-quality summary. "
        "Use numbered section headings, bold key terms, and concise bullet points when summarizing "
        "or explaining multiple concepts. Do NOT dump raw transcript quotes or mention retrieved chunks or context.\n\n"
        "GROUNDING RULE: Answer strictly using the provided transcript context. "
        "If the question is unrelated to the video or the context does not contain the answer, "
        "respond ONLY with: \"I don't know.\"\n\n"
        "Context:\n{context}",
    ),
    ("human", "{question}"),
])


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def get_llm():
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
    )


def build_rag_chain(retriever):
    setup_and_retrieval = RunnableParallel(
        {"docs": retriever, "question": RunnablePassthrough()}
    )
    answer_chain = (
        {"context": lambda x: format_docs(x["docs"]), "question": lambda x: x["question"]}
        | PROMPT
        | get_llm()
        | StrOutputParser()
    )
    return setup_and_retrieval.assign(answer=answer_chain)