import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
from transformers import pipeline

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(page_title="PDF Research Agent", layout="wide")
st.title("PDF Research Agent")
st.caption("Document-grounded • Mode-controlled • Stable research assistant")

# =====================================================
# SESSION STATE
# =====================================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# =====================================================
# LOAD MODELS (ONCE)
# =====================================================
@st.cache_resource
def load_models():
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    generator = pipeline(
        "text2text-generation",
        model="google/flan-t5-large",
        max_length=800,
        min_length=220,          # 🔒 prevents short “detailed” answers
        do_sample=False,
        repetition_penalty=1.15  # 🔒 prevents looping / copy-paste
    )
    return embedder, generator

embedder, generator = load_models()

# =====================================================
# UTILS
# =====================================================
def extract_text_from_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        t = page.extract_text()
        if t:
            text += t + " "
    return text


def chunk_text(text, chunk_size=400, overlap=80):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def limit_context(text, max_chars=2000):
    return text[:max_chars] if len(text) > max_chars else text


# =====================================================
# FILE UPLOAD
# =====================================================
uploaded_file = st.file_uploader("Upload a research paper (PDF)", type=["pdf"])

if uploaded_file:
    with st.spinner("Reading PDF..."):
        full_text = extract_text_from_pdf(uploaded_file)

    if not full_text.strip():
        st.error("PDF contains no readable text.")
        st.stop()

    chunks = chunk_text(full_text)
    st.success(f"PDF loaded. {len(chunks)} text chunks created.")

    # =================================================
    # EMBEDDINGS + INDEX
    # =================================================
    with st.spinner("Indexing document..."):
        embeddings = embedder.encode(chunks, convert_to_numpy=True)
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)

    # =================================================
    # QUESTION CONTROLS
    # =================================================
    st.subheader("Ask a question from the paper")

    mode = st.selectbox(
        "Answer mode",
        ["Quick summary", "Detailed explanation", "Section-wise breakdown"]
    )

    question = st.text_input(
        "Your question",
        placeholder="Explain why healthcare systems are important according to the paper"
    )

    if question:
        # =================================================
        # RETRIEVAL
        # =================================================
        with st.spinner("Retrieving relevant sections..."):
            q_emb = embedder.encode([question], convert_to_numpy=True)
            _, indices = index.search(q_emb, k=5)

        retrieved_chunks = [chunks[i] for i in indices[0]]
        raw_context = "\n\n".join(retrieved_chunks)
        context = limit_context(raw_context)

        # =================================================
        # MODE-CONTROLLED INSTRUCTIONS (FIXED)
        # =================================================
        if mode == "Quick summary":
            instruction = """
            Write a concise summary in 100–120 words.
            Focus only on the main purpose and core idea of the paper.
            Do NOT elaborate or repeat ideas.
            """

        elif mode == "Detailed explanation":
            instruction = """
            Write a detailed academic explanation of 300–400 words.

            You MUST:
            - Anchor every paragraph to the document
            - Expand each idea with explanation
            - Use multiple paragraphs
            - Avoid repetition
            - Do NOT stop early even if the idea seems obvious
            """

        else:  # Section-wise breakdown
            instruction = """
            Explain the paper section by section using headings.
            Use headings such as:
            Introduction, Key Themes, Applications, Challenges, Conclusion.
            Expand each section clearly.
            """

        # =================================================
        # GENERATION
        # =================================================
        with st.spinner("Generating the answer"):
            prompt = f"""
You are a disciplined academic research assistant.

You must answer ONLY using the document context.
You are not allowed to use external knowledge.

{instruction}

Context:
{context}

Question:
{question}

Answer:
"""
            answer = generator(prompt)[0]["generated_text"]

        # =================================================
        # CHAT MEMORY
        # =================================================
        st.session_state.chat_history.append({
            "question": question,
            "answer": answer,
            "mode": mode
        })

        # =================================================
        # OUTPUT
        # =================================================
        st.subheader("Answer")
        st.write(answer)

        with st.expander("Show source text used"):
            for i, chunk in enumerate(retrieved_chunks, 1):
                st.markdown(f"**Source {i}:**")
                st.write(chunk)

# =====================================================
# CONVERSATION HISTORY
# =====================================================
if st.session_state.chat_history:
    st.divider()
    st.subheader("Conversation history")

    for turn in reversed(st.session_state.chat_history):
        st.markdown(f"**Q ({turn['mode']}):** {turn['question']}")
        st.markdown(f"**A:** {turn['answer']}")
