
import hashlib
from pathlib import Path

import streamlit as st



from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import split_text_into_chunks
from src.embeddings import generate_embeddings
from src.vector_store import create_vector_store
from src.rag_pipeline import answer_question


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="NOVA | AI Document Workspace",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. PERMANENT DOCUMENT STORAGE
# =====================================================

DOCUMENTS_DIR = Path(
    r"C:\Users\hande\Desktop\ai_projects\pdf-rag-chatbot\documents"
)

DOCUMENTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================
# 3. CUSTOM NOVA UI THEME
# =====================================================

st.html("""
<style>

@import url(
    'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

/* Main application background */

.stApp {
    background:
        radial-gradient(
            circle at 15% 10%,
            rgba(99, 102, 241, 0.13),
            transparent 30%
        ),
        radial-gradient(
            circle at 85% 15%,
            rgba(139, 92, 246, 0.10),
            transparent 25%
        ),
        #080B14;

    color: #E8ECF8;
    font-family: 'Inter', sans-serif;
}


/* Main content */

.block-container {
    max-width: 1150px;
    padding-top: 2.2rem;
    padding-bottom: 5rem;
}


/* Sidebar */

section[data-testid="stSidebar"] {
    background: #0D1220;
    border-right: 1px solid rgba(255,255,255,0.07);
}

section[data-testid="stSidebar"] * {
    color: #E8ECF8;
}


/* Headings */

h1, h2, h3 {
    color: #F4F6FF !important;
    letter-spacing: -0.5px;
}


/* Buttons */

.stButton > button {
    background: linear-gradient(
        135deg,
        #6366F1,
        #8B5CF6
    );

    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.65rem 1.2rem;
    font-weight: 600;

    transition: all 0.2s ease;
}

.stButton > button:hover {
    border: none;
    transform: translateY(-2px);

    box-shadow:
        0 8px 25px rgba(99,102,241,0.30);
}


/* PDF uploader */

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.035);
    border: 1px dashed rgba(139,92,246,0.55);
    border-radius: 16px;
    padding: 12px;
}


/* Chat input */

[data-testid="stChatInput"] {
    background: #111827;
    border: 1px solid rgba(139,92,246,0.35);
    border-radius: 18px;
}


/* Chat messages */

[data-testid="stChatMessage"] {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 18px;
    padding: 1rem;
    margin-bottom: 0.8rem;
}


/* Metrics */

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 16px;
}


/* Dividers */

hr {
    border-color: rgba(255,255,255,0.08);
}


/* Alerts */

[data-testid="stAlert"] {
    border-radius: 14px;
}


/* Hide default Streamlit branding */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}


/* =========================================
   NOVA - Readable text and dark chat theme
========================================= */

/* Main application text */
.stApp,
.stApp p,
.stApp li,
.stApp label,
.stApp [data-testid="stMarkdownContainer"] {
    color: #E8ECF8 !important;
}

/* Chat message cards */
[data-testid="stChatMessage"] {
    background: rgba(255, 255, 255, 0.045) !important;
    border: 1px solid rgba(255, 255, 255, 0.09) !important;
    border-radius: 18px !important;
}

/* Chat message content */
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3,
[data-testid="stChatMessage"] strong,
[data-testid="stChatMessage"] span {
    color: #E8ECF8 !important;
}

/* Chat input area */
[data-testid="stChatInput"] {
    background: #111827 !important;
    border: 1px solid rgba(139, 92, 246, 0.45) !important;
    border-radius: 18px !important;
}

/* Actual input text and caret */
[data-testid="stChatInput"] textarea {
    background: #111827 !important;
    color: #F4F6FF !important;
    -webkit-text-fill-color: #F4F6FF !important;
    caret-color: #A5B4FC !important;
}

/* Placeholder */
[data-testid="stChatInput"] textarea::placeholder {
    color: #929CB8 !important;
    -webkit-text-fill-color: #929CB8 !important;
    opacity: 1 !important;
}

/* PDF uploader: dark text on its light upload panel */
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section * {
    color: #253047 !important;
}

/* Uploaded PDF filename */
[data-testid="stFileUploaderFileName"] {
    color: #253047 !important;
}

/* Sidebar captions and labels */
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #A5B0CA !important;
}

/* Links */
.stApp a {
    color: #A5B4FC !important;
}

</style>
""")


# =====================================================
# 4. SESSION STATE
# =====================================================

if "document_hash" not in st.session_state:
    st.session_state.document_hash = None

if "index" not in st.session_state:
    st.session_state.index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_name" not in st.session_state:
    st.session_state.document_name = None


# =====================================================
# 5. NOVA BRAND HEADER
# =====================================================

st.html("""
<div style="
    display:flex;
    align-items:center;
    gap:14px;
    margin-bottom:8px;
">

    <div style="
        width:48px;
        height:48px;
        border-radius:15px;
        background:linear-gradient(
            135deg,
            #6366F1,
            #A855F7
        );
        display:flex;
        align-items:center;
        justify-content:center;
        font-size:25px;
        box-shadow:
            0 8px 30px rgba(99,102,241,0.3);
    ">
        ✦
    </div>

    <div>
        <div style="
            font-size:30px;
            font-weight:800;
            letter-spacing:-1px;
            color:#F4F6FF;
        ">
            NOVA
        </div>

        <div style="
            font-size:12px;
            letter-spacing:2px;
            color:#929CB8;
            text-transform:uppercase;
        ">
            Intelligent Document Workspace
        </div>
    </div>

</div>

<div style="
    color:#A5B0CA;
    font-size:15px;
    margin:18px 0 28px 0;
">
    Your documents. Your knowledge. Your private AI.
</div>
""")


# =====================================================
# 6. SIDEBAR
# =====================================================

with st.sidebar:

    st.html("""
    <div style="padding:8px 0 20px 0;">

        <div style="
            font-size:11px;
            color:#818CF8;
            letter-spacing:2px;
            font-weight:700;
        ">
            YOUR WORKSPACE
        </div>

        <div style="
            font-size:22px;
            font-weight:700;
            margin-top:5px;
        ">
            Document Library
        </div>

        <div style="
            font-size:12px;
            color:#929CB8;
            margin-top:5px;
        ">
            Upload a document to begin
        </div>

    </div>
    """)

    uploaded_file = st.file_uploader(
        "Add a PDF document",
        type=["pdf"],
        help="Your PDF is stored locally on your computer."
    )

    st.markdown("---")

    st.html("""
    <div style="
        font-size:11px;
        color:#818CF8;
        letter-spacing:1.5px;
        font-weight:700;
        margin-bottom:10px;
    ">
        SYSTEM STATUS
    </div>
    """)

    if st.session_state.index is not None:

        st.success("● AI Workspace ready")

        st.caption(
            f"Active document: "
            f"{st.session_state.document_name}"
        )

        st.caption(
            f"Knowledge chunks: "
            f"{len(st.session_state.chunks)}"
        )

    else:

        st.info("○ Waiting for a document")

    st.markdown("---")

    st.caption("POWERED BY")

    st.html("""
    <div style="
        font-size:13px;
        color:#A5B0CA;
        line-height:2;
    ">
        ◈ Python<br>
        ◈ FAISS Vector Search<br>
        ◈ Ollama Local AI<br>
        ◈ Streamlit
    </div>
    """)

    st.markdown("---")

    st.caption(
        "🔒 Your documents are processed locally."
    )


# =====================================================
# 7. PDF PROCESSING
# =====================================================

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    current_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    # Process only if a different PDF is uploaded
    if current_hash != st.session_state.document_hash:

        with st.spinner(
            "Saving and processing your PDF..."
        ):

            try:

                # Get safe filename
                original_name = Path(
                    uploaded_file.name
                ).name

                pdf_path = (
                    DOCUMENTS_DIR / original_name
                )

                # Avoid overwriting a different PDF
                if pdf_path.exists():

                    existing_hash = hashlib.sha256(
                        pdf_path.read_bytes()
                    ).hexdigest()

                    if existing_hash != current_hash:

                        pdf_path = DOCUMENTS_DIR / (
                            f"{pdf_path.stem}_"
                            f"{current_hash[:8]}"
                            f"{pdf_path.suffix}"
                        )

                # Save PDF permanently
                pdf_path.write_bytes(
                    pdf_bytes
                )

                # Extract text
                text = extract_text_from_pdf(
                    str(pdf_path)
                )

                if not text.strip():

                    st.error(
                        "No readable text found in this PDF."
                    )

                    st.stop()

                # Create chunks
                chunks = split_text_into_chunks(
                    text
                )

                if not chunks:

                    st.error(
                        "No text chunks were generated."
                    )

                    st.stop()

                # Generate embeddings
                embeddings = generate_embeddings(
                    chunks
                )

                # Create FAISS index
                index = create_vector_store(
                    embeddings
                )

                # Save in session
                st.session_state.index = index

                st.session_state.chunks = chunks

                st.session_state.document_hash = (
                    current_hash
                )

                st.session_state.document_name = (
                    pdf_path.name
                )

                # Clear previous chat
                st.session_state.messages = []

                st.success(
                    "PDF saved and processed successfully!"
                )

                st.toast(
                    "Document added to NOVA",
                    icon="📄"
                )

            except Exception as error:

                st.error(
                    f"PDF processing failed: {error}"
                )

                st.stop()


# =====================================================
# 8. DOCUMENT INFORMATION
# =====================================================

if st.session_state.document_name:

    st.html("""
    <div style="
        background:rgba(255,255,255,0.035);
        border:1px solid rgba(255,255,255,0.07);
        border-radius:16px;
        padding:16px 20px;
        margin-bottom:24px;
    ">
        <div style="
            font-size:11px;
            color:#818CF8;
            letter-spacing:1.5px;
            font-weight:700;
        ">
            ACTIVE DOCUMENT
        </div>
    </div>
    """)

    st.markdown(
        f"📄 **{st.session_state.document_name}**"
    )

    st.caption(
        f"Stored locally in: {DOCUMENTS_DIR}"
    )


# =====================================================
# 9. WELCOME PANEL
# =====================================================

if st.session_state.index is not None:

    st.html("""
    <div style="
        padding:28px;
        border-radius:24px;
        background:linear-gradient(
            135deg,
            rgba(99,102,241,0.13),
            rgba(139,92,246,0.06)
        );
        border:1px solid rgba(139,92,246,0.20);
        margin-bottom:24px;
    ">

        <div style="
            font-size:12px;
            color:#A5B4FC;
            letter-spacing:2px;
            font-weight:700;
        ">
            CONVERSATION SPACE
        </div>

        <div style="
            font-size:25px;
            font-weight:750;
            color:#F4F6FF;
            margin-top:10px;
        ">
            Ask your document anything.
        </div>

        <div style="
            color:#A5B0CA;
            font-size:14px;
            margin-top:8px;
            line-height:1.7;
        ">
            NOVA searches your PDF, understands the relevant
            context, and answers using your document.
        </div>

    </div>
    """)


# =====================================================
# 10. SUGGESTED QUESTIONS
# =====================================================

suggested_question = None

if st.session_state.index is not None:

    st.html(
        "<div style='color:#929CB8;font-size:13px;"
        "margin-bottom:10px;'>TRY ASKING</div>"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        if st.button(
            "✦ Summarize PDF",
            use_container_width=True
        ):

            suggested_question = (
                "Summarize this PDF in simple terms."
            )

    with col2:

        if st.button(
            "⌕ Find key points",
            use_container_width=True
        ):

            suggested_question = (
                "What are the key points in this PDF?"
            )

    with col3:

        if st.button(
            "▤ Explain topic",
            use_container_width=True
        ):

            suggested_question = (
                "Explain the main topic of this PDF."
            )


# =====================================================
# 11. CHAT HISTORY
# =====================================================

if st.session_state.index is not None:

    st.html("<div style='margin-top:25px;'></div>")

    for message in st.session_state.messages:

        if message["role"] == "assistant":

            avatar = "✨"

        else:

            avatar = "👤"

        with st.chat_message(
            message["role"],
            avatar=avatar
        ):

            st.markdown(
                message["content"]
            )


# =====================================================
# 12. CHAT INPUT
# =====================================================

if st.session_state.index is not None:

    chat_question = st.chat_input(
        "Message NOVA about your document..."
    )

    question = (
        chat_question or suggested_question
    )

    if question:

        # Save user message
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        # Display user message
        with st.chat_message(
            "user",
            avatar="👤"
        ):

            st.markdown(question)

        # Generate answer
        with st.chat_message(
            "assistant",
            avatar="✨"
        ):

            with st.spinner(
                "Searching your document..."
            ):

                try:

                    answer = answer_question(
                        index=st.session_state.index,
                        chunks=st.session_state.chunks,
                        question=question
                    )

                    st.markdown(answer)

                    # Save assistant response
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as error:

                    st.error(
                        f"Answer generation failed: {error}"
                    )


# =====================================================
# 13. EMPTY STATE
# =====================================================

else:

    st.html("""
    <div style="
        text-align:center;
        padding:70px 20px;
        background:rgba(255,255,255,0.025);
        border:1px solid rgba(255,255,255,0.06);
        border-radius:24px;
        margin-top:20px;
    ">

        <div style="font-size:50px;">
            ✦
        </div>

        <div style="
            font-size:24px;
            font-weight:700;
            color:#F4F6FF;
            margin-top:15px;
        ">
            Your knowledge starts here.
        </div>

        <div style="
            font-size:14px;
            color:#929CB8;
            margin-top:10px;
            line-height:1.8;
        ">
            Upload a PDF from the sidebar.<br>
            NOVA will turn it into a searchable AI workspace.
        </div>

    </div>
    """)


# =====================================================
# 14. FOOTER
# =====================================================

st.html("""
<div style="
    text-align:center;
    color:#68738F;
    font-size:12px;
    padding:35px 0 10px 0;
">
    NOVA · Intelligent Document Workspace
    <br>
    Built with Python, FAISS, Ollama and Streamlit
</div>
""")
