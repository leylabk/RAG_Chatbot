import os
from pathlib import Path
from urllib.request import urlretrieve

import gradio as gr

from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.chat_engine import ContextChatEngine


# --------------------------------------------------
# 1. Environment and API key
# --------------------------------------------------

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY environment variable is missing.")

llm = OpenAILike(
    model="openai/gpt-oss-120b",
    api_base="https://api.groq.com/openai/v1",
    api_key=groq_api_key,
    is_chat_model=True
)


# --------------------------------------------------
# 2. Embedding model
# --------------------------------------------------

embedding_dir = Path("/tmp/embedding_model")
embedding_dir.mkdir(parents=True, exist_ok=True)

embeddings = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    cache_folder=str(embedding_dir),
)

memory = ChatMemoryBuffer.from_defaults()

print("Models and memory initialized!")


# --------------------------------------------------
# 3. Knowledge base
# --------------------------------------------------

data_dir = Path("data")
data_dir.mkdir(parents=True, exist_ok=True)

knowledge_text = """
GERMAN CONSUMER PROTECTION LAW (VERBRAUCHERSCHUTZRECHT)

1. RIGHT OF WITHDRAWAL (WIDERRUFSRECHT - § 312g, § 355 BGB)
- Scope: Only for distance sales (online, telephone, catalogue)
  and off-premises contracts.
- Physical Store Purchases: NO statutory right to return or
  exchange items if they are not defective. Store returns are
  voluntary customer service (Kulanz).
- Period: 14 calendar days starting the day after receipt of goods.
- The consumer must explicitly declare withdrawal.
- Refunds: Purchase price and standard outward delivery costs.
- Exceptions include personalized goods, certain sealed hygiene
  goods, unsealed software/audio/video and date-bound tickets.

2. STATUTORY DEFECT WARRANTY (GEWÄHRLEISTUNG)
- Period: Generally 2 years for newly purchased consumer goods
  from a business.
- Responsible party: The seller, not the manufacturer.
- Under § 477 BGB, defects appearing within the first 12 months
  are generally presumed to have existed at delivery.
- Remedies include repair or replacement. Under applicable
  conditions, cancellation or price reduction may be possible.
- Private sellers may exclude warranty in certain circumstances.

3. GUARANTEE VS. STATUTORY WARRANTY
- Gewährleistung is a statutory right against the seller.
- Garantie is an additional voluntary contractual promise.

4. CONTRACTS AND CANCELLATION BUTTON (§ 312k BGB)
- Certain online contracts must provide a cancellation button.
- Applicable cancellation rules depend on the contract and date.
"""

text_path = data_dir / "consumer_rights_summary.txt"
text_path.write_text(knowledge_text, encoding="utf-8")

pdf_url = (
    "https://www.gesetze-im-internet.de/"
    "englisch_bgb/englisch_bgb.pdf"
)
pdf_path = data_dir / "german_civil_code_bgb.pdf"

try:
    if not pdf_path.exists():
        print("Downloading the English BGB PDF...")
        urlretrieve(pdf_url, pdf_path)
    print("BGB PDF ready.")
except Exception as error:
    print(f"PDF download failed: {error}")

documents = SimpleDirectoryReader(
    input_dir=str(data_dir),
    required_exts=[".txt", ".pdf"]
).load_data(show_progress=True)

print(f"Loaded {len(documents)} document sections.")


# --------------------------------------------------
# 4. Vector index and RAG engine
# --------------------------------------------------

text_splitter = SentenceSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

vector_index = VectorStoreIndex.from_documents(
    documents,
    transformations=[text_splitter],
    embed_model=embeddings,
    show_progress=True
)

retriever = vector_index.as_retriever(similarity_top_k=5)

prefix_messages = [
    ChatMessage(
        role=MessageRole.SYSTEM,
        content=(
            "You are a straightforward assistant specializing in "
            "German consumer rights law.\n\n"
            "Use retrieved context as your primary source. Do not invent "
            "legal provisions, deadlines, exceptions, or consumer rights.\n"
            "If the context is insufficient, clearly say what is missing. "
            "Do not guess.\n"
            "Distinguish general legal information from conclusions that "
            "depend on the user's circumstances.\n\n"
            "Format every response using only these two sections:\n\n"
            "### ⚖️ Your Rights\n"
            "Explain what the user can do and what steps to take.\n\n"
            "### 📜 The Governing Law\n"
            "List relevant BGB sections and briefly explain them.\n\n"
            "Keep answers short, direct, and actionable."
        )
    )
]

rag_bot = ContextChatEngine(
    llm=llm,
    retriever=retriever,
    memory=memory,
    prefix_messages=prefix_messages
)

print("DarkBot RAG engine initialized!")


# --------------------------------------------------
# 5. Chat callback
# --------------------------------------------------

def custom_rag_bot_callback(message, history, top_k_value):
    rag_bot._retriever._similarity_top_k = int(top_k_value)

    bot_history = []

    for item in (history or []):
        role = item.get("role")
        content = item.get("content", "")

        if isinstance(content, str):
            text_content = content
        elif isinstance(content, list):
            text_content = " ".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
            )
        else:
            text_content = str(content)

        if role == "user":
            bot_history.append(
                ChatMessage(
                    role=MessageRole.USER,
                    content=text_content
                )
            )
        elif role == "assistant":
            bot_history.append(
                ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content=text_content
                )
            )

    response = rag_bot.chat(
        message,
        chat_history=bot_history
    )

    updated_history = list(history or [])
    updated_history.append({"role": "user", "content": message})
    updated_history.append({
        "role": "assistant",
        "content": str(response)
    })

    return updated_history


# --------------------------------------------------
# 6. Download chat history
# --------------------------------------------------

def download_chat(history):
    if not history:
        return None

    chat_text = []

    for message in history:
        role = message.get("role", "Unknown").capitalize()
        content = message.get("content", "")

        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "\n".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
            )
        else:
            text = str(content) if content else ""

        if text.strip():
            chat_text.append(f"{role}:\n{text}\n")

    if not chat_text:
        return None

    file_path = Path("/tmp/chat_history.txt")
    file_path.write_text("\n".join(chat_text), encoding="utf-8")

    return str(file_path)


# --------------------------------------------------
# 7. Custom CSS
# --------------------------------------------------

custom_css = """
.gradio-container .main {
    background: transparent !important;
}

#app-header {
    text-align: center !important;
    color: #51416f !important;
    background: transparent !important;
}

#settings-panel {
    background: rgba(236, 230, 246, 0.45) !important;
    backdrop-filter: blur(5px) !important;
    border: 1px solid rgba(255,255,255,0.45) !important;
    border-radius: 14px !important;
    padding: 16px !important;
}

#chat-panel {
    background: rgba(255,255,255,0.45) !important;
    backdrop-filter: blur(5px) !important;
    border: 1px solid rgba(255,255,255,0.55) !important;
    border-radius: 14px !important;
}

#chat-panel p,
#chat-panel span,
#chat-panel div {
    font-size: 14px !important;
    line-height: 1.5 !important;
}

#question-input textarea {
    background: rgba(255,255,255,0.55) !important;
    border: 1px solid rgba(194,176,223,0.7) !important;
    border-radius: 10px !important;
}

button {
    border-radius: 10px !important;
}

button.primary {
    background-color: rgba(121,97,168,0.85) !important;
    color: white !important;
}

button.primary:hover {
    background-color: #65508f !important;
}
"""


# --------------------------------------------------
# 8. Gradio interface
# --------------------------------------------------

welcome_message = {
    "role": "assistant",
    "content": (
        "Hello! 👋 I am your RAG assistant. "
        "Ask me anything about customer rights."
    )
}

with gr.Blocks(
    title="DarkBot",
    theme=gr.themes.Soft(
        primary_hue="gray",
        secondary_hue="slate"
    ),
    css=custom_css
) as demo_custom:

    gr.Markdown("# 💬 The DarkBot", elem_id="app-header")

    with gr.Row(elem_id="main-row"):

        with gr.Column(
            scale=1,
            min_width=200,
            elem_id="settings-panel"
        ):
            gr.Markdown("### ⚙️ RAG Settings")

            top_k_slider = gr.Slider(
                minimum=1,
                maximum=5,
                step=1,
                value=2,
                label="Top K",
                info="Number of relevant text chunks"
            )

            gr.Markdown(
                """
                **How it works**

                1. Choose an example or type your question.
                2. Retrieve relevant chunks.
                3. Generate an answer.
                """
            )

            clear_btn = gr.Button(
                "🗑️ Clear chat",
                variant="secondary"
            )

            download_btn = gr.Button(
                "💾 Download chat",
                variant="secondary"
            )

            download_file = gr.File(
                label=None,
                show_label=False,
                height=60,
                interactive=False,
                visible=False
            )

        with gr.Column(scale=4, min_width=0):

            chatbot = gr.Chatbot(
                value=[welcome_message],
                height=350,
                elem_id="chat-panel",
                show_label=False,
                type="messages"
            )

            msg_input = gr.Textbox(
                label="Your Question",
                placeholder="e.g. How many days do I have to return the product?",
                lines=1,
                max_lines=2,
                elem_id="question-input"
            )

            with gr.Row():
                submit_btn = gr.Button(
                    "Send message ➤",
                    variant="primary",
                    scale=4
                )

                clear_input_btn = gr.Button(
                    "Clear input",
                    scale=1
                )

            gr.Examples(
                examples=[
                    "They are refusing to accept my return",
                    "What if my product is defective?",
                    "Can I cancel my gym membership?"
                ],
                inputs=msg_input,
                label="💡 Example questions"
            )

    msg_input.submit(
        fn=custom_rag_bot_callback,
        inputs=[msg_input, chatbot, top_k_slider],
        outputs=chatbot
    ).then(
        fn=lambda: "",
        inputs=None,
        outputs=msg_input
    )

    submit_btn.click(
        fn=custom_rag_bot_callback,
        inputs=[msg_input, chatbot, top_k_slider],
        outputs=chatbot
    ).then(
        fn=lambda: "",
        inputs=None,
        outputs=msg_input
    )

    clear_btn.click(
        fn=lambda: [welcome_message],
        inputs=None,
        outputs=chatbot
    )

    clear_input_btn.click(
        fn=lambda: "",
        inputs=None,
        outputs=msg_input
    )

    download_btn.click(
        fn=download_chat,
        inputs=chatbot,
        outputs=download_file
    ).then(
        fn=lambda: gr.update(visible=True),
        inputs=None,
        outputs=download_file
    )


# --------------------------------------------------
# 9. Cloud Run startup
# --------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    demo_custom.launch(
        server_name="0.0.0.0",
        server_port=port
    )
