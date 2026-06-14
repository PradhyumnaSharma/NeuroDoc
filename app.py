import streamlit as st
import os
from dotenv import load_dotenv
import plotly.graph_objects as go
import time

from core.ingestion import ingest_pdf
from core.memory import init_memory
from core.orchestrator import build_orchestrator
from evaluation.ragas_eval import evaluate_rag_turn
from agents.intelligence_agent import generate_doc_intelligence
from agents.generator_agent import generate_followups
from core.logger import get_logger, clear_logs
from langchain_core.callbacks.base import BaseCallbackHandler

logger = get_logger("app")

# ── Env & Page Config ──────────────────────────────────────────────────────────
load_dotenv()
try:
    if "OPENAI_API_KEY" in st.secrets:
        os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
except Exception:
    pass

st.set_page_config(
    page_title="NeuroDoc · Multi-Agent RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session State ──────────────────────────────────────────────────────────────
defaults = {
    "vectorstores":      {},
    "chunks_map":        {},
    "memory":            init_memory(),
    "messages":          [],
    "eval_metrics":      [],
    "doc_intelligence":  {},
    "selected_followup": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Custom CSS via st.html (Streamlit 1.58+ reliable approach) ────────────────
st.html("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
/* Apply Inter font carefully so we don't break Streamlit's Material icons */
html, body, p, label, h1, h2, h3, h4, h5, h6, li, [data-testid="stMarkdownContainer"] { 
    font-family: 'Inter', sans-serif; 
}
/* Explicitly protect material symbols */
span.material-symbols-rounded,
[class*="Icon"], 
svg {
    font-family: 'Material Symbols Rounded', sans-serif !important;
}

/* Hide deploy button & MainMenu but KEEP header transparent so toggle isn't covered */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
.stDeployButton { display: none !important; }
[data-testid="stHeader"] { background: transparent !important; pointer-events: none; }
[data-testid="stDecoration"] { display: none; }

/* ── FORCE SIDEBAR TOGGLES TO SHOW ── */
[data-testid="collapsedControl"], 
[data-testid="stSidebarCollapsedControl"],
button[kind="header"] {
    visibility: visible !important;
    display: flex !important;
    opacity: 1 !important;
    z-index: 999999 !important;
    pointer-events: auto !important;
    color: #a78bfa !important;
}

/* Make the close 'X' button inside the sidebar highly visible */
[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
    display: flex !important;
    opacity: 1 !important;
    color: #a78bfa !important;
    z-index: 999999 !important;
}
[data-testid="stSidebarCollapseButton"]:hover {
    background: rgba(139,92,246,0.2) !important;
}

/* ── Rest of the Beautiful Theme ── */
.main .block-container { padding-top: 2rem !important; padding-bottom: 6rem !important; max-width: 860px !important; }
.stApp { background: linear-gradient(135deg,#050816 0%,#0a0f2e 50%,#07091a 100%) !important; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#080d25 0%,#0d1235 100%) !important; border-right: 1px solid rgba(139,92,246,0.15) !important; }
[data-testid="stChatMessage"] { background: rgba(255,255,255,0.03) !important; border: 1px solid rgba(255,255,255,0.07) !important; border-radius: 18px !important; padding: 1rem 1.3rem !important; margin-bottom: 0.6rem !important; transition: border-color 0.25s,box-shadow 0.25s !important; }
[data-testid="stChatMessage"]:hover { border-color: rgba(139,92,246,0.35) !important; box-shadow: 0 4px 32px rgba(139,92,246,0.12) !important; }
[data-testid="stBottom"] { background: linear-gradient(to top,#050816 80%,transparent) !important; border-top: none !important; }
[data-testid="stChatInput"] { background: rgba(10,15,46,0.95) !important; border: 1.5px solid rgba(139,92,246,0.25) !important; border-radius: 16px !important; }
[data-testid="stChatInput"] textarea { background: transparent !important; border: none !important; color: #e2e8f0 !important; font-size: 0.95rem !important; }
[data-testid="stChatInput"] button { background: linear-gradient(135deg,#7c3aed,#4f46e5) !important; border-radius: 10px !important; border: none !important; }
.stButton > button { background: rgba(255,255,255,0.05) !important; border: 1px solid rgba(255,255,255,0.1) !important; border-radius: 10px !important; color: #cbd5e1 !important; font-weight: 500 !important; font-size: 0.82rem !important; transition: all 0.2s !important; }
.stButton > button:hover { background: rgba(139,92,246,0.12) !important; border-color: rgba(139,92,246,0.5) !important; color: #a78bfa !important; transform: translateY(-1px); }
.stDownloadButton > button { background: linear-gradient(135deg,#7c3aed,#4f46e5) !important; border: none !important; color: white !important; font-weight: 600 !important; border-radius: 10px !important; width: 100% !important; }
[data-testid="stExpander"] { background: rgba(255,255,255,0.03) !important; border: 1px solid rgba(255,255,255,0.08) !important; border-radius: 12px !important; }
[data-testid="stMetric"] { background: rgba(255,255,255,0.04) !important; border: 1px solid rgba(255,255,255,0.08) !important; border-radius: 12px !important; padding: 0.75rem !important; }
[data-testid="stFileUploaderDropzone"] { background: rgba(139,92,246,0.06) !important; border: 2px dashed rgba(139,92,246,0.3) !important; border-radius: 14px !important; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: rgba(139,92,246,0.6) !important; background: rgba(139,92,246,0.1) !important; }
[data-testid="stStatusWidget"] { background: rgba(255,255,255,0.03) !important; border: 1px solid rgba(255,255,255,0.1) !important; border-radius: 14px !important; }
::-webkit-scrollbar { width: 5px; } ::-webkit-scrollbar-thumb { background: rgba(139,92,246,0.4); border-radius: 10px; } ::-webkit-scrollbar-thumb:hover { background: rgba(139,92,246,0.7); }
hr { border-color: rgba(255,255,255,0.07) !important; margin: 0.75rem 0 !important; }
.stAlert { border-radius: 12px !important; }
.stat-pill { display:inline-flex;align-items:center;gap:5px;background:rgba(139,92,246,0.1);border:1px solid rgba(139,92,246,0.2);border-radius:100px;padding:3px 10px;font-size:0.7rem;color:#a78bfa;font-weight:500; }
.sidebar-label { font-size:0.7rem;font-weight:600;letter-spacing:1px;color:#7c3aed;text-transform:uppercase;margin-bottom:0.5rem; }
.log-box { background:rgba(0,0,0,0.6);border:1px solid rgba(255,255,255,0.08);border-radius:12px;padding:0.75rem 1rem;max-height:260px;overflow-y:auto;font-family:'JetBrains Mono',monospace;font-size:0.72rem;line-height:1.7; }
.log-INFO{color:#60a5fa;} .log-DEBUG{color:#64748b;} .log-WARNING{color:#fbbf24;} .log-ERROR{color:#f87171;}
</style>
""")


# ── Streaming Handler ──────────────────────────────────────────────────────────


class StreamlitCallbackHandler(BaseCallbackHandler):
    def __init__(self, container):
        self.container = container
        self.text = ""

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.text += token
        self.container.markdown(self.text)
        time.sleep(0.022)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:12px;padding:0.4rem 0 0.8rem 0;">
        <div style="width:40px;height:40px;border-radius:12px;background:linear-gradient(135deg,#7c3aed,#4f46e5);display:flex;align-items:center;justify-content:center;font-size:1.3rem;">🧠</div>
        <div>
            <div style="font-size:1rem;font-weight:700;color:#e2e8f0;letter-spacing:-0.3px;">NeuroDoc</div>
            <div style="font-size:0.65rem;color:#7c3aed;letter-spacing:1px;font-weight:600;text-transform:uppercase;">Multi-Agent RAG</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    # ── Upload ────────────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-label">📄 Documents</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type="pdf",
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:
        for uf in uploaded_files:
            if uf.name not in st.session_state.vectorstores:
                logger.info(f"Indexing: {uf.name}")
                with st.spinner(f"Indexing {uf.name}…"):
                    try:
                        vs, chunks = ingest_pdf(uf)
                        st.session_state.vectorstores[uf.name] = vs
                        st.session_state.chunks_map[uf.name]   = chunks
                        st.session_state.doc_intelligence[uf.name] = generate_doc_intelligence(chunks)
                        logger.info(f"Indexed '{uf.name}' — {len(chunks)} chunks")
                        st.success(f"✅ {uf.name}")
                    except Exception as e:
                        logger.error(f"Ingest failed for '{uf.name}': {e}", exc_info=True)
                        st.error(f"❌ {e}")

    # Loaded doc pills
    if st.session_state.vectorstores:
        names = list(st.session_state.vectorstores.keys())
        pills_html = " ".join(
            f'<span class="stat-pill">📎 {n[:20]}{"…" if len(n)>20 else ""}</span>'
            for n in names
        )
        st.markdown(pills_html, unsafe_allow_html=True)
        st.markdown(f"<div style='color:#64748b;font-size:0.72rem;margin-top:6px;'>{len(names)} document(s) · {sum(len(c) for c in st.session_state.chunks_map.values())} chunks total</div>", unsafe_allow_html=True)

    st.divider()

    # ── Document Intelligence ─────────────────────────────────────────────────
    if st.session_state.doc_intelligence:
        st.markdown('<div class="sidebar-label">📖 Document Intelligence</div>', unsafe_allow_html=True)
        for doc_name, intel in st.session_state.doc_intelligence.items():
            short = doc_name[:24] + "…" if len(doc_name) > 24 else doc_name
            with st.expander(f"📄 {short}"):
                summary = intel.get("summary", "")
                st.markdown(f"<div style='font-size:0.82rem;color:#94a3b8;line-height:1.6;'>{summary}</div>", unsafe_allow_html=True)
                topics = intel.get("topics", [])
                if topics:
                    st.markdown("<div style='font-size:0.75rem;font-weight:600;color:#a78bfa;margin-top:8px;margin-bottom:4px;'>KEY TOPICS</div>", unsafe_allow_html=True)
                    for t in topics:
                        st.markdown(f"<div style='font-size:0.79rem;color:#cbd5e1;padding:2px 0;'>· {t}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:0.68rem;color:#475569;margin-top:8px;'>{intel.get('total_chunks',0)} chunks indexed</div>", unsafe_allow_html=True)
        st.divider()

    # ── RAGAS Evaluation ──────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-label">📊 Evaluation</div>', unsafe_allow_html=True)
    if st.session_state.eval_metrics:
        latest = st.session_state.eval_metrics[-1]
        cats   = ["Faithfulness", "Relevancy", "Precision", "Recall"]
        vals   = [
            latest.get("faithfulness", 0),
            latest.get("answer_relevancy", 0),
            latest.get("context_precision", 0),
            latest.get("context_recall", 0),
        ]
        fig = go.Figure(data=go.Scatterpolar(
            r=vals + [vals[0]], theta=cats + [cats[0]],
            fill="toself",
            fillcolor="rgba(139,92,246,0.15)",
            line=dict(color="#a78bfa", width=2.5)
        ))
        fig.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0,1], tickfont=dict(size=9, color="#64748b"), gridcolor="rgba(255,255,255,0.06)"),
                angularaxis=dict(tickfont=dict(size=10, color="#94a3b8"), gridcolor="rgba(255,255,255,0.06)")
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            margin=dict(l=45, r=45, t=15, b=15),
            height=220,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        c1, c2 = st.columns(2)
        c1.metric("Faithfulness", f"{vals[0]:.2f}")
        c2.metric("Relevancy",    f"{vals[1]:.2f}")
        c1.metric("Precision",    f"{vals[2]:.2f}")
        c2.metric("Recall",       f"{vals[3]:.2f}")
    else:
        st.markdown("<div style='color:#475569;font-size:0.8rem;padding:0.5rem 0;'>Ask a question to see live metrics.</div>", unsafe_allow_html=True)

    st.divider()

    # ── Utilities ─────────────────────────────────────────────────────────────
    if st.session_state.messages:
        lines = ["# NeuroDoc — Conversation Export\n"]
        for msg in st.session_state.messages:
            role = "**User**" if msg["role"] == "user" else "**Assistant**"
            lines.append(f"{role}:\n{msg['content']}\n")
            if msg.get("sources"):
                for doc in msg["sources"]:
                    lines.append(f"> Page {doc.metadata.get('page','?')}")
                lines.append("")
        st.download_button("📥 Export Conversation", "\n".join(lines), file_name="neurodoc_export.md", mime="text/markdown")

    if st.button("🔄 Reset", use_container_width=True):
        logger.info("Session reset")
        for key in ["vectorstores","chunks_map","memory","messages","eval_metrics","doc_intelligence","selected_followup"]:
            if key in st.session_state:
                del st.session_state[key]
        clear_logs()
        st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────────────────────────────────────────

# Header — inline styles for reliable gradient rendering
st.markdown("""
<div style="margin-bottom:1.5rem;">
    <h1 style="
        font-size:2.6rem;
        font-weight:800;
        background:linear-gradient(135deg,#a78bfa 0%,#38bdf8 55%,#34d399 100%);
        -webkit-background-clip:text;
        -webkit-text-fill-color:transparent;
        background-clip:text;
        letter-spacing:-1.5px;
        line-height:1.15;
        margin:0 0 0.5rem 0;
        font-family:'Inter',sans-serif;
    ">NeuroDoc</h1>
    <div style="
        display:inline-flex;
        align-items:center;
        gap:6px;
        background:rgba(139,92,246,0.1);
        border:1px solid rgba(139,92,246,0.3);
        border-radius:100px;
        padding:5px 16px;
        font-size:0.75rem;
        color:#a78bfa;
        letter-spacing:0.4px;
        font-weight:500;
        font-family:'Inter',sans-serif;
    ">Upload any PDF · Ask questions · Get cited, evaluated answers</div>
</div>
""", unsafe_allow_html=True)

# Log viewer removed from frontend

# ── Chat History ───────────────────────────────────────────────────────────────
for msg_idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg.get("hallucination_warning"):
            st.warning("⚠️ **Guardrail triggered:** This response has low faithfulness to the source. Please verify before using.")

        if msg.get("sources"):
            with st.expander("📚 Sources Used", expanded=False):
                for i, doc in enumerate(msg["sources"]):
                    page = doc.metadata.get("page", "?")
                    st.markdown(f"**Source {i+1} — Page {page}**")
                    st.info(doc.page_content)

        # Follow-ups only on last assistant msg
        is_last = msg["role"] == "assistant" and msg_idx == len(st.session_state.messages) - 1
        if is_last and msg.get("follow_ups"):
            st.markdown("<div style='font-size:0.8rem;font-weight:600;color:#a78bfa;margin-top:0.5rem;margin-bottom:0.4rem;'>💡 Suggested Follow-ups</div>", unsafe_allow_html=True)
            fqs  = msg["follow_ups"][:3]
            cols = st.columns(len(fqs))
            for i, fq in enumerate(fqs):
                if cols[i].button(fq, key=f"fq_{msg_idx}_{i}"):
                    st.session_state.selected_followup = fq
                    st.rerun()

# ── Chat Input ─────────────────────────────────────────────────────────────────
prompt = st.chat_input("Ask anything about your documents…")
if st.session_state.selected_followup:
    prompt = st.session_state.selected_followup
    st.session_state.selected_followup = None

if prompt:
    if not st.session_state.vectorstores:
        st.warning("⬆️ Upload at least one PDF using the sidebar to get started.")
        st.stop()

    logger.info(f"User query: '{prompt}'")
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        answer_container = st.empty()
        stream_handler   = StreamlitCallbackHandler(answer_container)
        app_graph        = build_orchestrator()

        state_input = {
            "query":        prompt,
            "vectorstores": list(st.session_state.vectorstores.values()),
            "memory":       st.session_state.memory,
            "callbacks":    [stream_handler],
        }

        final_answer = ""
        final_chunks = []
        skip_rag     = False

        # ── Pipeline Execution ─────────────────────────────────────────────────
        with st.status("🔄 Running Agent Pipeline…", expanded=True) as pipeline_status:
            try:
                for output in app_graph.stream(state_input):
                    for key, value in output.items():
                        if key == "route":
                            skip_rag = value.get("skip_rag", False)
                            if skip_rag:
                                pipeline_status.write("⚡ Conversational mode — skipping RAG pipeline")
                        elif key == "retrieve":
                            n = len(value.get("chunks", []))
                            pipeline_status.write(f"✅ Retriever pulled **{n}** chunks across all documents")
                        elif key == "grade":
                            final_chunks = value.get("filtered_chunks", [])
                            pipeline_status.write(f"✅ Grader approved **{len(final_chunks)}** relevant chunks")
                        elif key == "generate":
                            pipeline_status.write("✅ Generator is streaming the response…")
                            final_answer = value.get("answer", "")
                pipeline_status.update(label="✅ Pipeline Complete!", state="complete", expanded=False)
            except Exception as e:
                logger.error(f"Pipeline failed: {e}", exc_info=True)
                pipeline_status.update(label="❌ Pipeline Error", state="error", expanded=True)
                pipeline_status.write(f"Error: {e}")
                final_answer = f"⚠️ Pipeline error: {e}"

        # ── Post-processing ────────────────────────────────────────────────────
        hallucination_warning = False
        follow_ups            = []

        contexts = [doc.page_content for doc in final_chunks]
        if contexts and final_answer and not skip_rag:
            with st.spinner("⚡ Evaluating response…"):
                try:
                    eval_result = evaluate_rag_turn(prompt, final_answer, contexts)
                    st.session_state.eval_metrics.append(eval_result)
                    logger.info(f"RAGAS: {eval_result}")
                    if eval_result.get("faithfulness", 1.0) < 0.5:
                        hallucination_warning = True
                        logger.warning(f"Guardrail triggered — faithfulness={eval_result.get('faithfulness',0):.2f}")
                        st.warning("⚠️ **Guardrail:** Low faithfulness. Please verify this answer against the source document.")
                    follow_ups = generate_followups(final_answer, "\n".join(contexts))
                except Exception as e:
                    logger.error(f"Post-processing failed: {e}", exc_info=True)

        # ── Sources ────────────────────────────────────────────────────────────
        if final_chunks:
            with st.expander("📚 Sources Used", expanded=False):
                for i, doc in enumerate(final_chunks):
                    page = doc.metadata.get("page", "?")
                    st.markdown(f"**Source {i+1} — Page {page}**")
                    st.info(doc.page_content)

        # ── Follow-ups ─────────────────────────────────────────────────────────
        if follow_ups:
            st.markdown("<div style='font-size:0.8rem;font-weight:600;color:#a78bfa;margin-top:0.5rem;margin-bottom:0.4rem;'>💡 Suggested Follow-ups</div>", unsafe_allow_html=True)
            cols = st.columns(min(3, len(follow_ups)))
            for i, fq in enumerate(follow_ups[:3]):
                if cols[i].button(fq, key=f"fq_live_{i}"):
                    st.session_state.selected_followup = fq
                    st.rerun()

    # Persist to history
    st.session_state.messages.append({
        "role":                  "assistant",
        "content":               final_answer,
        "sources":               final_chunks,
        "hallucination_warning": hallucination_warning,
        "follow_ups":            follow_ups,
    })
    st.rerun()
