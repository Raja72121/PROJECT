import streamlit as st
import logging
import json
import random
import matplotlib.pyplot as plt
from difflib import get_close_matches
from sklearn.metrics import roc_curve, auc
import pandas as pd

from config import AppConfig, ConfigConstants
from generator.compute_metrics import get_attributes_text as original_get_attributes_text
from generator.generate_metrics import generate_metrics, retrieve_and_generate_response
from generator.initialize_llm import initialize_generation_llm, initialize_validation_llm
from generator.document_utils import get_logs, initialize_logging
from retriever.load_selected_datasets import load_selected_datasets

PROFESSION_EMOJIS = [
    "🧑‍💼", "👨‍💻", "👩‍🔬", "🧑‍🏫", "👨‍🏭", "👩‍⚕️",
    "🧑‍⚖️", "👨‍🔧", "👩‍🌾", "👩‍💻", "🧑‍🚀", "👨‍⚕️"
]

def pretty3(val):
    try:
        return f"{float(val):.3f}"
    except (ValueError, TypeError):
        return str(val)

# ---- UI Custom CSS ----
st.markdown("""
<style>
@keyframes scrollText {
  from {transform: translateX(100%);}
  to {transform: translateX(-100%);}
}
.animated-header {
    white-space: nowrap;
    overflow: hidden;
    background: #e0f7fa;
    border-radius: 12px;
    margin-bottom: 10px;
}
.animated-header span {
    display: inline-block;
    animation: scrollText 15s linear infinite;
    font-size: 1.7em;
    color: #2774ae;
    padding: 8px 0;
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="animated-header">
    <span>👋 Welcome to the RAG System! 🚀 Ask your question & let our AI answer you like a real professional.</span>
</div>
""", unsafe_allow_html=True)

def styled_box(content, header=None, bg="#f9f9f9", border="#ccc", text="#222"):
    style = f"""
    <div style='background:{bg};color:{text};border-radius:13px;
        padding:18px 18px 13px 18px;margin-bottom:15px;
        border:1.7px solid {border};
        box-shadow:0 2px 8px 0 #dedede44;'>
        {"<div style='font-weight:600;font-size:1.09em;margin-bottom:6px;'>" + header + "</div>" if header else ""}
        {content}
    </div>
    """
    st.markdown(style, unsafe_allow_html=True)

def model_config_smart_box(config):
    embedding = getattr(ConfigConstants, "EMBEDDING_MODEL_NAME", "N/A")
    re_ranker = getattr(ConfigConstants, "RE_RANKER_MODEL_NAME", "N/A")
    gen_llm = getattr(config.gen_llm, "name", getattr(config, "gen_llm", "Unknown"))
    val_llm = getattr(config.val_llm, "name", getattr(config, "val_llm", "Unknown"))
    loaded_datasets = ", ".join(getattr(config, "loaded_datasets", [])) if getattr(config, "loaded_datasets", None) else "None"
    box_html = f"""
    <div style='
        background: #f2f7fc;
        border-radius: 14px;
        border: 2px solid #3399ff;
        padding: 18px 22px 18px 22px;
        margin-bottom: 18px;
        color: #18394e;
        font-family: "Segoe UI", "Roboto", Arial, sans-serif;
        font-size: 1.13em;
        box-shadow: 0 4px 12px 0 #d0e7ff99;
    '>
        <b>Model Configuration</b><br><br>
        <span style='display: block; margin: 6px 0;'>
            <b>Embedding Model:</b> {embedding}
        </span>
        <span style='display: block; margin: 6px 0;'>
            <b>Generation LLM:</b> {gen_llm}
        </span>
        <span style='display: block; margin: 6px 0;'>
            <b>Re-ranking LLM:</b> {re_ranker}
        </span>
        <span style='display: block; margin: 6px 0;'>
            <b>Validation LLM:</b> {val_llm}
        </span>
        <span style='display: block; margin: 6px 0;'>
            <b>Loaded Datasets:</b> {loaded_datasets}
        </span>
    </div>
    """
    st.markdown(box_html, unsafe_allow_html=True)

st.set_page_config(page_title="CAPSTONE_RAG_FINAL_TEAM 15", layout='wide')

if "logging_setup" not in st.session_state:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    try:
        initialize_logging()
    except Exception as e:
        st.warning(f"Log initialization failed: {e}")
    st.session_state["logging_setup"] = True

if 'config' not in st.session_state:
    gen_llm = initialize_generation_llm(ConfigConstants.GENERATION_MODEL_NAME)
    val_llm = initialize_validation_llm(ConfigConstants.VALIDATION_MODEL_NAME)
    st.session_state['config'] = AppConfig(vector_store=None, gen_llm=gen_llm, val_llm=val_llm)
config = st.session_state['config']
if not hasattr(config, "session_questions"):
    config.session_questions = []

def normalized(q):
    return q.strip().casefold()

def inject_gt_fields(session_questions, loaded_dataset, gt_keys=None, log_miss=False):
    if gt_keys is None:
        gt_keys = ['relevance_score', 'utilization_score', 'adherence_score', 'completeness_score']
    dataset_lookup = {normalized(q.get("question", "")): q for q in loaded_dataset if "question" in q}
    for hist_q in session_questions:
        match = dataset_lookup.get(normalized(hist_q.get("question", "")))
        if match:
            for k in gt_keys:
                if k in match:
                    hist_q[k] = match[k]
        elif log_miss:
            logging.warning(f"No GT match for question: '{hist_q.get('question', '')}'")
    return

# ----- SIDEBAR -----
#st.title("CAPSTONE_RAG_FINAL_TEAM 15")
with st.sidebar:
    # --- Team Info Box at the very top ---
    st.markdown("""
    <div style='background:#eaf6fb;
                border:1.2px solid #bcd6f7;
                border-radius:12px;
                box-shadow:0 1px 5px 0 #bcd6f766;
                padding:16px 15px 9px 15px;
                margin-bottom:18px;
                color:#194163;
                font-family:Segoe UI,Roboto,Arial,sans-serif;
                font-size:1.09em;'>
<div style="font-weight:600; font-size:30px; margin-bottom:10px;">
  Group - 15:
</div>
<div style="font-weight:600;margin-bottom:5px;">
 🧑‍🤝‍🧑🧑‍🤝‍🧑 Team - Members:
</div>
      <ul style="margin:0 0 8px 18px;padding:0;">
        <li>1. Rajasekar K</li>
        <li>2. N.Sailesh Kumar</li>
        <li>3. Chandra Mahanthi Udatha</li>
        <li>4. Abhinav</li>
      </ul>  
      <div style="font-weight:600;margin-bottom:1px;">
        🧑‍🏫 Mentors:
        <span style="font-weight:400;margin-left:6px;">Lokesh and Gopi</span>
      </div>
      <div style="font-weight:600;margin-top:6px;">
        🧑‍🏫 Processor:
        <span style="font-weight:400;margin-left:6px;">Manish</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Dataset")
    dataset_selector = st.multiselect("Select datasets to load", ConfigConstants.DATA_SET_NAMES)
    st.subheader("Models")
    gen_llm_choice = st.selectbox("Generation model", ConfigConstants.GENERATION_MODELS)
    val_llm_choice = st.selectbox("Validation model", ConfigConstants.VALIDATION_MODELS)
    if 'config' in st.session_state:
        config = st.session_state['config']
        model_config_smart_box(config)

    st.subheader("Actions")
    col1, col2, col3 = st.columns(3)
    with col1:
        load_btn = st.button("Load datasets", use_container_width=True)
    with col2:
        clear_history_btn = st.button("Clear Q. History", use_container_width=True)
    with col3:
        clear_logs_btn = st.button("Clear Logs", use_container_width=True)

    if load_btn:
        load_selected_datasets(dataset_selector, config)
        setattr(config, 'session_questions', [])
        for key in (
                'last_query', 'last_response_obj', 'last_source_docs',
                'last_response_text', 'last_retrieved_docs', 'last_session_q_disp',
                'last_single_metrics', 'batch_eval_results'
        ):
            st.session_state.pop(key, None)
        st.success("Datasets loaded!")
        config.loaded_datasets = dataset_selector

    if clear_history_btn:
        config.session_questions = []
        st.session_state['last_session_q_disp'] = ""
        st.success("Session question history cleared.")

    if clear_logs_btn:
        try:
            with open("app.log", "w"):
                pass
            st.success("Logs cleared!")
        except Exception as e:
            st.warning(f"Error clearing logs: {e}")

    # --- (Advanced) Download session history as CSV ---
    if getattr(config, "session_questions", None):
        if st.button("Download History CSV", use_container_width=True):
            df = pd.DataFrame(config.session_questions)
            st.download_button("📤 CSV: Session History",
                               df.to_csv(index=False),
                               file_name="session_history.csv",
                               mime="text/csv"
            )

if gen_llm_choice != getattr(config.gen_llm, "name", None):
    config.gen_llm = initialize_generation_llm(gen_llm_choice)
if val_llm_choice != getattr(config.val_llm, "name", None):
    config.val_llm = initialize_validation_llm(val_llm_choice)

# ------ Main App UI ------
#st.title("Ask a question to the RAG pipeline")
example_questions = [
    "When was the first case of COVID-19 identified?",
    "What are the ages of the patients in this study?",
    "Why cant I load and AEL when using IE 11 JRE 8 Application Blocked by Java Security",
    "Explain the concept of blockchain.",
    "What is the capital of France?",
    "What was the change in Current deferred income?"
]
with st.expander("Example Questions"):
    for q in example_questions:
        if st.button(f"→ {q}"):
            st.session_state['selected_question'] = q

query = st.text_area(
    "Ask a question",
    value=(st.session_state.get('selected_question') if 'selected_question' in st.session_state else ""),
    key="user_query_area",
    height=80
)
submit_query = st.button("Submit")

def get_attributes_text(attributes):
    try:
        result_content = attributes.content
        json_start = result_content.find("{")
        json_end = result_content.rfind("}") + 1
        json_str = result_content[json_start:json_end]
        result_json = json.loads(json_str)
        relevance_explanation = result_json.get("relevance_explanation", "N/A")
        all_relevant_sentence_keys = result_json.get("all_relevant_sentence_keys", [])
        overall_supported_explanation = result_json.get("overall_supported_explanation", "N/A")
        overall_supported = result_json.get("overall_supported", "N/A")
        sentence_support_information = result_json.get("sentence_support_information", [])
        all_utilized_sentence_keys = result_json.get("all_utilized_sentence_keys", [])
        attributes_text = "\n===== ATTRIBUTES SUMMARY =====\n"
        attributes_text += f"\n[Relevance Explanation]\n{relevance_explanation}\n"
        attributes_text += f"\n[All Relevant Sentence Keys]\n- " + ", ".join(all_relevant_sentence_keys) + "\n"
        attributes_text += f"\n[Overall Supported Explanation]\n{overall_supported_explanation}\n"
        attributes_text += f"\n[Overall Supported]: {overall_supported}\n"
        attributes_text += f"\n[Sentence Support Information]\n"
        for info in sentence_support_information:
            attributes_text += f" • Response Sentence Key: {info.get('response_sentence_key', 'N/A')}\n"
            attributes_text += f" - Explanation: {info.get('explanation', 'N/A')}\n"
            attributes_text += f" - Supporting Sentence Keys: {', '.join(info.get('supporting_sentence_keys', []))}\n"
            attributes_text += f" - Fully Supported: {info.get('fully_supported', 'N/A')}\n"
        attributes_text += f"\n[All Utilized Sentence Keys]\n- " + ", ".join(all_utilized_sentence_keys) + "\n"
        attributes_text += "\n============================\n"
        return attributes_text
    except Exception as e:
        logging.error(f"Error extracting attributes: {e}")
        return f"An error occurred while extracting attributes: {e}"

def answer_question(config, query):
    if getattr(config, "vector_store", None) is None:
        return "Please load a dataset first.", None, [], "", ""
    response, source_docs = retrieve_and_generate_response(config.gen_llm, config.vector_store, query)
    emoji = random.choice(PROFESSION_EMOJIS)
    response_text = f"{emoji} <b>Response from Model ({getattr(config.gen_llm, 'name', 'Unknown')})</b>:<br><br>{response}"
    docs_text = ""
    for i, doc in enumerate(source_docs[:3]):
        content = getattr(doc, 'page_content', str(doc))
        meta = getattr(doc, 'metadata', {})
        docs_text += f"\nDocument {i + 1}\n"
        docs_text += f"----------------------\n"
        docs_text += f"{content}\n"
        if meta:
            docs_text += f"Metadata: {meta}\n"
        docs_text += "\n"
    attributes, metrics = generate_metrics(config.val_llm, response, source_docs, query, 1)
    if not isinstance(metrics, dict):
        metrics = {}
    qentry = {"question": query}
    for mk, field in [
        ('Context Relevance', 'relevance_score'),
        ('Context Utilization', 'utilization_score'),
        ('Adherence', 'adherence_score'),
        ('Completeness Score', 'completeness_score')
    ]:
        if mk in metrics:
            qentry[field] = metrics[mk]
    qentry["all_metrics"] = metrics
    existing = next((q for q in config.session_questions if normalized(q.get("question", "")) == normalized(query)), None)
    if existing:
        config.session_questions.remove(existing)
    config.session_questions.append(qentry)
    loaded_dataset = getattr(config, 'loaded_dataset_obj', []) if hasattr(config, 'loaded_dataset_obj') else []
    inject_gt_fields(config.session_questions, loaded_dataset, log_miss=False)
    session_questions_display = "Question History\n"
    for idx, q in enumerate(config.session_questions, 1):
        label = q.get('adherence_score', '')
        label_str = f" (adherence={label})" if label != '' else ""
        session_questions_display += f"{idx}. {q.get('question', '')}{label_str}\n"
    session_questions_display = session_questions_display.rstrip()
    return response_text, response, source_docs, docs_text, session_questions_display

def compute_metrics(config, response, source_docs, query):
    try:
        attributes, metrics = generate_metrics(config.val_llm, response, source_docs, query, 1)
        if not isinstance(metrics, dict):
            metrics = {}
        loaded_dataset = getattr(config, 'loaded_dataset_obj', []) if hasattr(config, 'loaded_dataset_obj') else []
        session_questions = getattr(config, 'session_questions', [])
        inject_gt_fields(session_questions, loaded_dataset, log_miss=False)
        attributes_text = get_attributes_text(attributes)
        lines = []
        i = 1
        def pretty(val):
            if isinstance(val, float):
                return f"{val:.4f}"
            return str(val)
        for mkey, gtkey, label in [
            ('Context Relevance', 'relevance_score', "Context Relevance"),
            ('Context Utilization', 'utilization_score', "Context Utilization"),
            ('Completeness Score', 'completeness_score', "Completeness Score"),
            ('Adherence', 'adherence_score', "Adherence"),
        ]:
            m = metrics.get(mkey)
            gt_val = None
            for q in loaded_dataset:
                if normalized(q.get('question', '')) == normalized(query):
                    gt_val = q.get(gtkey)
            if m is not None:
                if gt_val is not None:
                    lines.append(f"{i}. {label}: {pretty(m)} (GT: {pretty(gt_val)})")
                else:
                    lines.append(f"{i}. {label}: {pretty(m)}")
                i += 1
        if not lines:
            for key, value in metrics.items():
                if key != 'response':
                    lines.append(f"{key}: {pretty(value)}")
        metrics_text = '\n'.join(lines)
        # --- 1. ALWAYS update the session history entry with latest metrics ---
        for q in session_questions:
            if normalized(q.get("question", "")) == normalized(query):
                for mk, field in [
                    ('Context Relevance', 'relevance_score'),
                    ('Context Utilization', 'utilization_score'),
                    ('Adherence', 'adherence_score'),
                    ('Completeness Score', 'completeness_score')
                ]:
                    if mk in metrics:
                        q[field] = metrics[mk]
                q["all_metrics"] = metrics
        return attributes_text, metrics_text
    except Exception as e:
        logging.error(f"Error computing metrics: {e}")
        return f"An error occurred: {e}", ""

def render_metrics_and_history_panels():
    attr_txt = st.session_state.get('last_attr_txt', '')
    met_txt = st.session_state.get('last_met_txt', '')
    if met_txt:
        styled_box(
            met_txt.replace('\n', '<br>'),
            header="Single Query Metrics",
            bg="#fcf9e9",
            border="#fecf9a"
        )
    session_questions = getattr(config, 'session_questions', [])
    table_rows = []
    y_true_roc, y_score_roc = [], []
    for idx, q in enumerate(session_questions, 1):
        question = q.get('question', '').strip()
        adscore = pretty3(q.get('adherence_score'))
        pred = pretty3(q.get('all_metrics', {}).get('Adherence'))
        table_rows.append((idx, question, adscore, pred))
        try:
            if adscore in ["0.000", "1.000"] and pred not in ("None", None, ""):
                y_true_roc.append(int(float(adscore)))
                y_score_roc.append(float(pred))
        except Exception:
            pass
    table_html = """
<table style="border-collapse:collapse;width:100%">
<thead>
<tr style="background:#e3eefd;font-weight:600;">
    <th style="text-align:center;padding:6px 8px;border:1px solid #bcd6f7;">#</th>
    <th style="text-align:left;padding:6px 8px;border:1px solid #bcd6f7;">Question</th>
    <th style="text-align:center;padding:6px 8px;border:1px solid #bcd6f7;">adherence_score</th>
    <th style="text-align:center;padding:6px 8px;border:1px solid #bcd6f7;">Predicted Adherence</th>
</tr>
</thead>
<tbody>
"""
    for idx, question, adscore, pred in table_rows:
        table_html += f"""
<tr>
    <td style="text-align:center;padding:4px 8px;border:1px solid #bcd6f7;">{idx}</td>
    <td style="text-align:left;padding:4px 8px;border:1px solid #bcd6f7;max-width:340px;word-break:break-word;">{question}</td>
    <td style="text-align:center;padding:4px 8px;border:1px solid #bcd6f7;font-family:monospace">{adscore}</td>
    <td style="text-align:center;padding:4px 8px;border:1px solid #bcd6f7;font-family:monospace">{pred}</td>
</tr>
"""
    table_html += "</tbody></table>"
    if len(y_true_roc) >= 1:
        if len(y_true_roc) == 1:
            roc_msg = (
                f"ROC/AUC INFO: Only one eligible point in history (adherence_score=0/1 + prediction). "
                "AUC/curve not meaningful, but shown for continuity."
            )
        elif len(set(y_true_roc)) == 1:
            roc_msg = (
                f"ROC/AUC INFO: Only one class present across history (all label={list(set(y_true_roc))[0]}). "
                "AUC=0.5 and ROC curve is trivial. Enter examples of both label=0 and label=1 to compare ranking."
            )
        else:
            roc_msg = f"ROC/AUC INFO: Using {len(y_true_roc)} eligible questions (both labels present)."
    else:
        roc_msg = (
            "ROC/AUC INFO: To generate the ROC curve, answer at least 1 question with adherence_score=0 or 1 and prediction."
        )
    history_box_html = f"""
<div style='
    background: #dfe7f4;
    border-radius: 14px;
    border: 2px solid #3891ec;
    padding: 18px 22px 18px 22px;
    margin-bottom: 18px;
    color: #1a344d;
    font-family: "Segoe UI", "Roboto", Arial, sans-serif;
    font-size: 1.08em;
    box-shadow: 0 4px 12px 0 #bcd6f7;
'>
<b>History Summary</b>
<div style='margin-top:10px;overflow-x:auto'>{table_html}</div>
<br>
<div style="margin-top:8px;font-size:1em;"><b>{roc_msg}</b></div>
</div>
"""
    st.markdown(history_box_html, unsafe_allow_html=True)
    if len(y_true_roc) >= 1:
        fpr, tpr, _ = roc_curve(y_true_roc, y_score_roc)
        if len(set(y_true_roc)) > 1 and len(y_true_roc) > 1:
            auc_val = auc(fpr, tpr)
            legend = f'AUC = {pretty3(auc_val)}'
        else:
            legend = 'AUC = 0.5'
        fig, ax = plt.subplots()
        ax.plot(fpr, tpr, marker='o', label=legend)
        ax.plot([0, 1], [0, 1], 'k--', label='Random classifier')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve (History Summary)')
        ax.legend(loc='lower right')
        st.pyplot(fig)
        plt.close(fig)

if submit_query and query.strip():
    response_text, response_obj, source_docs, retrieved_docs, session_q_disp = answer_question(config, query)
    config.last_query = query
    config.last_response = response_obj
    config.last_source_docs = source_docs
    attr_txt, met_txt = compute_metrics(config, response_obj, source_docs, query)
    st.session_state['last_query'] = query
    st.session_state['last_response_obj'] = response_obj
    st.session_state['last_source_docs'] = source_docs
    st.session_state['last_response_text'] = response_text
    st.session_state['last_retrieved_docs'] = retrieved_docs
    st.session_state['last_session_q_disp'] = session_q_disp
    st.session_state['last_attr_txt'] = attr_txt
    st.session_state['last_met_txt'] = met_txt

    # Display: Model → Docs → Attr → Metrics → History box → ROC
    if response_text:
        styled_box(
            response_text, header="Model Response",
            bg="#ecfff3", border="#78e2a0", text="#143d26"
        )
    if retrieved_docs:
        styled_box(
            f"<pre style='white-space:pre-wrap;'>{retrieved_docs}</pre>",
            header="Top Retrieved Documents",
            bg="#fff3ec", border="#e2b88d", text="#684434"
        )
    if attr_txt:
        styled_box(f"<pre style='white-space:pre-line;'>{attr_txt}</pre>", header="Attributes", bg="#eaf6fc", border="#aad8f7")
    render_metrics_and_history_panels()

# --- Live Logs Viewer ---
with st.expander("View Live Logs"):
    try:
        log_txt = get_logs()
        log_lines = log_txt.splitlines()
        if len(log_lines) > 300:
            log_txt = "\n".join(log_lines[-300:])
            st.info("Displaying last 300 log lines for performance.")
    except Exception as e:
        log_txt = f"(Error loading logs: {e})"
    styled_box(f"<pre style='white-space:pre-line;'>{log_txt}</pre>", header="Live Logs", bg="#f3e8fa", border="#b8a3d1")

st.caption("© Team-15, Real Time RAG Pipeline Q&A. Developed by Rajasekar K.")