import streamlit as st
import pandas as pd
import logging
import sys
import os
import shutil

try:
    from scripts.get_scores import (
        load_counterfactual_robustness_scores,
        load_negative_rejection_scores,
        load_scores_common,
    )
    from scripts.evaluate_information_integration import evaluate_information_integration
    from scripts.evaluate_negative_rejection import evaluate_negative_rejection
    from scripts.helper import (
        initialize_logging,
        update_config,
        get_logs,
        load_config,
    )
    from scripts.evaluate_noise_robustness import evaluate_noise_robustness
    from scripts.evaluate_factual_robustness import evaluate_factual_robustness
    from dotenv import load_dotenv
except ImportError as e:
    st.error(f"Startup error: {e}. Please ensure all 'scripts/' modules and requirements are installed.")
    st.stop()

def st_rerun():
    if hasattr(st, 'rerun'):
        st.rerun()
    elif hasattr(st, 'experimental_rerun'):
        st.experimental_rerun()
    else:
        st.warning("App rerun is not supported in your Streamlit version. Please upgrade Streamlit.")

try:
    from streamlit_autorefresh import st_autorefresh
    AUTOREFRESH_AVAILABLE = True
except ImportError:
    AUTOREFRESH_AVAILABLE = False

load_dotenv()

Noise_Robustness_DIR = os.path.join("results", "Noise Robustness")
Negative_Rejection_DIR = os.path.join("results", "Negative Rejection")
Counterfactual_Robustness_DIR = os.path.join("results", "Counterfactual Robustness")
Information_Integration_DIR = os.path.join("results", "Information Integration")

# ---- Batch parameter settings ----
NOISE_RATES = [0.2, 0.4, 0.6, 0.8, 1.0]

def launch_streamlit_app(config):
    initialize_logging()
    st.set_page_config(page_title="RAG System Evaluation", layout="wide")
    st.title("RAG System Evaluation on RGB Dataset")

    st.markdown("""
    <style>
    .welcome-block {
        background-color: #e3f2fd;
        border-radius: 8px;
        padding: 1.2em;
        margin-bottom: 1.5em;
        border: 1px solid #90caf9;
    }
    </style>
    <div class="welcome-block">
    <h4>👋 Welcome to the <b>RAG System Evaluation on RGB Dataset</b>!</h4>
    <p>
        This tool is designed to evaluate and compare the performance of various <b>Large Language Models (LLMs)</b> using Retrieval-Augmented Generation (RAG) on the
        <a href="https://github.com/chen700564/RGB" target="_blank"><b>RGB dataset</b></a>.
    </p>
    <p>
        The evaluation focuses on key metrics such as <b>Noise Robustness</b>, <b>Negative Rejection</b>, <b>Counterfactual Robustness</b>, and <b>Information Integration</b>.
        These metrics help assess how well different models handle noisy inputs, reject invalid queries, manage counterfactual scenarios, and integrate information effectively.
    </p>
    <h5>Key Features:</h5>
    <ul>
      <li><b>Compare Multiple LLMs:</b> Evaluate and compare the performance of different LLMs side by side.</li>
      <li><b>Pre-calculated Metrics:</b> View results from pre-computed evaluations for quick insights.</li>
      <li><b>Recalculate Metrics:</b> Option to recalculate metrics for custom configurations.</li>
      <li><b>Interactive Controls:</b> Adjust model parameters, noise rates, and query counts to explore model behavior under different conditions.</li>
      <li><b>Detailed Reports:</b> Visualize results in clear, interactive tables for each evaluation metric.</li>
    </ul>
    <h5>How to Use:</h5>
    <ol>
      <li><b>Select a Model:</b> Choose from the available LLMs to evaluate.</li>
      <li><b>Configure Model Settings:</b> Adjust the noise rate and set the number of queries.</li>
      <li><b>Choose Evaluation Mode:</b> Use pre-calculated values for quick results or recalculate metrics for custom analysis.</li>
      <li><b>Compare Results:</b> Review and compare the evaluation metrics across different models in the tables below.</li>
      <li><b>Logs:</b> View live logs to monitor what's happening behind the scenes in real-time.</li>
    </ol>
    </div>
    """, unsafe_allow_html=True)

    # ========== SIDEBAR LAYOUT ==========
    with st.sidebar:
        st.header("Model Settings")
        model_names = config.get('models', [])
        model_name = config.get('model_name')
        index = model_names.index(model_name) if (model_name in model_names) and model_names else 0

        selected_model = st.selectbox("Model Name", model_names, index=index)
        noise_rate = st.slider("Noise Rate", 0.0, 1.0, float(config.get('noise_rate', 0.0)), 0.2)
        num_queries = st.number_input(
            "Number of Queries", min_value=1, value=int(config.get('num_queries', 10))
        )

        # === Evaluation Actions: Two rows, two buttons each ===
        st.header("Evaluation Actions")
        col1, col2 = st.columns(2)
        with col1:
            recalc_noise = st.button("Noise Robustness")
        with col2:
            recalc_negative = st.button("Negative Rejection")
        col3, col4 = st.columns(2)
        with col3:
            recalc_counterfactual = st.button("Counterfactual Robustness")
        with col4:
            recalc_integration = st.button("Information Integration")
        # Evaluate All metrics button (full row)
        evaluate_all = st.button("Evaluate All Metrics")

        use_precalc = st.checkbox(
            "Use pre-calculated values?",
            value=config.get('UsePreCalculatedValue', True),
            help=(
                "If checked, the report(s) will use pre-calculated metrics from saved output files. "
                "If any report shows N/A, click the respective report generation button to generate that value using your configuration. "
                "Uncheck to force recalculation of metrics for all evaluations."
            ),
        )
        st.caption(
            "ℹ️ **Checkbox usage:**\n"
            "- If checked, the report(s) will use pre-calculated metrics from saved output files.  \n"
            "- If any report shows **N/A**, click the respective report generation button to generate that value using your configuration.  \n"
            "- Uncheck to re-calculate all metrics again."
        )

        st.markdown("---")

        # === Batch Controls Header ===
        st.header("Batch Controls")
        batch_max_queries = st.number_input(
            "Max Queries for Batch", min_value=1, max_value=10_000, value=50, step=1,
            help="Number of queries per model/noise_rate for batch generation. Controls workload/time."
        )

        batch_col1, batch_col2 = st.columns(2)
        with batch_col1:
            evaluate_batch_all = st.button(
                "Evaluate All Models & Noise Rates",
                help="Run all metrics for all models × all noise rates × selected max queries in one go (may take a long time!)"
            )
        with batch_col2:
            # Reserved for future batch actions
            pass

        st.header("Maintenance")
        reset_results_btn = st.button(
            "Delete Result",
            help="Delete ALL result files and folders. Use with caution!"
        )
    # ========== END SIDEBAR LAYOUT ==========

    # ----- Automated deletion of the full results folder -----
    RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
    if reset_results_btn:
        if os.path.exists(RESULTS_DIR):
            try:
                shutil.rmtree(RESULTS_DIR)
                st.success("✅ All results have been deleted! Please rerun metrics to generate new results.")
            except Exception as e:
                st.error(f"Failed to delete results folder: {e}")
        else:
            st.info("Results folder does not exist—nothing to delete.")
        st.stop()

    # Update config with sidebar values
    config = update_config(config, selected_model, noise_rate, num_queries)
    config['UsePreCalculatedValue'] = use_precalc

    # ----- BATCH EVALUATION: ALL MODELS × ALL NOISE RATES × batch_max_queries -----
    if evaluate_batch_all:
        with st.spinner("Batch evaluating all metrics for all models, noise rates, and selected max queries. This may take a long time..."):
            original_model = config['model_name']
            original_noise = config['noise_rate']
            original_queries = config['num_queries']
            batch_errors = []
            total_runs = 0
            for model in config['models']:
                for nr in NOISE_RATES:
                    for nq in [batch_max_queries]:
                        run_label = f"Model: {model}, Noise Rate: {nr}, Queries: {nq}"
                        st.write(f"Evaluating for {run_label}")
                        try:
                            config = update_config(config, model, nr, nq)
                            config['UsePreCalculatedValue'] = False  # Always recalc in batch
                            evaluate_noise_robustness(config)
                            evaluate_negative_rejection(config)
                            evaluate_factual_robustness(config)
                            evaluate_information_integration(config)
                            total_runs += 1
                        except Exception as e:
                            batch_errors.append((run_label, str(e)))
            # Restore user settings
            config = update_config(config, original_model, original_noise, original_queries)
            config['UsePreCalculatedValue'] = use_precalc
            if batch_errors:
                st.error("Some batch configurations failed: " +
                    "; ".join([f"{lbl}: {err}" for lbl, err in batch_errors]))
            else:
                st.success(f"Batch evaluation for ALL models × ALL noise rates (selected Max Queries) complete! Total runs: {total_runs}")
        st_rerun()
    else:
        # ----- Regular single-model evaluation actions -----
        if evaluate_all:
            with st.spinner("Evaluating all metrics. Please wait..."):
                evaluate_noise_robustness(config)
                evaluate_negative_rejection(config)
                evaluate_factual_robustness(config)
                evaluate_information_integration(config)
            st.success("All evaluations completed!")
            st_rerun()
        else:
            if recalc_noise:
                with st.spinner("Evaluating Noise Robustness..."):
                    evaluate_noise_robustness(config)
                st.success("Noise Robustness evaluation complete!")
                st_rerun()
            if recalc_negative:
                with st.spinner("Evaluating Negative Rejection..."):
                    evaluate_negative_rejection(config)
                st.success("Negative Rejection evaluation complete!")
                st_rerun()
            if recalc_counterfactual:
                with st.spinner("Evaluating Counterfactual Robustness..."):
                    evaluate_factual_robustness(config)
                st.success("Counterfactual Robustness evaluation complete!")
                st_rerun()
            if recalc_integration:
                with st.spinner("Evaluating Information Integration..."):
                    evaluate_information_integration(config)
                st.success("Information Integration evaluation complete!")
                st_rerun()

    st.subheader("Evaluation Results")

    def show_results_table(df, label):
        if df is None or df.empty or (isinstance(df, pd.DataFrame) and all(df.dtypes == object) and len(df.columns) > 0 and df.isnull().values.all()):
            st.warning(f"No {label} results to display.")
        else:
            st.dataframe(df, use_container_width=True)

    with st.expander("Noise Robustness", expanded=True):
        st.markdown(
            """
            **Description:**  
            The experimental result of noise robustness measured by accuracy (%) under different noise ratios.  
            **Noise Robustness** represents the model's ability to maintain accuracy as the proportion of noisy (irrelevant or misleading) documents in the retrieval context increases.
            """
        )
        try:
            noise_df = load_scores_common(Noise_Robustness_DIR, config)
            show_results_table(noise_df, "Noise Robustness")
        except Exception as e:
            st.info(f"Noise Robustness results not generated yet. Error: {e}")

    with st.expander("Negative Rejection", expanded=True):
        st.markdown(
            """
            **Description:**  
            This measures the model's ability to reject invalid or nonsensical queries.  
            **Negative Rejection** evaluates how often the system appropriately refuses to answer when the given query cannot be answered meaningfully based on provided context.
            """
        )
        try:
            rejection_df = load_negative_rejection_scores(config)
            show_results_table(rejection_df, "Negative Rejection")
        except Exception as e:
            st.info(f"Negative Rejection results not generated yet. Error: {e}")

    with st.expander("Counterfactual Robustness", expanded=True):
        st.markdown(
            """
            **Description:**  
            Evaluates a model's ability to handle errors in external knowledge.  
            **Counterfactual Robustness** measures whether the model continues to provide correct or appropriate responses when presented with documents or retrieved facts that contain deliberate errors, misinformation, or conflicting information.
            """
        )
        try:
            counterfactual_df = load_counterfactual_robustness_scores(config)
            show_results_table(counterfactual_df, "Counterfactual Robustness")
        except Exception as e:
            st.info(f"Counterfactual Robustness results not generated yet. Error: {e}")

    with st.expander("Information Integration", expanded=True):
        st.markdown(
            """
            **Description:**  
            The experimental result of information integration measured by accuracy (%) under different noise ratios.  
            **Information Integration** evaluates the model's ability to correctly aggregate or combine information from multiple sources or documents, especially as the amount of noise (irrelevant or distracting material) in the retrieved context increases.
            """
        )
        try:
            integration_df = load_scores_common(Information_Integration_DIR, config)
            show_results_table(integration_df, "Information Integration")
        except Exception as e:
            st.info(f"Information Integration results not generated yet. Error: {e}")

    if st.button("Refresh Results"):
        st_rerun()

    with st.expander("View Live Logs", expanded=False):
        log_placeholder = st.empty()
        if AUTOREFRESH_AVAILABLE:
            st_autorefresh(interval=2000, key="logs_autorefresh")
        log_placeholder.text(get_logs())
        st.caption("Logs update every 2 seconds. For more frequent live logs, install 'streamlit-autorefresh'.")

if __name__ == "__main__":
    config_path = os.path.join(os.path.dirname(__file__), "config.json")
    if not os.path.exists(config_path):
        st.error(f"Config file not found: {config_path}")
        sys.exit(1)
    config = load_config(config_path)
    launch_streamlit_app(config)