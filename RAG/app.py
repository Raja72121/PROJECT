import gradio as gr
import logging
import time
from generator.compute_metrics import get_attributes_text as original_get_attributes_text
from generator.generate_metrics import generate_metrics, retrieve_and_generate_response
from config import AppConfig, ConfigConstants
from generator.initialize_llm import initialize_generation_llm, initialize_validation_llm
from generator.document_utils import get_logs, initialize_logging
from retriever.load_selected_datasets import load_selected_datasets
import matplotlib.pyplot as plt
import io
import numpy as np
import json
import random
from collections import defaultdict


def get_attributes_text(attributes):
    try:
        result_content = attributes.content  # Access the content attribute
        json_start = result_content.find("{")
        json_end = result_content.rfind("}") + 1
        json_str = result_content[json_start:json_end]
        result_json = json.loads(json_str)

        # Extract the required fields from json
        relevance_explanation = result_json.get("relevance_explanation", "N/A")
        all_relevant_sentence_keys = result_json.get("all_relevant_sentence_keys", [])
        overall_supported_explanation = result_json.get("overall_supported_explanation", "N/A")
        overall_supported = result_json.get("overall_supported", "N/A")
        sentence_support_information = result_json.get("sentence_support_information", [])
        all_utilized_sentence_keys = result_json.get("all_utilized_sentence_keys", [])

        # Structured, professional formatting (no emojis)
        attributes_text = "\n===== ATTRIBUTES SUMMARY =====\n"
        attributes_text += f"\n[Relevance Explanation]\n{relevance_explanation}\n"
        attributes_text += f"\n[All Relevant Sentence Keys]\n- " + ", ".join(all_relevant_sentence_keys) + "\n"
        attributes_text += f"\n[Overall Supported Explanation]\n{overall_supported_explanation}\n"
        attributes_text += f"\n[Overall Supported]: {overall_supported}\n"
        attributes_text += f"\n[Sentence Support Information]\n"
        for info in sentence_support_information:
            attributes_text += f"  • Response Sentence Key: {info.get('response_sentence_key', 'N/A')}\n"
            attributes_text += f"    - Explanation: {info.get('explanation', 'N/A')}\n"
            attributes_text += f"    - Supporting Sentence Keys: {', '.join(info.get('supporting_sentence_keys', []))}\n"
            attributes_text += f"    - Fully Supported: {info.get('fully_supported', 'N/A')}\n"
        attributes_text += f"\n[All Utilized Sentence Keys]\n- " + ", ".join(all_utilized_sentence_keys) + "\n"
        attributes_text += "\n============================\n"
        return attributes_text
    except Exception as e:
        logging.error(f"Error extracting attributes: {e}")
        return f"An error occurred while extracting attributes: {e}"


def launch_gradio(config: AppConfig):
    """
    Launch the Gradio app with pre-initialized objects.
    """
    initialize_logging()

    # Always get the latest loaded datasets
    config.detect_loaded_datasets()
    # Initialize session storage for questions
    config.session_questions = []

    def update_logs_periodically():
        while True:
            time.sleep(2)  # Wait for 2 seconds
            yield get_logs()

    def answer_question(query, state):
        try:
            # Ensure vector store is updated before use
            if config.vector_store is None:
                return "Please load a dataset first.", state, "", ""
            # Generate response using the passed objects
            response, source_docs = retrieve_and_generate_response(config.gen_llm, config.vector_store, query)
            # Update state with the response and source documents
            state["query"] = query
            state["response"] = response
            state["source_docs"] = source_docs
            response_text = f"Response from Model ({config.gen_llm.name}) : {response}\n\n"
            # Format only the top 3 retrieved documents for display (no emojis)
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
            # Compute metrics and get adherence value
            attributes, metrics = generate_metrics(config.val_llm, response, source_docs, query, 1)
            adherence_value = None
            if metrics and 'Adherence' in metrics:
                adherence_value = int(bool(metrics['Adherence']))
            # Always store the question asked, with computed adherence if available
            orig_q = None
            for q in getattr(config, 'loaded_dataset_obj', []):
                if q.get('question', '').strip().lower() == query.strip().lower():
                    orig_q = q
                    break
            if orig_q:
                if adherence_value is not None:
                    orig_q['adherence_score'] = adherence_value
                config.session_questions.append(orig_q)
            else:
                # Store at least the question text and computed adherence
                qdict = {"question": query}
                if adherence_value is not None:
                    qdict['adherence_score'] = adherence_value
                config.session_questions.append(qdict)
            # Prepare session questions display
            session_questions_display = ""
            for idx, q in enumerate(config.session_questions, 1):
                label = q.get('adherence_score')
                label_str = f" (adherence={label})" if label is not None else ""
                session_questions_display += f"{idx}. {q.get('question', '')}{label_str}\n"
            return response_text, state, docs_text, session_questions_display
        except Exception as e:
            logging.error(f"Error processing query: {e}")
            return f"An error occurred: {e}", state, "", ""

    def compute_metrics(state):
        try:
            logging.info(f"Computing metrics")

            # Retrieve response and source documents from state
            response = state.get("response", "")
            source_docs = state.get("source_docs", {})
            query = state.get("query", "")

            # Generate metrics using the passed objects
            attributes, metrics = generate_metrics(config.val_llm, response, source_docs, query, 1)

            attributes_text = get_attributes_text(attributes)

            metrics_text = ""
            for key, value in metrics.items():
                if key != 'response':
                    metrics_text += f"{key}: {value}\n"

            # If batch mode, compute and plot ROC curve
            # (Assume batch mode is triggered by a special state flag or add a button for batch eval)
            roc_fig = None
            if hasattr(config, 'batch_eval') and config.batch_eval:
                from generator.compute_rmse_auc_roc_metrics import compute_rmse_auc_roc_metrics
                dataset = config.loaded_dataset_obj  # or however the dataset is stored
                gen_llm = config.gen_llm
                val_llm = config.val_llm
                vector_store = config.vector_store
                num_question = len(dataset) - 1
                _, _, auc, (fpr, tpr, thresholds) = compute_rmse_auc_roc_metrics(gen_llm, val_llm, dataset,
                                                                                 vector_store, num_question)
                if fpr is not None and tpr is not None:
                    fig, ax = plt.subplots()
                    ax.plot(fpr, tpr, label=f'AUC = {auc:.2f}')
                    ax.plot([0, 1], [0, 1], 'k--')
                    ax.set_xlabel('False Positive Rate')
                    ax.set_ylabel('True Positive Rate')
                    ax.set_title('ROC Curve')
                    ax.legend(loc='lower right')
                    roc_fig = fig
            return attributes_text, metrics_text, roc_fig
        except Exception as e:
            logging.error(f"Error computing metrics: {e}")
            return f"An error occurred: {e}", "", None

    def reinitialize_llm(model_type, model_name):
        """Reinitialize the specified LLM (generation or validation) and return updated model info."""
        if model_name.strip():  # Only update if input is not empty
            if model_type == "generation":
                config.gen_llm = initialize_generation_llm(model_name)
            elif model_type == "validation":
                config.val_llm = initialize_validation_llm(model_name)

        return get_updated_model_info()

    def get_updated_model_info():
        loaded_datasets_str = ", ".join(config.loaded_datasets) if config.loaded_datasets else "None"
        """Generate and return the updated model information string."""
        return (
            f"Embedding Model: {ConfigConstants.EMBEDDING_MODEL_NAME}\n"
            f"Generation LLM: {config.gen_llm.name if hasattr(config.gen_llm, 'name') else 'Unknown'}\n"
            f"Re-ranking LLM: {ConfigConstants.RE_RANKER_MODEL_NAME}\n"
            f"Validation LLM: {config.val_llm.name if hasattr(config.val_llm, 'name') else 'Unknown'}\n"
            f"Loaded Datasets: {loaded_datasets_str}\n"
        )

    # Redefine run_batch_evaluation to use selected datasets
    def run_batch_evaluation(num_questions):
        try:
            # Use only questions with ground truth from the loaded dataset
            dataset = getattr(config, 'loaded_dataset_obj', None)
            if not dataset or len(dataset) == 0:
                return "No dataset loaded. Please load a dataset first.", None
            n = int(num_questions)
            # Group questions by dataset_name
            grouped = defaultdict(list)
            for q in dataset:
                if all(k in q for k in ('relevance_score', 'utilization_score', 'adherence_score')):
                    grouped[q.get('dataset_name', 'unknown')].append(q)
            datasets = list(grouped.keys())
            if not datasets:
                return "No questions with ground truth available in the loaded dataset.", None
            per_dataset = max(1, n // len(datasets))
            selected_questions = []
            leftovers = []
            for ds in datasets:
                qs = grouped[ds]
                if len(qs) <= per_dataset:
                    selected_questions.extend(qs)
                else:
                    import random
                    selected = random.sample(qs, per_dataset)
                    selected_questions.extend(selected)
                    leftovers.extend([q for q in qs if q not in selected])
            # Fill remaining slots from leftovers
            remaining = n - len(selected_questions)
            if remaining > 0 and leftovers:
                import random
                selected_questions.extend(random.sample(leftovers, min(remaining, len(leftovers))))
            # If still not enough, fill from any remaining questions
            if len(selected_questions) < n:
                all_remaining = [q for ds in datasets for q in grouped[ds] if q not in selected_questions]
                if all_remaining:
                    selected_questions.extend(all_remaining[:n - len(selected_questions)])
            # Truncate to exactly n
            selected_questions = selected_questions[:n]
            # Check and report class balance
            positives = sum(1 for q in selected_questions if q.get('adherence_score') == 1)
            negatives = sum(1 for q in selected_questions if q.get('adherence_score') == 0)
            class_balance_info = f"Class balance in batch: Positives (adherence=1): {positives}, Negatives (adherence=0): {negatives}\n"
            if positives == 0 or negatives == 0:
                return class_balance_info + "Cannot compute ROC curve: only one class present in batch.", None
            # Now run batch evaluation on selected_questions
            from generator.compute_rmse_auc_roc_metrics import compute_rmse_auc_roc_metrics
            gen_llm = config.gen_llm
            val_llm = config.val_llm
            vector_store = config.vector_store
            relevance_rmse, utilization_rmse, auc, (fpr, tpr, thresholds) = compute_rmse_auc_roc_metrics(
                gen_llm, val_llm, selected_questions, vector_store, len(selected_questions) - 1)
            metrics_text = f"Batch Evaluation (N={len(selected_questions)}):\nRelevance RMSE: {relevance_rmse}\nUtilization RMSE: {utilization_rmse}\nAUC-ROC: {auc}"
            roc_fig = None
            if fpr is not None and tpr is not None:
                fig, ax = plt.subplots()
                ax.plot(fpr, tpr, label=f'AUC = {auc:.2f}')
                ax.plot([0, 1], [0, 1], 'k--')
                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                ax.set_title('ROC Curve')
                ax.legend(loc='lower right')
                roc_fig = fig
            return class_balance_info + metrics_text, roc_fig
        except Exception as e:
            logging.error(f"Error in batch evaluation: {e}")
            return f"An error occurred during batch evaluation: {e}", None

    # Wrappers for event listeners
    def reinitialize_gen_llm(gen_llm_name):
        return reinitialize_llm("generation", gen_llm_name)

    def reinitialize_val_llm(val_llm_name):
        return reinitialize_llm("validation", val_llm_name)

    # Function to update query input when a question is selected from the dropdown
    def update_query_input(selected_question):
        return selected_question

    # Define Gradio Blocks layout
    with gr.Blocks() as interface:
        interface.title = "Real Time RAG Pipeline Q&A"
        gr.Markdown("""
            # Real Time RAG Pipeline Q&A
            **Team - 15** 
            """)
        # Model Configuration
        with gr.Accordion("System Information", open=False):
            with gr.Accordion("DataSet", open=False):
                with gr.Row():
                    dataset_selector = gr.CheckboxGroup(ConfigConstants.DATA_SET_NAMES, label="Select Datasets to Load")
                    load_button = gr.Button("Load", scale=0)

            with gr.Row():
                # Column for Generation Model Dropdown
                with gr.Column(scale=1):
                    new_gen_llm_input = gr.Dropdown(
                        label="Generation Model",
                        choices=ConfigConstants.GENERATION_MODELS,
                        value=ConfigConstants.GENERATION_MODELS[0] if ConfigConstants.GENERATION_MODELS else None,
                        interactive=True,
                        info="Select the generative model for response generation."
                    )

                # Column for Validation Model Dropdown
                with gr.Column(scale=1):
                    new_val_llm_input = gr.Dropdown(
                        label="Validation Model",
                        choices=ConfigConstants.VALIDATION_MODELS,
                        value=ConfigConstants.VALIDATION_MODELS[0] if ConfigConstants.VALIDATION_MODELS else None,
                        interactive=True,
                        info="Select the model for validating the response quality."
                    )

                # Column for Model Information
                with gr.Column(scale=2):
                    model_info_display = gr.Textbox(
                        value=get_updated_model_info(),  # Use the helper function
                        label="Model Configuration",
                        interactive=False,  # Read-only textbox
                        lines=5
                    )

        # Query Section
        gr.Markdown("Ask a question and get a response with metrics calculated from the RAG pipeline.")
        all_questions = [
            "Does the ignition button have multiple modes?",
            "Why does the other instance of my multi-instance qmgr seem to hang after a failover? Queue manager will not start after failover.",
            "Is one party required to deposit its source code into escrow with a third party, which can be released to the counterparty upon the occurrence of certain events (bankruptcy,  insolvency, etc.)?",
            "Explain the concept of blockchain.",
            "What is the capital of France?",
            "Do Surface Porosity and Pore Size Influence Mechanical Properties and Cellular Response to PEEK??",
            "How does a vaccine work?",
            "Tell me the step-by-step instruction for front-door installation.",
            "What are the risk factors for heart disease?",
            "What is the % change in total property and equipment from 2018 to 2019?",
            # Add more questions as needed
        ]

        # Subset of questions to display as examples
        example_questions = [
            "When was the first case of COVID-19 identified?",
            "What are the ages of the patients in this study?",
            "Why cant I load and AEL when using IE 11 JRE 8 Application Blocked by Java Security",
            "Explain the concept of blockchain.",
            "What is the capital of France?",
            "What was the change in Current deferred income?"
        ]
        with gr.Row():
            with gr.Column():
                with gr.Row():
                    query_input = gr.Textbox(
                        label="Ask a question ",
                        placeholder="Type your query here",
                        lines=2
                    )
                with gr.Row():
                    submit_button = gr.Button("Submit", variant="primary", scale=0)
                    clear_query_button = gr.Button("Clear", scale=0)
            # Removed the examples and dropdown column

        # Response and Metrics
        with gr.Row():
            answer_output = gr.Textbox(label="Response", placeholder="Response will appear here", lines=2)
        # Add retrieved documents display below the response
        with gr.Accordion("Retrieved Documents", open=False):
            retrieved_docs_output = gr.Textbox(label="Retrieved Documents",
                                               placeholder="Retrieved documents will appear here", lines=10)
        with gr.Row():
            compute_metrics_button = gr.Button("Compute metrics", variant="primary", scale=0)
            attr_output = gr.Textbox(label="Attributes", placeholder="Attributes will appear here")
            metrics_output = gr.Textbox(label="Metrics (Single Query)", placeholder="Metrics will appear here")
        # Dedicated Batch Evaluation Section (no dataset selector)
        with gr.Accordion("Batch Evaluation", open=False):
            with gr.Row():
                batch_num_input = gr.Number(label="Number of Questions for Batch Evaluation", value=10, precision=0)
                run_batch_button = gr.Button("Run Batch Evaluation", variant="secondary")
            with gr.Row():
                batch_metrics_output = gr.Textbox(label="Batch Evaluation Metrics",
                                                  placeholder="Batch metrics will appear here")
            with gr.Row():
                roc_plot = gr.Plot(label="AUC-ROC Curve (Batch)")

        # State to store response and source documents
        state = gr.State(value={"query": "", "response": "", "source_docs": {}})

        # Pass config to update vector store
        load_button.click(lambda datasets: (load_selected_datasets(datasets, config),
                                            setattr(config, 'session_questions', [])) and get_updated_model_info(),
                          inputs=dataset_selector, outputs=model_info_display)
        # Attach event listeners to update model info on change
        new_gen_llm_input.change(reinitialize_gen_llm, inputs=new_gen_llm_input, outputs=model_info_display)
        new_val_llm_input.change(reinitialize_val_llm, inputs=new_val_llm_input, outputs=model_info_display)

        # Define button actions
        submit_button.click(
            fn=answer_question,
            inputs=[query_input, state],
            outputs=[answer_output, state, retrieved_docs_output]
        )
        clear_query_button.click(fn=lambda: "", outputs=[query_input])  # Clear query input
        compute_metrics_button.click(
            fn=compute_metrics,
            inputs=[state],
            outputs=[attr_output, metrics_output, roc_plot]
        )
        run_batch_button.click(
            fn=run_batch_evaluation,
            inputs=[batch_num_input],
            outputs=[batch_metrics_output, roc_plot]
        )

        # Section to display logs
        with gr.Accordion("View Live Logs", open=False):
            with gr.Row():
                log_section = gr.Textbox(label="Logs", interactive=False, visible=True, lines=10,
                                         every=2)  # Log section

        # Update UI when logs_state changes
        interface.queue()
        interface.load(update_logs_periodically, outputs=log_section)
        interface.load(get_updated_model_info, outputs=model_info_display)
        interface.launch(share=False, inbrowser=True)
    interface.launch()