from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import logging

QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "You are a helpful assistant. Use ONLY the following context to answer the question. "
        "If the answer is not in the context, say you don't know.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer in a natural, step-by-step way if needed, but do NOT use <think> or any similar tags in your answer."
    ),
)

def generate_response(llm, vector_store, question, relevant_docs):
    # Create a retrieval-based question-answering chain using the relevant documents
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(),
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_PROMPT}
    )
    try:
        # Log the question and retrieved docs
        logging.info(f"Question: {question}")
        docs_text = ""
        for i, doc in enumerate(relevant_docs[:3]):
            content = getattr(doc, 'page_content', str(doc))
            meta = getattr(doc, 'metadata', {})
            docs_text += f"\nDocument {i+1}\n----------------------\n{content}\n"
            if meta:
                docs_text += f"Metadata: {meta}\n"
            docs_text += "\n"
        logging.info(f"Retrieved docs: {docs_text}")
        result = qa_chain.invoke(question, documents=relevant_docs)
        response = result['result']
        source_docs = result['source_documents']
        logging.info(f"Model response: {response}")
        return response, source_docs
    except Exception as e:
        logging.error(f"Error during QA chain invocation: {e}")
        raise e
    