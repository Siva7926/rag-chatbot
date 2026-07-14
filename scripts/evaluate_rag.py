import os
import json
from pathlib import Path
from dotenv import load_dotenv
from app.services.rag_service import RAGService
from app.core.logging import setup_logging, get_logger

# Load environmental configurations
load_dotenv()
setup_logging()
logger = get_logger("evaluate_rag")

def run_evaluation() -> None:
    """
    Constructs a synthetic evaluation database and executes evaluation metrics using RAGAS.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "mock_key_for_testing":
        logger.error("Please configure a valid OPENAI_API_KEY in your .env file to run RAGAS/DeepEval evaluations.")
        return
        
    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevance, context_precision, context_recall
        from datasets import Dataset
    except ImportError:
        logger.error("Required libraries 'ragas' or 'datasets' are missing. Install them using 'pip install ragas datasets' to proceed.")
        return
        
    logger.info("Initializing RAG service backend for evaluation run...")
    rag_service = RAGService()
    
    # Define validation queries and expected ground truth references
    test_questions = [
        {
            "question": "What are the allowed file formats in the chatbot?",
            "ground_truth": "The chatbot supports PDF, DOCX, TXT, MD, and CSV file formats."
        },
        {
            "question": "Which framework is used for building the frontend of this application?",
            "ground_truth": "Streamlit is used to build the premium dark-themed user interface frontend."
        }
    ]
    
    dataset_dict = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }
    
    logger.info("Starting text retrieval and question generation iterations...")
    for item in test_questions:
        q = item["question"]
        gt = item["ground_truth"]
        
        # Execute query against RAG pipeline
        res = rag_service.chat_sync(question=q, chat_history=[])
        
        # Retrieve context chunk lists
        docs = rag_service.retriever.retrieve(query=q)
        contexts = [doc.page_content for doc in docs]
        
        dataset_dict["question"].append(q)
        dataset_dict["answer"].append(res["answer"])
        # Ragas expects context chunks as List[str] inside the contexts column
        dataset_dict["contexts"].append(contexts if contexts else ["No context retrieved"])
        dataset_dict["ground_truth"].append(gt)
        
    # Build HuggingFace dataset format required by Ragas
    dataset = Dataset.from_dict(dataset_dict)
    
    logger.info("Initiating RAGAS metrics calculations...")
    try:
        result = evaluate(
            dataset=dataset,
            metrics=[
                faithfulness,
                answer_relevance,
                context_precision,
                context_recall
            ]
        )
        
        print("\n" + "="*50)
        print("RAGAS EVALUATION METRICS REPORT")
        print("="*50)
        for metric_name, score in result.items():
            print(f"{metric_name.replace('_', ' ').title()}: {score:.4f}")
        print("="*50 + "\n")
        
        # Write results report output
        output_path = Path("data/evaluation_results.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(result, f, indent=4)
        logger.info(f"Evaluation report file saved to: {output_path.resolve()}")
    except Exception as e:
        logger.error(f"RAGAS evaluation failed: {e}")

if __name__ == "__main__":
    run_evaluation()
