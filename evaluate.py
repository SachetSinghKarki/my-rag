import os
import requests
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from ragas.llms import llm_factory
# from ragas.embeddings import embedding_factory
# from ragas.embeddings import HuggingfaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.run_config import RunConfig
from openai import AsyncOpenAI

# load env variables from .env
load_dotenv()

# 1. Our 10 questions and their correct answers
data = {
    "question": [
        "What is the policy number?",
        "Who is the policyholder?",
        "What are the policy's effective and expiration dates?",
        "What type of insurance policy is this, and what kind of loss does it cover?",
        "How long is the benefit period after an injury?",
        "What is the policy's deductible amount?",
        "What is the maximum benefit amount stated in the Schedule of Benefits?",
        "Which students are eligible persons under this policy?",
        "Within how many days must written notice of a claim be given after a covered loss occurs or begins?",
        "What is the minimum grace period for each premium due after the first premium due date?"
    ],

    "ground_truth": [
        "US151741",
        "School District of Hillsborough County.",
        "The policy effective date is August 1, 2013, and the policy expiration date is August 1, 2014.",
        "It is a Blanket Benefits Accident Only Policy. It pays benefits for specific losses resulting from accidents only; benefits are not payable for losses due to sickness.",
        "One year from the date of injury, provided that care continues to be medically necessary.",
        "$0.00.",
        "$25,000.00.",
        "Students whose names are on file with the Company and who are eligible students of the Policyholder's Day Care, Summer, and Community Based Training Program while participating in sponsored and supervised activities.",
        "Within 30 days after the covered loss occurs or begins, or as soon as reasonably possible.",
        "A grace period of not less than 31 days is granted for each premium due after the first premium due date."
    ],

    # These two lists will be filled by our RAG application
    "answer": [],
    "contexts": []
}

# Connect to the deployed rag application in render
RENDER_URL = "https://my-rag-1-0.onrender.com/ask"

# ask our rag application all 10 questions
for question in data["question"]:
    response = requests.post(
        RENDER_URL,
        json={"question": question},
        timeout=120
    )
    response.raise_for_status()

    result = response.json()

    data["answer"].append(result["answer"])
    data["contexts"].append(result["sources"])


for i in range(len(data["question"])):
    print("\nQUESTION:", data["question"][i])
    print("EXPECTED:", data["ground_truth"][i])
    print("GENERATED:", data["answer"][i])
    print("RETRIEVED CONTEXT:", data["contexts"][i])

# 3. Setup Gemini as AI judge via OpenAI-compatible endpoint
# This avoids known issues with the google-genai SDK and instructor
client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

judge_llm = llm_factory(
    model="gemini-3.5-flash-lite",
    client=client
)

# 4. Setup MiniLM as the embedding model for evaluation (local, no API key)
# judge_embeddings = embedding_factory(
#     "huggingface",
#     model="sentence-transformers/all-MiniLM-L6-v2"
# )


judge_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 5. Convert python dictionary into ragas dataset
dataset = Dataset.from_dict(data)

# 6. Configure how ragas works
run_config = RunConfig(
    max_workers=1,
    timeout=120
)

# 7. Evaluate our rag application using legacy metrics
result = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy],
    llm=judge_llm,
    embeddings=judge_embeddings,
    run_config=run_config
)

# 8. Print the evaluation scores
print(result)