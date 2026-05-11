"""
evaluation/evaluate.py - 20-question evaluation suite with accuracy scoring
Usage: python evaluation/evaluate.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import json
from datetime import datetime
from typing import List, Dict

from src.retrieval import load_vector_store
from src.generation import generate_response
from config.config import VECTOR_STORE_PATH

# ── 20-Question Test Set ──────────────────────────────────────────────────────
# Format: {question, expected_keywords (any match = pass), source_doc}
TEST_SET: List[Dict] = [
    # Employment Contract (8 questions)
    {
        "id": 1, "doc": "employment_contract.txt",
        "question": "How many days of paid vacation is an employee entitled to annually?",
        "expected_keywords": ["15", "fifteen", "vacation"],
        "category": "Benefits"
    },
    {
        "id": 2, "doc": "employment_contract.txt",
        "question": "What is the notice period required for contract termination?",
        "expected_keywords": ["30 days", "thirty days", "written notice"],
        "category": "Termination"
    },
    {
        "id": 3, "doc": "employment_contract.txt",
        "question": "How long does the non-compete clause last after termination?",
        "expected_keywords": ["12 months", "twelve months", "one year"],
        "category": "Non-compete"
    },
    {
        "id": 4, "doc": "employment_contract.txt",
        "question": "Who owns intellectual property created by an employee during their employment?",
        "expected_keywords": ["company", "employer", "exclusive property"],
        "category": "IP Rights"
    },
    {
        "id": 5, "doc": "employment_contract.txt",
        "question": "How long after termination does the non-solicitation restriction last?",
        "expected_keywords": ["24 months", "24", "two years"],
        "category": "Non-solicitation"
    },
    {
        "id": 6, "doc": "employment_contract.txt",
        "question": "Within how many days must an employee return company property after termination?",
        "expected_keywords": ["5 business days", "five business days"],
        "category": "Offboarding"
    },
    {
        "id": 7, "doc": "employment_contract.txt",
        "question": "What is the governing law for disputes under the employment contract?",
        "expected_keywords": ["Delaware", "State of Delaware"],
        "category": "Legal"
    },
    {
        "id": 8, "doc": "employment_contract.txt",
        "question": "Can an employee work for another employer without permission?",
        "expected_keywords": ["no", "written consent", "prior written consent"],
        "category": "Duties"
    },

    # Privacy Policy (6 questions)
    {
        "id": 9, "doc": "privacy_policy.txt",
        "question": "How long after account termination is personal data deleted?",
        "expected_keywords": ["90 days", "ninety"],
        "category": "Data Retention"
    },
    {
        "id": 10, "doc": "privacy_policy.txt",
        "question": "What encryption standard is used for data at rest?",
        "expected_keywords": ["AES-256", "AES 256"],
        "category": "Security"
    },
    {
        "id": 11, "doc": "privacy_policy.txt",
        "question": "Within how many hours must users be notified after a data breach?",
        "expected_keywords": ["72 hours", "seventy-two"],
        "category": "Breach Notification"
    },
    {
        "id": 12, "doc": "privacy_policy.txt",
        "question": "Does the company sell personal data to third parties?",
        "expected_keywords": ["no", "does not sell", "never"],
        "category": "Data Sharing"
    },
    {
        "id": 13, "doc": "privacy_policy.txt",
        "question": "What email should I contact to exercise my data privacy rights?",
        "expected_keywords": ["privacy@legaltech.com"],
        "category": "User Rights"
    },
    {
        "id": 14, "doc": "privacy_policy.txt",
        "question": "How often are third-party security audits conducted?",
        "expected_keywords": ["annual", "annually", "yearly"],
        "category": "Security"
    },

    # Terms & Conditions (6 questions)
    {
        "id": 15, "doc": "terms_and_conditions.txt",
        "question": "What is the monthly price of the Professional Plan?",
        "expected_keywords": ["$299", "299"],
        "category": "Pricing"
    },
    {
        "id": 16, "doc": "terms_and_conditions.txt",
        "question": "How many days before renewal must a subscription be cancelled?",
        "expected_keywords": ["7 days", "seven days"],
        "category": "Cancellation"
    },
    {
        "id": 17, "doc": "terms_and_conditions.txt",
        "question": "What uptime percentage is guaranteed under the SLA for Professional plans?",
        "expected_keywords": ["99.5%", "99.5"],
        "category": "SLA"
    },
    {
        "id": 18, "doc": "terms_and_conditions.txt",
        "question": "How many days after termination do users have to export their data?",
        "expected_keywords": ["30 days", "thirty days"],
        "category": "Offboarding"
    },
    {
        "id": 19, "doc": "terms_and_conditions.txt",
        "question": "What discount is available for annual billing?",
        "expected_keywords": ["20%", "twenty percent"],
        "category": "Pricing"
    },
    {
        "id": 20, "doc": "terms_and_conditions.txt",
        "question": "Which plan includes API access?",
        "expected_keywords": ["Professional", "professional plan"],
        "category": "Plans"
    },
]


def evaluate_response(response: str, expected_keywords: List[str]) -> bool:
    """Check if any expected keyword appears in the response (case-insensitive)."""
    response_lower = response.lower()
    return any(kw.lower() in response_lower for kw in expected_keywords)


def run_evaluation():
    print("\n" + "=" * 60)
    print("📊 LEGAL RAG CHATBOT — EVALUATION REPORT")
    print(f"   Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)

    # Load vector store
    vectorstore = load_vector_store(VECTOR_STORE_PATH)
    if not vectorstore:
        print("❌ Vector store not found. Run build_index.py first.")
        return

    results = []
    correct = 0
    categories = {}

    for i, test in enumerate(TEST_SET, 1):
        print(f"\n[{i:02d}/20] Q: {test['question'][:70]}...")

        try:
            answer, citations, _ = generate_response(
                query=test["question"],
                vectorstore=vectorstore,
                chat_history=[],
            )

            passed = evaluate_response(answer, test["expected_keywords"])
            status = "✅ PASS" if passed else "❌ FAIL"
            if passed:
                correct += 1

            # Category tracking
            cat = test["category"]
            if cat not in categories:
                categories[cat] = {"pass": 0, "fail": 0}
            categories[cat]["pass" if passed else "fail"] += 1

            print(f"     {status} | Expected: {test['expected_keywords']}")
            print(f"     Answer snippet: {answer[:120]}...")

            results.append({
                "id": test["id"],
                "question": test["question"],
                "category": cat,
                "source_doc": test["doc"],
                "expected_keywords": test["expected_keywords"],
                "answer": answer,
                "citations": citations,
                "passed": passed,
            })

        except Exception as e:
            print(f"     ❌ ERROR: {e}")
            results.append({
                "id": test["id"],
                "question": test["question"],
                "category": test["category"],
                "source_doc": test["doc"],
                "expected_keywords": test["expected_keywords"],
                "answer": f"ERROR: {e}",
                "citations": "",
                "passed": False,
            })

    # ── Summary ───────────────────────────────────────────────────────────────
    accuracy = (correct / len(TEST_SET)) * 100
    print("\n" + "=" * 60)
    print("📈 RESULTS SUMMARY")
    print("=" * 60)
    print(f"   Total Questions : {len(TEST_SET)}")
    print(f"   Correct         : {correct}")
    print(f"   Incorrect       : {len(TEST_SET) - correct}")
    print(f"   Accuracy        : {accuracy:.1f}%")
    print("\n   By Category:")
    for cat, stats in sorted(categories.items()):
        total_cat = stats["pass"] + stats["fail"]
        cat_acc = (stats["pass"] / total_cat) * 100
        bar = "█" * stats["pass"] + "░" * stats["fail"]
        print(f"     {cat:<20} {bar}  {stats['pass']}/{total_cat} ({cat_acc:.0f}%)")
    print("=" * 60)

    # Save JSON report
    report = {
        "metadata": {
            "date": datetime.now().isoformat(),
            "total_questions": len(TEST_SET),
            "correct": correct,
            "accuracy_pct": round(accuracy, 2),
        },
        "results": results,
        "category_breakdown": categories,
    }

    report_path = os.path.join(os.path.dirname(__file__), "evaluation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n   📄 Full report saved: {report_path}")

    return report


if __name__ == "__main__":
    run_evaluation()
