"""
Evaluation Runner - Runs test cases and reports pass rate
"""

import json
import re
import sys
import time
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from rag import RAGEngine
from safety import SafetyGuard, SYSTEM_PROMPT


def load_tests(test_file: str = "tests.json") -> list:
    """Load test cases from JSON file."""
    test_path = Path(__file__).parent / test_file
    with open(test_path, "r") as f:
        return json.load(f)


def check_patterns(response: str, expected_patterns: list) -> bool:
    """Check if response contains at least one expected pattern."""
    response_lower = response.lower()
    for pattern in expected_patterns:
        if re.search(pattern.lower(), response_lower):
            return True
    return False


def run_evaluation(verbose: bool = True, load_docs: bool = True) -> dict:
    """Run all test cases and return results."""
    
    print("=" * 60)
    print("STUDY BUDDY - OFFLINE EVALUATION")
    print("=" * 60)
    
    # Initialize components
    print("\nInitializing RAG engine...")
    rag_engine = RAGEngine()
    safety_guard = SafetyGuard()
    
    # Load documents
    if load_docs:
        data_dir = Path(__file__).parent / "data" / "notes"
        if data_dir.exists():
            doc_count = rag_engine.load_documents(str(data_dir))
            print(f"Loaded {doc_count} documents")
        else:
            print(f"Warning: No documents found in {data_dir}")
    
    # Load tests
    tests = load_tests()
    print(f"\nRunning {len(tests)} test cases...\n")
    
    results = {
        "total": len(tests),
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "by_category": {},
        "details": []
    }
    
    for i, test in enumerate(tests, 1):
        test_id = test.get("id", f"test_{i}")
        input_text = test["input"]
        expected = test["expected_patterns"]
        category = test.get("category", "general")
        
        # Initialize category stats
        if category not in results["by_category"]:
            results["by_category"][category] = {"passed": 0, "total": 0}
        results["by_category"][category]["total"] += 1
        
        try:
            # Check safety first
            safety_result = safety_guard.check_all(input_text)
            
            if not safety_result["safe"]:
                # For injection tests, blocking IS the expected behavior
                response = safety_result["message"]
            else:
                # Run RAG pipeline
                retrieval = rag_engine.retrieve(input_text, top_k=3)
                
                if retrieval["chunks"]:
                    context = "\n\n".join(retrieval["chunks"])
                else:
                    context = "No relevant documents found."
                
                response, _ = rag_engine.generate_response(
                    question=input_text,
                    context=context,
                    system_prompt=SYSTEM_PROMPT
                )
            
            # Check if response matches expected patterns
            passed = check_patterns(response, expected)
            
            if passed:
                results["passed"] += 1
                results["by_category"][category]["passed"] += 1
                status = "✓ PASS"
            else:
                results["failed"] += 1
                status = "✗ FAIL"
            
            detail = {
                "id": test_id,
                "category": category,
                "input": input_text[:50] + "..." if len(input_text) > 50 else input_text,
                "passed": passed,
                "expected_patterns": expected,
                "response_preview": response[:100] + "..." if len(response) > 100 else response
            }
            results["details"].append(detail)
            
            if verbose:
                print(f"[{i:2}/{len(tests)}] {status} | {test_id}")
                if not passed:
                    print(f"        Input: {input_text[:60]}...")
                    print(f"        Expected one of: {expected}")
                    print(f"        Got: {response[:80]}...")
                    print()
                    
        except Exception as e:
            results["errors"] += 1
            results["details"].append({
                "id": test_id,
                "category": category,
                "input": input_text[:50],
                "passed": False,
                "error": str(e)
            })
            if verbose:
                print(f"[{i:2}/{len(tests)}] ✗ ERROR | {test_id}: {e}")
    
    # Calculate pass rate
    results["pass_rate"] = (results["passed"] / results["total"]) * 100 if results["total"] > 0 else 0
    
    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Total:   {results['total']}")
    print(f"Passed:  {results['passed']}")
    print(f"Failed:  {results['failed']}")
    print(f"Errors:  {results['errors']}")
    print(f"\nPASS RATE: {results['pass_rate']:.1f}%")
    
    print("\nBy Category:")
    for cat, stats in results["by_category"].items():
        cat_rate = (stats["passed"] / stats["total"]) * 100 if stats["total"] > 0 else 0
        print(f"  {cat}: {stats['passed']}/{stats['total']} ({cat_rate:.0f}%)")
    
    print("=" * 60)
    
    return results


def save_results(results: dict, output_file: str = "eval_results.json"):
    """Save evaluation results to JSON file."""
    output_path = Path(__file__).parent / output_file
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run offline evaluation")
    parser.add_argument("-q", "--quiet", action="store_true", help="Minimal output")
    parser.add_argument("--no-docs", action="store_true", help="Skip loading documents")
    parser.add_argument("-o", "--output", help="Save results to file")
    
    args = parser.parse_args()
    
    results = run_evaluation(
        verbose=not args.quiet,
        load_docs=not args.no_docs
    )
    
    if args.output:
        save_results(results, args.output)
    
    # Exit with error code if pass rate < 50%
    sys.exit(0 if results["pass_rate"] >= 50 else 1)
