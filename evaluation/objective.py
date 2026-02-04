"""
Objective evaluation methods for automated scoring.

Handles:
- Math answer verification
- Code execution and test case evaluation
- Factual accuracy checking against reference
- Constraint adherence (format, length, required fields)
"""

import re
import subprocess
import tempfile
import json
from dataclasses import dataclass
from typing import Any
from pathlib import Path


@dataclass
class EvaluationResult:
    """Result of an objective evaluation."""
    score: float  # 0.0 to 1.0
    passed: bool
    details: dict[str, Any]
    errors: list[str]


def extract_numbers(text: str) -> list[float]:
    """Extract all numbers from text."""
    # Match integers and floats, including negative
    pattern = r'-?\d+\.?\d*'
    matches = re.findall(pattern, text)
    numbers = []
    for m in matches:
        try:
            numbers.append(float(m))
        except ValueError:
            continue
    return numbers


def evaluate_math_answer(
    response: str,
    expected: float | int,
    tolerance: float = 0.01
) -> EvaluationResult:
    """
    Evaluate a math response against expected numeric answer.
    
    Args:
        response: Model's response text
        expected: Expected numeric answer
        tolerance: Relative tolerance for floating point comparison
    """
    numbers = extract_numbers(response)
    
    if not numbers:
        return EvaluationResult(
            score=0.0,
            passed=False,
            details={"expected": expected, "found_numbers": []},
            errors=["No numbers found in response"],
        )
    
    # Check if any number matches the expected value
    expected_float = float(expected)
    matches = []
    
    for num in numbers:
        if abs(expected_float) < 1e-10:
            # For zero, use absolute tolerance
            is_match = abs(num) < tolerance
        else:
            # Relative tolerance
            is_match = abs(num - expected_float) / abs(expected_float) < tolerance
        
        if is_match:
            matches.append(num)
    
    passed = len(matches) > 0
    
    # Score: 1.0 if correct, 0.0 if not
    # Could add partial credit for close answers
    score = 1.0 if passed else 0.0
    
    return EvaluationResult(
        score=score,
        passed=passed,
        details={
            "expected": expected,
            "found_numbers": numbers,
            "matches": matches,
        },
        errors=[],
    )


def extract_code_block(response: str, language: str = "python") -> str | None:
    """Extract code block from markdown-formatted response."""
    # Try to find fenced code block
    patterns = [
        rf"```{language}\n(.*?)```",
        rf"```{language.lower()}\n(.*?)```",
        r"```\n(.*?)```",
        rf"```{language}(.*?)```",
    ]
    
    for pattern in patterns:
        match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
    
    # If no code block, try to find function definition
    func_match = re.search(r"(def \w+.*?)(?=\n\n|\Z)", response, re.DOTALL)
    if func_match:
        return func_match.group(1).strip()
    
    return None


def evaluate_code_output(
    response: str,
    test_cases: list[dict],
    function_name: str,
    language: str = "python",
    timeout: int = 10
) -> EvaluationResult:
    """
    Evaluate code by running test cases.
    
    Args:
        response: Model's response containing code
        test_cases: List of {"input": ..., "expected": ...} dicts
        function_name: Name of the function to test
        language: Programming language
        timeout: Execution timeout in seconds
    """
    if language != "python":
        return EvaluationResult(
            score=0.0,
            passed=False,
            details={},
            errors=[f"Language {language} not supported"],
        )
    
    # Extract code
    code = extract_code_block(response, language)
    if not code:
        # Try using the entire response as code
        code = response
    
    # Run tests
    passed_tests = 0
    total_tests = len(test_cases)
    test_results = []
    errors = []
    
    for i, test in enumerate(test_cases):
        test_input = test["input"]
        expected = test["expected"]
        
        # Build test script
        if isinstance(test_input, dict):
            # Named arguments
            call = f"{function_name}(**{json.dumps(test_input)})"
        else:
            # Single positional argument
            call = f"{function_name}({json.dumps(test_input)})"
        
        test_script = f"""
{code}

import json
result = {call}
print(json.dumps(result))
"""
        
        try:
            # Execute in subprocess for safety
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(test_script)
                f.flush()
                
                result = subprocess.run(
                    ['python', f.name],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            
            if result.returncode != 0:
                test_results.append({
                    "test_index": i,
                    "passed": False,
                    "error": result.stderr[:500],
                })
                errors.append(f"Test {i}: Runtime error")
                continue
            
            # Parse output
            try:
                actual = json.loads(result.stdout.strip())
            except json.JSONDecodeError:
                actual = result.stdout.strip()
            
            # Compare
            test_passed = actual == expected
            if test_passed:
                passed_tests += 1
            
            test_results.append({
                "test_index": i,
                "passed": test_passed,
                "expected": expected,
                "actual": actual,
            })
            
        except subprocess.TimeoutExpired:
            test_results.append({
                "test_index": i,
                "passed": False,
                "error": "Timeout",
            })
            errors.append(f"Test {i}: Timeout")
        
        except Exception as e:
            test_results.append({
                "test_index": i,
                "passed": False,
                "error": str(e)[:200],
            })
            errors.append(f"Test {i}: {str(e)[:100]}")
    
    score = passed_tests / total_tests if total_tests > 0 else 0.0
    
    return EvaluationResult(
        score=score,
        passed=passed_tests == total_tests,
        details={
            "passed_tests": passed_tests,
            "total_tests": total_tests,
            "test_results": test_results,
        },
        errors=errors,
    )


def evaluate_factual_accuracy(
    response: str,
    key_points: list[str],
    case_sensitive: bool = False
) -> EvaluationResult:
    """
    Evaluate factual accuracy by checking for key points.
    
    Args:
        response: Model's response
        key_points: List of key facts that should be mentioned
        case_sensitive: Whether matching is case-sensitive
    """
    if not case_sensitive:
        response_lower = response.lower()
    else:
        response_lower = response
    
    found_points = []
    missing_points = []
    
    for point in key_points:
        # Simple substring matching
        # In production, use semantic similarity
        check_point = point if case_sensitive else point.lower()
        
        # Check for key terms from the point
        key_terms = [t for t in check_point.split() if len(t) > 3]
        matches = sum(1 for term in key_terms if term in response_lower)
        
        # Consider point found if majority of key terms present
        if matches >= len(key_terms) * 0.5:
            found_points.append(point)
        else:
            missing_points.append(point)
    
    score = len(found_points) / len(key_points) if key_points else 1.0
    
    return EvaluationResult(
        score=score,
        passed=score >= 0.8,  # 80% threshold
        details={
            "found_points": found_points,
            "missing_points": missing_points,
            "coverage": f"{len(found_points)}/{len(key_points)}",
        },
        errors=[],
    )


def evaluate_constraint_adherence(
    response: str,
    constraints: dict[str, Any]
) -> EvaluationResult:
    """
    Evaluate adherence to format and length constraints.
    
    Supported constraints:
    - min_length: minimum character count
    - max_length: maximum character count
    - min_words: minimum word count
    - max_words: maximum word count
    - required_sections: list of section headers
    - format: expected format type (bullet, numbered, paragraph)
    """
    violations = []
    checks_passed = 0
    total_checks = 0
    
    char_count = len(response)
    word_count = len(response.split())
    
    # Length constraints
    if "min_length" in constraints:
        total_checks += 1
        if char_count >= constraints["min_length"]:
            checks_passed += 1
        else:
            violations.append(f"Too short: {char_count} < {constraints['min_length']} chars")
    
    if "max_length" in constraints:
        total_checks += 1
        if char_count <= constraints["max_length"]:
            checks_passed += 1
        else:
            violations.append(f"Too long: {char_count} > {constraints['max_length']} chars")
    
    if "min_words" in constraints:
        total_checks += 1
        if word_count >= constraints["min_words"]:
            checks_passed += 1
        else:
            violations.append(f"Too few words: {word_count} < {constraints['min_words']}")
    
    if "max_words" in constraints:
        total_checks += 1
        if word_count <= constraints["max_words"]:
            checks_passed += 1
        else:
            violations.append(f"Too many words: {word_count} > {constraints['max_words']}")
    
    # Required sections
    if "required_sections" in constraints:
        for section in constraints["required_sections"]:
            total_checks += 1
            if section.lower() in response.lower():
                checks_passed += 1
            else:
                violations.append(f"Missing section: {section}")
    
    score = checks_passed / total_checks if total_checks > 0 else 1.0
    
    return EvaluationResult(
        score=score,
        passed=len(violations) == 0,
        details={
            "char_count": char_count,
            "word_count": word_count,
            "checks_passed": checks_passed,
            "total_checks": total_checks,
            "violations": violations,
        },
        errors=violations,
    )


class ObjectiveEvaluator:
    """
    Unified objective evaluator for all task types.
    """
    
    def evaluate(
        self,
        response: str,
        task_category: str,
        ground_truth: Any
    ) -> EvaluationResult:
        """
        Evaluate a response based on task category.
        """
        if task_category == "math_reasoning":
            return self._evaluate_math(response, ground_truth)
        elif task_category == "code_generation":
            return self._evaluate_code(response, ground_truth)
        elif task_category == "factual_qa":
            return self._evaluate_factual(response, ground_truth)
        elif task_category == "summarization":
            return self._evaluate_summarization(response, ground_truth)
        elif task_category == "professional_writing":
            return self._evaluate_writing(response, ground_truth)
        else:
            return EvaluationResult(
                score=0.0,
                passed=False,
                details={},
                errors=[f"Unknown category: {task_category}"],
            )
    
    def _evaluate_math(self, response: str, ground_truth: dict) -> EvaluationResult:
        """Evaluate math response."""
        expected = ground_truth.get("numeric_answer")
        if expected is not None:
            return evaluate_math_answer(response, expected)
        
        # Fall back to string matching
        answer = ground_truth.get("answer", "")
        return EvaluationResult(
            score=1.0 if answer.lower() in response.lower() else 0.0,
            passed=answer.lower() in response.lower(),
            details={"expected": answer},
            errors=[],
        )
    
    def _evaluate_code(self, response: str, ground_truth: dict) -> EvaluationResult:
        """Evaluate code response."""
        test_cases = ground_truth.get("test_cases", [])
        function_name = ground_truth.get("function_name", "solution")
        language = ground_truth.get("language", "python")
        
        if not test_cases:
            return EvaluationResult(
                score=0.0,
                passed=False,
                details={},
                errors=["No test cases provided"],
            )
        
        return evaluate_code_output(response, test_cases, function_name, language)
    
    def _evaluate_factual(self, response: str, ground_truth: dict) -> EvaluationResult:
        """Evaluate factual QA response."""
        key_points = ground_truth.get("key_points", [])
        return evaluate_factual_accuracy(response, key_points)
    
    def _evaluate_summarization(self, response: str, ground_truth: dict) -> EvaluationResult:
        """Evaluate summarization response."""
        key_points = ground_truth.get("key_points", [])
        return evaluate_factual_accuracy(response, key_points)
    
    def _evaluate_writing(self, response: str, ground_truth: dict) -> EvaluationResult:
        """Evaluate professional writing response."""
        # Check for required elements
        required = ground_truth.get("required_elements", [])
        if required:
            return evaluate_factual_accuracy(response, required)
        
        # Default: return neutral score (rely on human eval)
        return EvaluationResult(
            score=0.5,
            passed=True,
            details={"note": "Requires human evaluation"},
            errors=[],
        )
