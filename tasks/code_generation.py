"""
Code generation tasks with unit test verification.

These tasks can be objectively evaluated by running test cases.
"""

from .base import Task, TaskCategory, ScoringRubric


# Code generation tasks with test cases
CODE_GENERATION_ITEMS = [
    {
        "prompt": "Write a Python function `is_palindrome(s: str) -> bool` that checks if a string is a palindrome (ignoring case and non-alphanumeric characters).",
        "ground_truth": {
            "test_cases": [
                {"input": "A man, a plan, a canal: Panama", "expected": True},
                {"input": "race a car", "expected": False},
                {"input": "", "expected": True},
                {"input": "Was it a car or a cat I saw?", "expected": True},
                {"input": "hello", "expected": False},
            ],
            "function_name": "is_palindrome",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `two_sum(nums: list[int], target: int) -> list[int]` that returns indices of two numbers that add up to the target.",
        "ground_truth": {
            "test_cases": [
                {"input": {"nums": [2, 7, 11, 15], "target": 9}, "expected": [0, 1]},
                {"input": {"nums": [3, 2, 4], "target": 6}, "expected": [1, 2]},
                {"input": {"nums": [3, 3], "target": 6}, "expected": [0, 1]},
            ],
            "function_name": "two_sum",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `merge_sorted_lists(list1: list[int], list2: list[int]) -> list[int]` that merges two sorted lists into one sorted list.",
        "ground_truth": {
            "test_cases": [
                {"input": {"list1": [1, 3, 5], "list2": [2, 4, 6]}, "expected": [1, 2, 3, 4, 5, 6]},
                {"input": {"list1": [], "list2": [1, 2]}, "expected": [1, 2]},
                {"input": {"list1": [1], "list2": []}, "expected": [1]},
                {"input": {"list1": [1, 1, 1], "list2": [1, 1]}, "expected": [1, 1, 1, 1, 1]},
            ],
            "function_name": "merge_sorted_lists",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `find_max_subarray_sum(nums: list[int]) -> int` that finds the maximum sum of a contiguous subarray (Kadane's algorithm).",
        "ground_truth": {
            "test_cases": [
                {"input": [-2, 1, -3, 4, -1, 2, 1, -5, 4], "expected": 6},
                {"input": [1], "expected": 1},
                {"input": [-1, -2, -3], "expected": -1},
                {"input": [5, 4, -1, 7, 8], "expected": 23},
            ],
            "function_name": "find_max_subarray_sum",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `is_valid_parentheses(s: str) -> bool` that checks if a string of brackets (){}[] is valid.",
        "ground_truth": {
            "test_cases": [
                {"input": "()", "expected": True},
                {"input": "()[]{}", "expected": True},
                {"input": "(]", "expected": False},
                {"input": "([)]", "expected": False},
                {"input": "{[]}", "expected": True},
                {"input": "", "expected": True},
            ],
            "function_name": "is_valid_parentheses",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `reverse_linked_list(head: ListNode) -> ListNode` that reverses a singly linked list. Assume ListNode has `val` and `next` attributes.",
        "ground_truth": {
            "test_cases": [
                {"input": [1, 2, 3, 4, 5], "expected": [5, 4, 3, 2, 1]},
                {"input": [1, 2], "expected": [2, 1]},
                {"input": [], "expected": []},
            ],
            "function_name": "reverse_linked_list",
            "language": "python",
            "needs_class_definition": True,
        },
    },
    {
        "prompt": "Write a Python function `binary_search(nums: list[int], target: int) -> int` that returns the index of target in a sorted list, or -1 if not found.",
        "ground_truth": {
            "test_cases": [
                {"input": {"nums": [1, 3, 5, 7, 9], "target": 5}, "expected": 2},
                {"input": {"nums": [1, 3, 5, 7, 9], "target": 2}, "expected": -1},
                {"input": {"nums": [], "target": 5}, "expected": -1},
                {"input": {"nums": [1], "target": 1}, "expected": 0},
            ],
            "function_name": "binary_search",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `flatten_nested_list(nested: list) -> list` that flattens a nested list of arbitrary depth.",
        "ground_truth": {
            "test_cases": [
                {"input": [[1, 2], [3, [4, 5]]], "expected": [1, 2, 3, 4, 5]},
                {"input": [1, [2, [3, [4]]]], "expected": [1, 2, 3, 4]},
                {"input": [], "expected": []},
                {"input": [1, 2, 3], "expected": [1, 2, 3]},
            ],
            "function_name": "flatten_nested_list",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `lru_cache(capacity: int)` that implements a Least Recently Used cache with `get(key)` and `put(key, value)` methods.",
        "ground_truth": {
            "test_sequence": [
                {"action": "put", "args": [1, 1], "expected": None},
                {"action": "put", "args": [2, 2], "expected": None},
                {"action": "get", "args": [1], "expected": 1},
                {"action": "put", "args": [3, 3], "expected": None},  # evicts 2
                {"action": "get", "args": [2], "expected": -1},
            ],
            "function_name": "LRUCache",
            "language": "python",
            "is_class": True,
        },
    },
    {
        "prompt": "Write a Python function `find_longest_common_prefix(strs: list[str]) -> str` that finds the longest common prefix among a list of strings.",
        "ground_truth": {
            "test_cases": [
                {"input": ["flower", "flow", "flight"], "expected": "fl"},
                {"input": ["dog", "racecar", "car"], "expected": ""},
                {"input": [""], "expected": ""},
                {"input": ["a"], "expected": "a"},
                {"input": ["prefix", "prefix"], "expected": "prefix"},
            ],
            "function_name": "find_longest_common_prefix",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `count_words(text: str) -> dict[str, int]` that counts the frequency of each word in a text (case-insensitive, ignoring punctuation).",
        "ground_truth": {
            "test_cases": [
                {"input": "Hello world hello", "expected": {"hello": 2, "world": 1}},
                {"input": "The quick brown fox.", "expected": {"the": 1, "quick": 1, "brown": 1, "fox": 1}},
                {"input": "", "expected": {}},
            ],
            "function_name": "count_words",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `is_anagram(s1: str, s2: str) -> bool` that checks if two strings are anagrams of each other.",
        "ground_truth": {
            "test_cases": [
                {"input": {"s1": "anagram", "s2": "nagaram"}, "expected": True},
                {"input": {"s1": "rat", "s2": "car"}, "expected": False},
                {"input": {"s1": "", "s2": ""}, "expected": True},
                {"input": {"s1": "a", "s2": "ab"}, "expected": False},
            ],
            "function_name": "is_anagram",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `roman_to_int(s: str) -> int` that converts a Roman numeral string to an integer.",
        "ground_truth": {
            "test_cases": [
                {"input": "III", "expected": 3},
                {"input": "IV", "expected": 4},
                {"input": "IX", "expected": 9},
                {"input": "LVIII", "expected": 58},
                {"input": "MCMXCIV", "expected": 1994},
            ],
            "function_name": "roman_to_int",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `matrix_multiply(A: list[list[int]], B: list[list[int]]) -> list[list[int]]` that multiplies two matrices.",
        "ground_truth": {
            "test_cases": [
                {
                    "input": {"A": [[1, 2], [3, 4]], "B": [[5, 6], [7, 8]]},
                    "expected": [[19, 22], [43, 50]],
                },
                {
                    "input": {"A": [[1, 0], [0, 1]], "B": [[5, 6], [7, 8]]},
                    "expected": [[5, 6], [7, 8]],
                },
            ],
            "function_name": "matrix_multiply",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `generate_fibonacci(n: int) -> list[int]` that generates the first n Fibonacci numbers.",
        "ground_truth": {
            "test_cases": [
                {"input": 5, "expected": [0, 1, 1, 2, 3]},
                {"input": 1, "expected": [0]},
                {"input": 0, "expected": []},
                {"input": 10, "expected": [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]},
            ],
            "function_name": "generate_fibonacci",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `depth_first_search(graph: dict, start: str) -> list[str]` that performs DFS on an adjacency list graph and returns visited nodes in order.",
        "ground_truth": {
            "test_cases": [
                {
                    "input": {"graph": {"A": ["B", "C"], "B": ["D"], "C": [], "D": []}, "start": "A"},
                    "expected_contains": ["A", "B", "C", "D"],  # Order may vary
                },
            ],
            "function_name": "depth_first_search",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `find_missing_number(nums: list[int]) -> int` that finds the missing number in a list containing n distinct numbers from 0 to n.",
        "ground_truth": {
            "test_cases": [
                {"input": [3, 0, 1], "expected": 2},
                {"input": [0, 1], "expected": 2},
                {"input": [9, 6, 4, 2, 3, 5, 7, 0, 1], "expected": 8},
                {"input": [0], "expected": 1},
            ],
            "function_name": "find_missing_number",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `rotate_matrix(matrix: list[list[int]]) -> list[list[int]]` that rotates an NxN matrix 90 degrees clockwise in-place.",
        "ground_truth": {
            "test_cases": [
                {
                    "input": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
                    "expected": [[7, 4, 1], [8, 5, 2], [9, 6, 3]],
                },
                {"input": [[1, 2], [3, 4]], "expected": [[3, 1], [4, 2]]},
            ],
            "function_name": "rotate_matrix",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `validate_email(email: str) -> bool` that validates an email address format.",
        "ground_truth": {
            "test_cases": [
                {"input": "test@example.com", "expected": True},
                {"input": "user.name@domain.co.uk", "expected": True},
                {"input": "invalid", "expected": False},
                {"input": "@missing.com", "expected": False},
                {"input": "no@domain", "expected": False},
            ],
            "function_name": "validate_email",
            "language": "python",
        },
    },
    {
        "prompt": "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges overlapping intervals.",
        "ground_truth": {
            "test_cases": [
                {"input": [[1, 3], [2, 6], [8, 10], [15, 18]], "expected": [[1, 6], [8, 10], [15, 18]]},
                {"input": [[1, 4], [4, 5]], "expected": [[1, 5]]},
                {"input": [[1, 4], [0, 4]], "expected": [[0, 4]]},
            ],
            "function_name": "merge_intervals",
            "language": "python",
        },
    },
]


class CodeGenerationTasks(TaskCategory):
    """Code generation tasks with unit test verification."""
    
    name = "code_generation"
    description = "Programming tasks verified by automated test cases"
    
    def get_default_rubric(self) -> ScoringRubric:
        return ScoringRubric(
            dimensions={
                "correctness": "Do all test cases pass?",
                "code_quality": "Is the code clean, readable, and well-structured?",
                "efficiency": "Is the algorithm efficient (time and space complexity)?",
                "edge_cases": "Does it handle edge cases properly?",
            },
            scale_min=0,
            scale_max=5,
            weights={
                "correctness": 3.0,
                "code_quality": 1.0,
                "efficiency": 1.0,
                "edge_cases": 1.0,
            },
        )
    
    def generate_tasks(self) -> list[Task]:
        """Generate code generation tasks."""
        tasks = []
        rubric = self.get_default_rubric()
        
        for i in range(self.n_tasks):
            item = CODE_GENERATION_ITEMS[i % len(CODE_GENERATION_ITEMS)]
            
            tasks.append(Task.create(
                category=self.name,
                prompt=item["prompt"],
                ground_truth=item["ground_truth"],
                rubric=rubric,
                source="predefined",
                index=i,
            ))
        
        return tasks
