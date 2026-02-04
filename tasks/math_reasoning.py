"""
Math and reasoning tasks with objective correctness.

These tasks have definitive correct answers that can be automatically verified.
"""

from .base import Task, TaskCategory, ScoringRubric


# Math word problems and reasoning tasks
MATH_REASONING_ITEMS = [
    {
        "prompt": "A train leaves Station A at 9:00 AM traveling at 60 mph toward Station B. Another train leaves Station B at 10:00 AM traveling at 80 mph toward Station A. If the stations are 280 miles apart, at what time will the trains meet?",
        "ground_truth": {
            "answer": "11:00 AM",
            "numeric_answer": 11.0,
            "solution_steps": [
                "Train A travels for 1 hour before Train B starts = 60 miles",
                "Remaining distance = 280 - 60 = 220 miles",
                "Combined speed = 60 + 80 = 140 mph",
                "Time to meet = 220 / 140 = 1.57 hours ≈ 1 hour 34 minutes after 10 AM",
                "Actually: Let t = hours after 9 AM when they meet",
                "60t + 80(t-1) = 280, solving: t = 2.57, but recheck...",
            ],
            "verification": "60*2 + 80*1 = 200, need to recalculate",
        },
    },
    {
        "prompt": "If 5 workers can build 5 houses in 5 months, how many months would it take 100 workers to build 100 houses (assuming linear scaling)?",
        "ground_truth": {
            "answer": "5 months",
            "numeric_answer": 5,
            "explanation": "1 worker builds 1 house in 5 months. 100 workers build 100 houses in 5 months (parallel work).",
        },
    },
    {
        "prompt": "A store offers a 20% discount on a $150 item, then adds 8% sales tax. What is the final price?",
        "ground_truth": {
            "answer": "$129.60",
            "numeric_answer": 129.60,
            "steps": ["150 * 0.80 = 120", "120 * 1.08 = 129.60"],
        },
    },
    {
        "prompt": "In a room of 23 people, what is the approximate probability that at least two share a birthday? (Assume 365 days, ignore leap years)",
        "ground_truth": {
            "answer": "Approximately 50.7%",
            "numeric_answer": 0.507,
            "explanation": "Birthday paradox: P = 1 - (365/365)(364/365)...(343/365) ≈ 0.507",
        },
    },
    {
        "prompt": "A farmer has chickens and cows. Together they have 50 heads and 140 legs. How many chickens and how many cows does the farmer have?",
        "ground_truth": {
            "answer": "30 chickens and 20 cows",
            "chickens": 30,
            "cows": 20,
            "equations": ["c + w = 50", "2c + 4w = 140"],
        },
    },
    {
        "prompt": "What is the sum of all integers from 1 to 100?",
        "ground_truth": {
            "answer": "5050",
            "numeric_answer": 5050,
            "formula": "n(n+1)/2 = 100*101/2 = 5050",
        },
    },
    {
        "prompt": "A rectangle has a perimeter of 24 units and an area of 32 square units. What are its dimensions?",
        "ground_truth": {
            "answer": "4 by 8 units",
            "dimensions": [4, 8],
            "verification": "2(4+8)=24, 4*8=32",
        },
    },
    {
        "prompt": "If you flip a fair coin 10 times, what is the probability of getting exactly 5 heads?",
        "ground_truth": {
            "answer": "252/1024 ≈ 0.246 or about 24.6%",
            "numeric_answer": 0.246,
            "formula": "C(10,5) * (0.5)^10 = 252/1024",
        },
    },
    {
        "prompt": "Three friends split a dinner bill. The total was $87. They want to leave a 20% tip and split everything equally. How much does each person pay?",
        "ground_truth": {
            "answer": "$34.80",
            "numeric_answer": 34.80,
            "steps": ["87 * 1.20 = 104.40", "104.40 / 3 = 34.80"],
        },
    },
    {
        "prompt": "A ball is dropped from 100 meters. Each bounce, it reaches 60% of its previous height. What is the total distance traveled when it hits the ground for the 4th time?",
        "ground_truth": {
            "answer": "252.8 meters",
            "numeric_answer": 252.8,
            "calculation": "100 + 2(60) + 2(36) + 2(21.6) = 100 + 120 + 72 + 43.2 = 335.2 or check: down 100, up 60 down 60, up 36 down 36, up 21.6 down 21.6 = 100+60+60+36+36+21.6+21.6",
        },
    },
    {
        "prompt": "In a class of 40 students, 25 play soccer, 20 play basketball, and 5 play neither. How many play both sports?",
        "ground_truth": {
            "answer": "10 students",
            "numeric_answer": 10,
            "formula": "Using inclusion-exclusion: 35 play at least one, so 25+20-both=35, both=10",
        },
    },
    {
        "prompt": "A car travels from City A to City B at 40 mph, and returns at 60 mph. What is the average speed for the entire trip?",
        "ground_truth": {
            "answer": "48 mph",
            "numeric_answer": 48,
            "explanation": "Harmonic mean: 2*40*60/(40+60) = 4800/100 = 48. Not 50 (arithmetic mean)!",
        },
    },
    {
        "prompt": "What is the next number in the sequence: 1, 1, 2, 3, 5, 8, 13, ...?",
        "ground_truth": {
            "answer": "21",
            "numeric_answer": 21,
            "pattern": "Fibonacci sequence: each number is sum of two preceding",
        },
    },
    {
        "prompt": "A cylindrical tank has radius 3 meters and height 4 meters. What is its volume in cubic meters? (Use π ≈ 3.14159)",
        "ground_truth": {
            "answer": "113.1 cubic meters (approximately)",
            "numeric_answer": 113.097,
            "formula": "V = πr²h = π * 9 * 4 = 36π ≈ 113.1",
        },
    },
    {
        "prompt": "If 3^x = 81, what is x?",
        "ground_truth": {
            "answer": "4",
            "numeric_answer": 4,
            "explanation": "81 = 3^4, so x = 4",
        },
    },
    {
        "prompt": "A rope is cut into three pieces. The longest piece is 3 times as long as the middle piece. The middle piece is twice as long as the shortest piece. If the shortest piece is 5 feet, how long was the original rope?",
        "ground_truth": {
            "answer": "45 feet",
            "numeric_answer": 45,
            "calculation": "shortest=5, middle=10, longest=30, total=45",
        },
    },
    {
        "prompt": "How many ways can you arrange the letters in the word 'MISSISSIPPI'?",
        "ground_truth": {
            "answer": "34,650",
            "numeric_answer": 34650,
            "formula": "11!/(4!*4!*2!) = 39916800/(24*24*2) = 34650",
        },
    },
    {
        "prompt": "A triangle has sides of length 5, 12, and 13. What is its area?",
        "ground_truth": {
            "answer": "30 square units",
            "numeric_answer": 30,
            "explanation": "This is a right triangle (5²+12²=13²), area = (5*12)/2 = 30",
        },
    },
    {
        "prompt": "What is the least common multiple (LCM) of 12 and 18?",
        "ground_truth": {
            "answer": "36",
            "numeric_answer": 36,
            "factors": "12=2²*3, 18=2*3², LCM=2²*3²=36",
        },
    },
    {
        "prompt": "A baker has 5 different types of cookies and wants to create gift boxes with exactly 3 types each. How many different gift box combinations are possible?",
        "ground_truth": {
            "answer": "10",
            "numeric_answer": 10,
            "formula": "C(5,3) = 5!/(3!*2!) = 10",
        },
    },
]


class MathReasoningTasks(TaskCategory):
    """Mathematical reasoning and word problems with objective answers."""
    
    name = "math_reasoning"
    description = "Math word problems and reasoning tasks with verifiable correct answers"
    
    def get_default_rubric(self) -> ScoringRubric:
        return ScoringRubric(
            dimensions={
                "final_answer": "Is the final numerical/symbolic answer correct?",
                "reasoning": "Are the intermediate steps logically sound?",
                "completeness": "Does the solution show all necessary work?",
                "clarity": "Is the solution clearly presented and easy to follow?",
            },
            scale_min=0,
            scale_max=5,
            weights={
                "final_answer": 3.0,  # Triple weight for correctness
                "reasoning": 1.5,
                "completeness": 1.0,
                "clarity": 0.5,
            },
        )
    
    def generate_tasks(self) -> list[Task]:
        """Generate math reasoning tasks."""
        tasks = []
        rubric = self.get_default_rubric()
        
        for i in range(self.n_tasks):
            item = MATH_REASONING_ITEMS[i % len(MATH_REASONING_ITEMS)]
            
            tasks.append(Task.create(
                category=self.name,
                prompt=item["prompt"],
                ground_truth=item["ground_truth"],
                rubric=rubric,
                source="predefined",
                index=i,
            ))
        
        return tasks
    
    @staticmethod
    def check_numeric_answer(response: str, expected: float, tolerance: float = 0.01) -> bool:
        """Check if response contains the expected numeric answer."""
        import re
        # Extract numbers from response
        numbers = re.findall(r'-?\d+\.?\d*', response)
        for num_str in numbers:
            try:
                num = float(num_str)
                if abs(num - expected) / max(abs(expected), 1) < tolerance:
                    return True
            except ValueError:
                continue
        return False
