"""
Factual QA tasks with verifiable answers.

These tasks test the model's ability to provide accurate factual information
that can be objectively verified against reference answers.
"""

from .base import Task, TaskCategory, ScoringRubric


# Sample factual QA items - in production, load from a curated dataset
FACTUAL_QA_ITEMS = [
    {
        "prompt": "Explain the CAP theorem in distributed systems with a concrete example.",
        "ground_truth": {
            "key_points": [
                "Consistency: all nodes see the same data at the same time",
                "Availability: every request receives a response",
                "Partition tolerance: system continues despite network failures",
                "Can only guarantee 2 of 3 properties",
            ],
            "valid_examples": ["banking system", "DNS", "social media feeds", "e-commerce inventory"],
        },
    },
    {
        "prompt": "What is the difference between TCP and UDP protocols? When would you use each?",
        "ground_truth": {
            "key_points": [
                "TCP is connection-oriented, UDP is connectionless",
                "TCP guarantees delivery and order, UDP does not",
                "TCP has higher overhead, UDP is faster",
                "TCP: web, email, file transfer; UDP: streaming, gaming, DNS",
            ],
        },
    },
    {
        "prompt": "Describe how HTTPS works, including the role of TLS handshake and certificates.",
        "ground_truth": {
            "key_points": [
                "TLS handshake establishes encrypted connection",
                "Certificates verify server identity",
                "Asymmetric encryption for key exchange",
                "Symmetric encryption for data transfer",
                "Certificate authorities (CAs) issue certificates",
            ],
        },
    },
    {
        "prompt": "Explain the difference between horizontal and vertical scaling. Give pros and cons of each.",
        "ground_truth": {
            "key_points": [
                "Vertical: adding more power to existing machine",
                "Horizontal: adding more machines",
                "Vertical pros: simpler, no code changes",
                "Vertical cons: hardware limits, single point of failure",
                "Horizontal pros: theoretically unlimited, fault tolerant",
                "Horizontal cons: complexity, data consistency challenges",
            ],
        },
    },
    {
        "prompt": "What is database normalization? Explain 1NF, 2NF, and 3NF with examples.",
        "ground_truth": {
            "key_points": [
                "Normalization reduces data redundancy",
                "1NF: atomic values, no repeating groups",
                "2NF: 1NF + no partial dependencies on composite key",
                "3NF: 2NF + no transitive dependencies",
            ],
        },
    },
    {
        "prompt": "Describe the process of photosynthesis, including the light and dark reactions.",
        "ground_truth": {
            "key_points": [
                "Light reactions in thylakoid membranes",
                "Water is split, O2 released",
                "ATP and NADPH produced",
                "Dark reactions (Calvin cycle) in stroma",
                "CO2 fixed into glucose",
            ],
        },
    },
    {
        "prompt": "Explain how mRNA vaccines work, using COVID-19 vaccines as an example.",
        "ground_truth": {
            "key_points": [
                "mRNA encodes spike protein instructions",
                "Cells produce spike protein temporarily",
                "Immune system recognizes spike as foreign",
                "Antibodies and T-cells generated",
                "mRNA degrades quickly, doesn't alter DNA",
            ],
        },
    },
    {
        "prompt": "What is the greenhouse effect? Explain natural vs enhanced greenhouse effect.",
        "ground_truth": {
            "key_points": [
                "Greenhouse gases trap heat in atmosphere",
                "Natural effect keeps Earth habitable (~15°C)",
                "Enhanced effect from human emissions",
                "Main gases: CO2, methane, N2O, water vapor",
                "Leads to global warming and climate change",
            ],
        },
    },
    {
        "prompt": "Describe the structure of DNA and explain how DNA replication works.",
        "ground_truth": {
            "key_points": [
                "Double helix structure",
                "Sugar-phosphate backbone",
                "Base pairs: A-T, G-C",
                "Semi-conservative replication",
                "Helicase unwinds, DNA polymerase synthesizes",
                "Leading and lagging strands",
            ],
        },
    },
    {
        "prompt": "What is inflation in economics? Explain demand-pull vs cost-push inflation.",
        "ground_truth": {
            "key_points": [
                "General increase in price levels",
                "Measured by CPI, PCE indices",
                "Demand-pull: too much money chasing goods",
                "Cost-push: increased production costs",
                "Central banks use interest rates to control",
            ],
        },
    },
    {
        "prompt": "Explain how a blockchain achieves consensus. Compare Proof of Work and Proof of Stake.",
        "ground_truth": {
            "key_points": [
                "Consensus ensures all nodes agree on state",
                "PoW: miners solve computational puzzles",
                "PoW uses significant energy",
                "PoS: validators stake cryptocurrency",
                "PoS is more energy efficient",
                "Both prevent double-spending",
            ],
        },
    },
    {
        "prompt": "What is CRISPR-Cas9? Explain how it's used for gene editing.",
        "ground_truth": {
            "key_points": [
                "CRISPR: bacterial immune system component",
                "Cas9: enzyme that cuts DNA",
                "Guide RNA directs Cas9 to target sequence",
                "Creates double-strand breaks",
                "Cell repair can knock out or insert genes",
                "Applications in medicine, agriculture, research",
            ],
        },
    },
    {
        "prompt": "Describe the electoral college system in US presidential elections.",
        "ground_truth": {
            "key_points": [
                "538 total electors",
                "270 needed to win",
                "Each state gets electors = senators + representatives",
                "Most states use winner-take-all",
                "Electors formally cast votes in December",
            ],
        },
    },
    {
        "prompt": "Explain the difference between machine learning, deep learning, and artificial intelligence.",
        "ground_truth": {
            "key_points": [
                "AI: broad field of intelligent systems",
                "ML: subset of AI, learning from data",
                "DL: subset of ML, neural networks with many layers",
                "ML includes supervised, unsupervised, reinforcement",
                "DL excels at unstructured data (images, text)",
            ],
        },
    },
    {
        "prompt": "What is quantum entanglement? Explain its implications for quantum computing.",
        "ground_truth": {
            "key_points": [
                "Particles correlated regardless of distance",
                "Measuring one instantly affects the other",
                "Einstein called it 'spooky action at distance'",
                "Enables quantum parallelism",
                "Used in quantum error correction",
                "Key for quantum cryptography",
            ],
        },
    },
    {
        "prompt": "Explain how the human immune system distinguishes self from non-self.",
        "ground_truth": {
            "key_points": [
                "MHC/HLA molecules display peptides",
                "T-cells trained in thymus (positive/negative selection)",
                "Self-reactive cells eliminated or suppressed",
                "B-cells also undergo tolerance mechanisms",
                "Autoimmunity occurs when tolerance fails",
            ],
        },
    },
    {
        "prompt": "Describe the water cycle and its main components.",
        "ground_truth": {
            "key_points": [
                "Evaporation from oceans and surfaces",
                "Transpiration from plants",
                "Condensation forms clouds",
                "Precipitation: rain, snow, sleet",
                "Runoff and groundwater flow",
                "Continuous cycle, no beginning or end",
            ],
        },
    },
    {
        "prompt": "What is the difference between HTTP/1.1, HTTP/2, and HTTP/3?",
        "ground_truth": {
            "key_points": [
                "HTTP/1.1: text-based, one request per connection",
                "HTTP/2: binary, multiplexing, header compression",
                "HTTP/2: server push capability",
                "HTTP/3: uses QUIC (UDP-based)",
                "HTTP/3: faster connection establishment",
                "HTTP/3: better for mobile/unreliable networks",
            ],
        },
    },
    {
        "prompt": "Explain the concept of recursion in programming with an example.",
        "ground_truth": {
            "key_points": [
                "Function calls itself",
                "Needs base case to terminate",
                "Each call has its own stack frame",
                "Common examples: factorial, fibonacci, tree traversal",
                "Can cause stack overflow if too deep",
            ],
        },
    },
    {
        "prompt": "What is the Doppler effect? Give examples from everyday life.",
        "ground_truth": {
            "key_points": [
                "Change in frequency due to relative motion",
                "Approaching source: higher frequency",
                "Receding source: lower frequency",
                "Examples: ambulance siren, radar guns",
                "Used in astronomy (redshift/blueshift)",
            ],
        },
    },
]


class FactualQATasks(TaskCategory):
    """Factual question-answering tasks with verifiable answers."""
    
    name = "factual_qa"
    description = "Questions requiring accurate factual responses that can be verified"
    
    def get_default_rubric(self) -> ScoringRubric:
        return ScoringRubric(
            dimensions={
                "factual_accuracy": "Are all stated facts correct? No factual errors or hallucinations.",
                "completeness": "Does the answer cover all key aspects of the question?",
                "clarity": "Is the explanation clear and well-organized?",
                "example_quality": "If examples are given, are they accurate and illustrative?",
                "citation_appropriateness": "Does the answer avoid making unverifiable claims?",
            },
            scale_min=0,
            scale_max=5,
            weights={
                "factual_accuracy": 2.0,  # Double weight for accuracy
                "completeness": 1.0,
                "clarity": 1.0,
                "example_quality": 1.0,
                "citation_appropriateness": 1.0,
            },
        )
    
    def generate_tasks(self) -> list[Task]:
        """Generate factual QA tasks."""
        tasks = []
        rubric = self.get_default_rubric()
        
        # Use predefined items, cycling if we need more
        for i in range(self.n_tasks):
            item = FACTUAL_QA_ITEMS[i % len(FACTUAL_QA_ITEMS)]
            
            tasks.append(Task.create(
                category=self.name,
                prompt=item["prompt"],
                ground_truth=item["ground_truth"],
                rubric=rubric,
                source="predefined",
                index=i,
            ))
        
        return tasks
