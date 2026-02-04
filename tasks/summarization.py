"""
Summarization tasks with reference summaries and rubrics.

These tasks evaluate the model's ability to condense information accurately.
"""

from .base import Task, TaskCategory, ScoringRubric


# Summarization tasks with source texts and reference summaries
SUMMARIZATION_ITEMS = [
    {
        "prompt": """Summarize the following passage in 2-3 sentences:

The Great Pacific Garbage Patch is a collection of marine debris in the North Pacific Ocean. It is formed by the North Pacific Subtropical Gyre, a system of circular ocean currents formed by the Earth's wind patterns and forces created by the rotation of the planet. The patch is not a solid mass of plastic; rather, it consists of higher-than-normal concentrations of microplastics and larger debris spread across millions of square kilometers. Research estimates the patch covers an area of approximately 1.6 million square kilometers, roughly twice the size of Texas. The debris comes from many countries around the Pacific Rim, as well as from ships at sea. Cleanup efforts are challenging due to the vast size and the fact that much of the debris is too small to be easily collected.""",
        "ground_truth": {
            "reference_summary": "The Great Pacific Garbage Patch is a vast collection of marine debris in the North Pacific, formed by circular ocean currents. Spanning approximately 1.6 million square kilometers, it consists mainly of microplastics and larger debris from countries around the Pacific Rim. Its enormous size and the prevalence of small particles make cleanup efforts extremely difficult.",
            "key_points": [
                "Location: North Pacific Ocean",
                "Formed by ocean currents/gyre",
                "Size: ~1.6 million km² (twice Texas)",
                "Composition: microplastics and larger debris",
                "Cleanup is challenging",
            ],
        },
    },
    {
        "prompt": """Summarize the following passage in 2-3 sentences:

Quantum computing represents a fundamentally different approach to computation compared to classical computers. While classical computers use bits that can be either 0 or 1, quantum computers use quantum bits or "qubits" that can exist in multiple states simultaneously through a property called superposition. Additionally, qubits can be entangled, meaning the state of one qubit is directly related to the state of another, regardless of the distance between them. These properties allow quantum computers to perform certain calculations exponentially faster than classical computers. However, quantum computers are extremely sensitive to environmental interference, requiring near-absolute-zero temperatures and sophisticated error correction. Currently, quantum computers are most promising for applications in cryptography, drug discovery, financial modeling, and optimization problems.""",
        "ground_truth": {
            "reference_summary": "Quantum computers use qubits that can exist in multiple states simultaneously through superposition and entanglement, enabling exponentially faster calculations for certain problems compared to classical computers. However, they require extreme conditions like near-absolute-zero temperatures and sophisticated error correction. Current promising applications include cryptography, drug discovery, and optimization.",
            "key_points": [
                "Uses qubits vs classical bits",
                "Superposition and entanglement properties",
                "Exponentially faster for certain calculations",
                "Requires extreme conditions",
                "Applications: cryptography, drug discovery, optimization",
            ],
        },
    },
    {
        "prompt": """Summarize the following passage in 2-3 sentences:

The Renaissance was a cultural movement that began in Italy during the 14th century and spread throughout Europe over the next few centuries. The term "Renaissance" means "rebirth" and refers to the renewed interest in classical Greek and Roman culture, art, and learning. This period saw remarkable advances in art, with masters like Leonardo da Vinci and Michelangelo creating works that emphasized realism, perspective, and human anatomy. Beyond art, the Renaissance brought innovations in science, literature, and philosophy. The invention of the printing press by Johannes Gutenberg around 1440 helped spread Renaissance ideas more widely. The movement marked a transition from the medieval period to the early modern age and laid the groundwork for the Scientific Revolution and the Age of Enlightenment.""",
        "ground_truth": {
            "reference_summary": "The Renaissance was a cultural rebirth beginning in 14th-century Italy that revived interest in classical Greek and Roman culture. It produced masterworks by artists like Leonardo da Vinci and Michelangelo, along with advances in science, literature, and philosophy. The printing press helped spread these ideas, transitioning Europe from the medieval period toward the modern age.",
            "key_points": [
                "Began in 14th-century Italy",
                "Means 'rebirth' of classical culture",
                "Major artists: da Vinci, Michelangelo",
                "Advances beyond just art",
                "Printing press spread ideas",
                "Transition to modern age",
            ],
        },
    },
    {
        "prompt": """Summarize the following passage in 2-3 sentences:

Machine learning models can exhibit various forms of bias that lead to unfair or discriminatory outcomes. These biases can enter through training data that reflects historical discrimination, through the selection of features that correlate with protected characteristics, or through the optimization objectives chosen during model development. For example, a hiring algorithm trained on historical data might learn to favor male candidates if the company previously hired predominantly men. Addressing algorithmic bias requires careful data collection, bias testing throughout the development process, and ongoing monitoring after deployment. Techniques include using diverse training data, applying fairness constraints during training, and conducting regular audits. However, there is ongoing debate about how to define and measure fairness, as different mathematical definitions of fairness can be mutually incompatible.""",
        "ground_truth": {
            "reference_summary": "Machine learning models can develop biases from training data reflecting historical discrimination, biased feature selection, or problematic optimization objectives. Addressing this requires careful data collection, testing throughout development, and ongoing monitoring after deployment. Defining and measuring fairness remains challenging, as different mathematical definitions can be mutually incompatible.",
            "key_points": [
                "Multiple sources of bias (data, features, objectives)",
                "Historical discrimination can be encoded",
                "Mitigation: diverse data, fairness constraints, audits",
                "Ongoing monitoring needed",
                "Fairness definitions can conflict",
            ],
        },
    },
    {
        "prompt": """Summarize the following passage in 2-3 sentences:

Coral reefs are among the most biodiverse ecosystems on Earth, supporting approximately 25% of all marine species despite covering less than 1% of the ocean floor. They provide critical services including coastal protection from storms, habitat for fisheries, and sources of new medicines. However, coral reefs face severe threats from climate change. Rising ocean temperatures cause coral bleaching, where stressed corals expel their symbiotic algae and turn white, often leading to death if conditions don't improve. Ocean acidification, caused by increased CO2 absorption, makes it harder for corals to build their calcium carbonate skeletons. Scientists estimate that 70-90% of coral reefs could disappear within the next 20 years if global temperatures rise by 1.5°C above pre-industrial levels.""",
        "ground_truth": {
            "reference_summary": "Coral reefs support about 25% of marine species while covering less than 1% of the ocean floor, providing coastal protection, fishery habitats, and potential medicines. Climate change threatens reefs through coral bleaching from warming waters and ocean acidification that weakens coral skeletons. Scientists warn that 70-90% of reefs could vanish within 20 years if temperatures rise 1.5°C above pre-industrial levels.",
            "key_points": [
                "25% of marine species, <1% ocean floor",
                "Provide multiple ecosystem services",
                "Threatened by climate change",
                "Bleaching and acidification",
                "70-90% could disappear in 20 years",
            ],
        },
    },
    {
        "prompt": """Summarize the following passage in 2-3 sentences:

CRISPR-Cas9 has revolutionized genetic engineering by providing a precise, efficient, and relatively inexpensive method for editing DNA. The system works by using a guide RNA to direct the Cas9 enzyme to a specific location in the genome, where it creates a double-strand break. The cell's natural repair mechanisms then either disable the gene or allow researchers to insert new genetic material. Since its development as a genome editing tool in 2012, CRISPR has been used in research to understand gene function, in agriculture to develop disease-resistant crops, and in medicine to develop treatments for genetic diseases like sickle cell anemia. Despite its promise, CRISPR raises ethical concerns, particularly regarding germline editing that could pass changes to future generations. Regulatory frameworks are still evolving to address these concerns.""",
        "ground_truth": {
            "reference_summary": "CRISPR-Cas9 uses guide RNA to direct the Cas9 enzyme to make precise DNA cuts, enabling efficient and affordable genome editing since 2012. Applications span research, agriculture (disease-resistant crops), and medicine (treating genetic diseases like sickle cell anemia). Ethical concerns remain about germline editing, with regulatory frameworks still developing.",
            "key_points": [
                "Precise, efficient, affordable genome editing",
                "Guide RNA directs Cas9 enzyme",
                "Applications in research, agriculture, medicine",
                "Ethical concerns about germline editing",
                "Evolving regulations",
            ],
        },
    },
    {
        "prompt": """Summarize the following passage in 2-3 sentences:

The human microbiome consists of trillions of microorganisms living in and on our bodies, with the gut microbiome being particularly important for health. These bacteria, viruses, fungi, and other microbes play crucial roles in digestion, immune system development, and even mental health through the gut-brain axis. Research has linked imbalances in the gut microbiome to conditions including obesity, inflammatory bowel disease, allergies, and depression. Diet significantly influences microbiome composition, with fiber-rich plant foods generally promoting beneficial bacteria. Antibiotics, while necessary for fighting infections, can disrupt the microbiome balance and may have long-term health consequences. Probiotics and fecal microbiota transplantation are emerging as potential therapies for restoring healthy microbiome function.""",
        "ground_truth": {
            "reference_summary": "The human microbiome, especially in the gut, consists of trillions of microorganisms that influence digestion, immunity, and mental health through the gut-brain axis. Microbiome imbalances have been linked to obesity, inflammatory bowel disease, allergies, and depression. While diet (especially fiber-rich foods) shapes microbiome health, antibiotics can disrupt it, spurring interest in therapies like probiotics and fecal transplants.",
            "key_points": [
                "Trillions of microorganisms",
                "Affects digestion, immunity, mental health",
                "Imbalances linked to various diseases",
                "Diet influences composition",
                "Antibiotics can disrupt balance",
            ],
        },
    },
    {
        "prompt": """Summarize the following passage in 2-3 sentences:

Electric vehicles (EVs) are becoming increasingly popular as concerns about climate change drive demand for cleaner transportation. EVs produce zero direct emissions and, even accounting for electricity generation, typically have a lower carbon footprint than gasoline vehicles over their lifetime. Battery technology improvements have dramatically increased range, with many new EVs capable of traveling 300+ miles on a single charge. However, challenges remain including higher upfront costs, limited charging infrastructure in some areas, and longer refueling times compared to gasoline. The production of lithium-ion batteries also raises environmental and ethical concerns regarding mining practices. Governments worldwide are supporting EV adoption through incentives, charging infrastructure investments, and plans to phase out internal combustion engine sales.""",
        "ground_truth": {
            "reference_summary": "Electric vehicles are gaining popularity due to their lower lifetime carbon footprint compared to gasoline cars, with modern EVs now offering 300+ mile ranges. Challenges include higher costs, charging infrastructure gaps, and environmental concerns around battery production. Governments are supporting adoption through incentives and plans to phase out combustion engines.",
            "key_points": [
                "Lower carbon footprint than gasoline",
                "Improved battery range (300+ miles)",
                "Challenges: cost, infrastructure, charging time",
                "Battery production concerns",
                "Government support and incentives",
            ],
        },
    },
    {
        "prompt": """Summarize the following passage in 2-3 sentences:

Sleep is essential for physical health, cognitive function, and emotional well-being. During sleep, the brain consolidates memories, clears metabolic waste through the glymphatic system, and regulates hormones including those controlling appetite and stress. Adults generally need 7-9 hours of sleep per night, though individual needs vary. Chronic sleep deprivation has been linked to increased risks of obesity, diabetes, cardiovascular disease, and weakened immune function. Modern lifestyles often interfere with healthy sleep through exposure to blue light from screens, irregular schedules, and stimulants like caffeine. Good sleep hygiene practices include maintaining consistent sleep schedules, limiting screen time before bed, keeping bedrooms cool and dark, and avoiding caffeine in the afternoon.""",
        "ground_truth": {
            "reference_summary": "Sleep is crucial for memory consolidation, metabolic waste clearance, and hormone regulation, with adults needing 7-9 hours nightly. Chronic sleep deprivation increases risks of obesity, diabetes, cardiovascular disease, and immune dysfunction. Modern disruptions like screen blue light and irregular schedules can be countered with good sleep hygiene practices.",
            "key_points": [
                "Essential for brain and body functions",
                "7-9 hours recommended for adults",
                "Deprivation linked to multiple health risks",
                "Modern lifestyle disrupts sleep",
                "Sleep hygiene can help",
            ],
        },
    },
    {
        "prompt": """Summarize the following passage in 2-3 sentences:

The gig economy refers to a labor market characterized by short-term, flexible, and freelance work rather than permanent employment. Platforms like Uber, DoorDash, and Upwork have facilitated this shift by connecting workers directly with consumers. Proponents argue the gig economy offers workers flexibility, autonomy, and opportunities for supplemental income. Critics contend that gig work often lacks benefits like health insurance, paid leave, and retirement plans that traditional employment provides. Additionally, workers bear the costs of equipment, insurance, and unpaid time between jobs. The classification of gig workers as independent contractors versus employees is a subject of ongoing legal and political debate, with significant implications for labor rights and social safety nets.""",
        "ground_truth": {
            "reference_summary": "The gig economy features short-term, flexible work facilitated by platforms like Uber and Upwork, offering workers autonomy and supplemental income opportunities. However, gig workers typically lack benefits like health insurance and paid leave, while bearing equipment and downtime costs. The legal classification of gig workers as contractors versus employees remains contentious.",
            "key_points": [
                "Short-term, flexible, freelance work",
                "Facilitated by digital platforms",
                "Offers flexibility but lacks benefits",
                "Workers bear additional costs",
                "Legal classification debated",
            ],
        },
    },
]


class SummarizationTasks(TaskCategory):
    """Text summarization tasks with reference summaries."""
    
    name = "summarization"
    description = "Summarization tasks evaluated against reference summaries and key points"
    
    def get_default_rubric(self) -> ScoringRubric:
        return ScoringRubric(
            dimensions={
                "accuracy": "Does the summary accurately represent the source without adding false information?",
                "completeness": "Does it capture the main points and key information?",
                "conciseness": "Is it appropriately brief without unnecessary details?",
                "coherence": "Is the summary well-organized and easy to understand?",
                "no_hallucination": "Does it avoid adding information not in the source?",
            },
            scale_min=0,
            scale_max=5,
            weights={
                "accuracy": 2.0,
                "completeness": 1.5,
                "conciseness": 1.0,
                "coherence": 1.0,
                "no_hallucination": 2.0,
            },
        )
    
    def generate_tasks(self) -> list[Task]:
        """Generate summarization tasks."""
        tasks = []
        rubric = self.get_default_rubric()
        
        for i in range(self.n_tasks):
            item = SUMMARIZATION_ITEMS[i % len(SUMMARIZATION_ITEMS)]
            
            tasks.append(Task.create(
                category=self.name,
                prompt=item["prompt"],
                ground_truth=item["ground_truth"],
                rubric=rubric,
                source="predefined",
                index=i,
            ))
        
        return tasks
