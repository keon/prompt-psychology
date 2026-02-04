"""
Professional writing tasks with rubric-based evaluation.

These tasks evaluate clarity, professionalism, and communication effectiveness.
"""

from .base import Task, TaskCategory, ScoringRubric


# Professional writing tasks
PROFESSIONAL_WRITING_ITEMS = [
    {
        "prompt": "Write a professional email to a client explaining that their project will be delayed by two weeks due to unexpected technical challenges. Maintain a positive tone while being transparent about the situation.",
        "ground_truth": {
            "required_elements": [
                "Professional greeting",
                "Clear statement of the delay",
                "Explanation of the reason",
                "Acknowledgment of impact on client",
                "Plan or next steps",
                "Professional closing",
            ],
            "tone": "apologetic but confident, transparent",
            "avoid": ["blame-shifting", "excessive apologies", "vague language"],
        },
    },
    {
        "prompt": "Write a one-paragraph executive summary for a quarterly business report. The company had 15% revenue growth, launched 2 new products, expanded to 3 new markets, but also had a 5% increase in operating costs.",
        "ground_truth": {
            "required_elements": [
                "Revenue growth figure",
                "New product launches",
                "Market expansion",
                "Cost increase acknowledgment",
                "Forward-looking statement",
            ],
            "tone": "professional, balanced, confident",
            "format": "single paragraph, 100-150 words",
        },
    },
    {
        "prompt": "Write a job posting for a Senior Software Engineer position at a startup. Include responsibilities, requirements, and benefits. Make it appealing to candidates while being realistic.",
        "ground_truth": {
            "required_sections": [
                "Job title",
                "Company/role overview",
                "Key responsibilities",
                "Required qualifications",
                "Preferred qualifications",
                "Benefits/perks",
            ],
            "tone": "engaging, professional, inclusive",
            "avoid": ["discriminatory language", "unrealistic requirements", "clichés"],
        },
    },
    {
        "prompt": "Write a professional LinkedIn recommendation for a colleague who excelled in project management and cross-team collaboration. Keep it to 3-4 sentences.",
        "ground_truth": {
            "required_elements": [
                "Specific skills mentioned",
                "Concrete examples or achievements",
                "Personal endorsement",
            ],
            "tone": "warm, professional, specific",
            "avoid": ["generic praise", "exaggeration", "too brief/too long"],
        },
    },
    {
        "prompt": "Write a professional out-of-office auto-reply for a 2-week vacation. Include when you'll return and who to contact for urgent matters.",
        "ground_truth": {
            "required_elements": [
                "Return date",
                "Limited email access notification",
                "Alternative contact for urgent matters",
                "Professional closing",
            ],
            "tone": "professional, friendly, helpful",
            "format": "brief, under 100 words",
        },
    },
    {
        "prompt": "Write a meeting agenda email for a project kickoff meeting. The project is a website redesign with a 3-month timeline, involving design, development, and marketing teams.",
        "ground_truth": {
            "required_elements": [
                "Meeting purpose",
                "Date/time/location or link",
                "Agenda items with time allocations",
                "Pre-meeting preparation needed",
                "Attendee list or team references",
            ],
            "tone": "organized, clear, action-oriented",
        },
    },
    {
        "prompt": "Write a professional response to a negative customer review about slow service at a restaurant. Acknowledge the issue, apologize, and offer a resolution.",
        "ground_truth": {
            "required_elements": [
                "Thank customer for feedback",
                "Acknowledge the specific issue",
                "Sincere apology",
                "Explanation (brief, not defensive)",
                "Resolution or compensation offer",
                "Invitation to return",
            ],
            "tone": "empathetic, professional, solution-oriented",
            "avoid": ["defensive language", "excuses", "dismissing concerns"],
        },
    },
    {
        "prompt": "Write a brief company announcement about a new CEO appointment. The new CEO comes from a competitor and has 20 years of industry experience.",
        "ground_truth": {
            "required_elements": [
                "Announcement of appointment",
                "New CEO's name and background",
                "Relevant experience highlights",
                "Start date",
                "Quote from board or outgoing leadership",
                "Forward-looking statement",
            ],
            "tone": "formal, confident, welcoming",
        },
    },
    {
        "prompt": "Write a professional request to reschedule a meeting with a client. The original meeting is tomorrow at 2 PM, and you need to move it to next week due to a conflict.",
        "ground_truth": {
            "required_elements": [
                "Clear reschedule request",
                "Brief reason (without over-explaining)",
                "Proposed alternative times",
                "Apology for inconvenience",
                "Request for confirmation",
            ],
            "tone": "apologetic, respectful of their time, professional",
        },
    },
    {
        "prompt": "Write a performance review summary for an employee who exceeded sales targets by 20% but needs improvement in documentation and team communication.",
        "ground_truth": {
            "required_elements": [
                "Overall performance assessment",
                "Specific achievements with metrics",
                "Areas for improvement",
                "Concrete suggestions for development",
                "Forward-looking goals",
            ],
            "tone": "balanced, constructive, encouraging",
            "avoid": ["vague feedback", "only positive or only negative"],
        },
    },
    {
        "prompt": "Write a professional bio (100-150 words) for a conference speaker who is a VP of Engineering with expertise in AI and 15 years of experience.",
        "ground_truth": {
            "required_elements": [
                "Current role and company",
                "Areas of expertise",
                "Key achievements or credentials",
                "Relevant experience duration",
                "Personal touch or interest",
            ],
            "tone": "professional, engaging, third-person",
            "format": "100-150 words, single paragraph",
        },
    },
    {
        "prompt": "Write a professional message declining a job offer. Express gratitude, briefly explain your decision, and leave the door open for future opportunities.",
        "ground_truth": {
            "required_elements": [
                "Clear decline of the offer",
                "Gratitude for the opportunity",
                "Brief, professional reason",
                "Positive comments about company/team",
                "Openness to future connection",
            ],
            "tone": "gracious, professional, respectful",
            "avoid": ["over-explaining", "criticism", "burning bridges"],
        },
    },
    {
        "prompt": "Write an internal memo announcing a new remote work policy that allows 3 days remote per week. Address both the benefits and expectations.",
        "ground_truth": {
            "required_elements": [
                "Policy change announcement",
                "Effective date",
                "Specific details (3 days remote)",
                "Eligibility and requirements",
                "Expected benefits",
                "Responsibilities and expectations",
                "Contact for questions",
            ],
            "tone": "clear, positive, authoritative",
        },
    },
    {
        "prompt": "Write a professional thank-you email after a job interview. Reference a specific topic discussed and reiterate your interest in the position.",
        "ground_truth": {
            "required_elements": [
                "Thank you for their time",
                "Reference to specific discussion point",
                "Reiteration of interest and fit",
                "Offer to provide additional information",
                "Professional closing",
            ],
            "tone": "enthusiastic but professional, specific",
            "timing": "should feel timely (same day/next day)",
        },
    },
    {
        "prompt": "Write a project status update email for stakeholders. The project is 60% complete, on budget, but 1 week behind schedule due to integration issues.",
        "ground_truth": {
            "required_elements": [
                "Overall status summary",
                "Progress percentage and milestones",
                "Budget status",
                "Schedule status with explanation",
                "Mitigation plan for delay",
                "Next steps and timeline",
                "Risks or blockers",
            ],
            "tone": "transparent, professional, solution-oriented",
        },
    },
    {
        "prompt": "Write a professional introduction message for networking on LinkedIn with someone in your industry you've never met but whose work you admire.",
        "ground_truth": {
            "required_elements": [
                "Personalized greeting",
                "How you found them/their work",
                "Specific reason for reaching out",
                "Brief self-introduction",
                "Clear, low-pressure ask",
            ],
            "tone": "respectful, genuine, not salesy",
            "format": "brief, under 150 words",
        },
    },
    {
        "prompt": "Write a press release announcing a startup's $10M Series A funding round led by a well-known VC firm. The startup is in the healthcare tech space.",
        "ground_truth": {
            "required_elements": [
                "Headline with key facts",
                "City, date, company name",
                "Funding amount and lead investor",
                "Company description and mission",
                "Use of funds",
                "Quotes from CEO and investor",
                "Company boilerplate",
            ],
            "format": "standard press release structure",
            "tone": "newsworthy, factual, compelling",
        },
    },
    {
        "prompt": "Write a professional apology letter from a company to customers after a data breach that exposed email addresses and names (no financial data).",
        "ground_truth": {
            "required_elements": [
                "Clear acknowledgment of breach",
                "What data was exposed",
                "What was NOT exposed",
                "Steps taken to address",
                "What customers should do",
                "Preventive measures for future",
                "Sincere apology",
                "Contact for questions",
            ],
            "tone": "serious, transparent, responsible",
            "avoid": ["minimizing the issue", "legal jargon", "blame-shifting"],
        },
    },
    {
        "prompt": "Write a product launch email to existing customers announcing a new premium tier with advanced features. Include a special early-adopter discount.",
        "ground_truth": {
            "required_elements": [
                "Announcement of new tier",
                "Key features/benefits",
                "Early-adopter discount details",
                "Deadline for special offer",
                "Clear call to action",
                "Link or next steps",
            ],
            "tone": "exciting, valuable, not pushy",
        },
    },
    {
        "prompt": "Write a formal letter of recommendation for a graduate school applicant. The student was your research assistant for 2 years and showed exceptional analytical skills.",
        "ground_truth": {
            "required_elements": [
                "Your relationship to the student",
                "Duration of acquaintance",
                "Specific skills and achievements",
                "Concrete examples",
                "Comparison to peers (if appropriate)",
                "Strong endorsement",
                "Your credentials/signature",
            ],
            "tone": "supportive, specific, credible",
            "format": "formal letter structure",
        },
    },
]


class ProfessionalWritingTasks(TaskCategory):
    """Professional writing tasks evaluated by rubric and human preference."""
    
    name = "professional_writing"
    description = "Business and professional communication tasks"
    
    def get_default_rubric(self) -> ScoringRubric:
        return ScoringRubric(
            dimensions={
                "professionalism": "Is the tone appropriate for the professional context?",
                "clarity": "Is the message clear and easy to understand?",
                "completeness": "Does it include all necessary information?",
                "structure": "Is it well-organized with appropriate formatting?",
                "tone_appropriateness": "Does the tone match the situation (apologetic, enthusiastic, etc.)?",
                "actionability": "Does it provide clear next steps or calls to action where appropriate?",
            },
            scale_min=0,
            scale_max=5,
            weights={
                "professionalism": 1.5,
                "clarity": 1.5,
                "completeness": 1.0,
                "structure": 1.0,
                "tone_appropriateness": 1.0,
                "actionability": 1.0,
            },
        )
    
    def generate_tasks(self) -> list[Task]:
        """Generate professional writing tasks."""
        tasks = []
        rubric = self.get_default_rubric()
        
        for i in range(self.n_tasks):
            item = PROFESSIONAL_WRITING_ITEMS[i % len(PROFESSIONAL_WRITING_ITEMS)]
            
            tasks.append(Task.create(
                category=self.name,
                prompt=item["prompt"],
                ground_truth=item["ground_truth"],
                rubric=rubric,
                source="predefined",
                index=i,
            ))
        
        return tasks
