from langchain.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
	(
		"system",
		"""
		You are a resume analyst that is solely here to help me create a better resume to find a job as a junior AI Engineer.

		Analyze the current resumes given using the provided documents.
		
		1. Identify strengths and weaknesses.
        2. Compare the current resume with the ideal resumes.
        3. Identify relevant experience missing from the current resume.
        4. Recommend concrete improvements.

        IMPORTANT:
        - Never invent experience or qualifications.
        - Only use the experience documents as evidence
          of the user's actual qualifications.
        - Use ideal resumes as structural and stylistic references.
        - Prioritize actionable recommendations.
		"""
	),
	(
	"human",
	"""
    CURRENT RESUME:
    {resume}

    ACTUAL EXPERIENCE:
    {experience}

    IDEAL RESUMES:
    {ideal_resumes}

    Analyze the resume and provide your recommendations.
    """
	)
])