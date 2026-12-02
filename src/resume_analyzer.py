from pydantic import BaseModel, Field
from typing import List
from vector_store import vector_store
from langchain_core.prompts import ChatPromptTemplate

class ResumeAnalysis(BaseModel):

	strengths: List[str] = Field(
		description="Strengths of the current resume."
	)

	weaknesses: List[str] = Field(
		description="Weaknesses of the current resume."
	)

	missing_experience: List[str] = Field(
		description="Relevant experience missing from the resume."
	)

	improvements: List[str] = Field(
		description="Specific actions to improve the resume."
	)

# Retrieve the three document categories
resume_docs = vector_store.similarity_search(
	"Current resume and professional experience",
	k=5,
	filter={"category": "resume"}
)

resume_docs = vector_store.similarity_search(
	"Current resume and professional experience",
	k=5,
	filter={"category": "resume"}
)

experience_docs = vector_store.similarity_search(
	"Projects, technical skills, education and work experience",
	k=5,
	filter={"category": "experience"}
)

ideal_docs = vector_store.similarity_search(
	"Professional resume structure, skills and achievements",
	k=5,
	filter={"category": "ideal_resume"}
)


prompt = ChatPromptTemplate.from_messages([
	(
		"system",
		"""
		You are a resume analyst. 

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