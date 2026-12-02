from resume_analyzer import *

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
	model="gpt-4.1",
	temperature=0.1
)

structured_llm = llm.with_structured_output(
	ResumeAnalysis
)

analysis_chain = prompt | structured_llm

result = analysis_chain.invoke({
	"resume": "\n".join(
        doc.page_content for doc in resume_docs
    ),

    "experience": "\n".join(
        doc.page_content for doc in experience_docs
    ),

    "ideal_resumes": "\n".join(
        doc.page_content for doc in ideal_docs
    )
})

print(result.model_dump_json(indent=2))