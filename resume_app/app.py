import os
import json
import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="Resume Positioning Tool")
app.mount("/static", StaticFiles(directory="static"), name="static")

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
MODEL = "claude-sonnet-4-6"


class JobInput(BaseModel):
    company: str
    job_description: str


class GenerateInput(BaseModel):
    company: str
    job_description: str
    questions: list[str]
    answers: list[str]
    baseline_resume: str


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.post("/api/questions")
async def get_questions(data: JobInput):
    """Analyze the job description and return 5 targeted questions for the candidate."""
    prompt = f"""You are a career coach helping someone tailor their resume for a specific role.

Company: {data.company}
Job Description:
{data.job_description}

Generate exactly 5 targeted questions to ask the candidate to better understand their background and help position them for this role. The questions should uncover:
- Relevant experience that maps to key requirements
- Quantifiable achievements in similar domains
- Skills or technologies they haven't yet mentioned
- Their unique angle or differentiator for this specific company/role
- Any gaps or concerns to address proactively

Return ONLY a JSON array of 5 question strings, nothing else. Example format:
["Question 1?", "Question 2?", "Question 3?", "Question 4?", "Question 5?"]"""

    message = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )

    text = message.content[0].text.strip()
    try:
        questions = json.loads(text)
        if not isinstance(questions, list) or len(questions) != 5:
            raise ValueError("Expected list of 5")
        return {"questions": questions}
    except (json.JSONDecodeError, ValueError):
        # Try to extract JSON array from the response
        start = text.find("[")
        end = text.rfind("]") + 1
        if start >= 0 and end > start:
            questions = json.loads(text[start:end])
            return {"questions": questions}
        raise HTTPException(status_code=500, detail="Failed to parse questions from AI response")


@app.post("/api/generate")
async def generate_resume(data: GenerateInput):
    """Generate positioning guidance and a tailored resume."""
    qa_text = "\n".join(
        f"Q: {q}\nA: {a}" for q, a in zip(data.questions, data.answers)
    )

    prompt = f"""You are an expert career coach and resume writer. Based on everything below, produce two things:

1. A "Positioning Strategy" section — a short, punchy guide (3-5 bullet points) on how the candidate should present themselves for this specific role and company. Focus on narrative, tone, and what to emphasize.

2. A fully rewritten, tailored resume — take the baseline resume and rewrite/restructure it to best match this role. Keep it truthful but highlight the most relevant experience, reorder bullets by relevance, update the summary/objective, and incorporate insights from the candidate's answers.

---
TARGET COMPANY: {data.company}

JOB DESCRIPTION:
{data.job_description}

CANDIDATE Q&A:
{qa_text}

BASELINE RESUME:
{data.baseline_resume}
---

Return your response in the following JSON format exactly:
{{
  "positioning_strategy": "markdown formatted bullet points here",
  "tailored_resume": "full resume text here, formatted cleanly in plain text / markdown"
}}"""

    message = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )

    text = message.content[0].text.strip()
    try:
        result = json.loads(text)
        return result
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            result = json.loads(text[start:end])
            return result
        raise HTTPException(status_code=500, detail="Failed to parse AI response")
