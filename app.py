import os
import re
from pathlib import Path

import gradio as gr
from pypdf import PdfReader

APP_TITLE = "AI Multi-Agent Research Report Generator"


def read_uploaded_files(files):
    sections = []
    for item in files or []:
        path = getattr(item, "name", None) or str(item)
        suffix = Path(path).suffix.lower()
        try:
            if suffix == ".pdf":
                text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
            elif suffix in {".txt", ".md"}:
                text = Path(path).read_text(encoding="utf-8", errors="ignore")
            else:
                continue
            if text.strip():
                sections.append(f"\n--- {Path(path).name} ---\n{text[:20000]}")
        except Exception as exc:
            sections.append(f"\n[Could not read {Path(path).name}: {exc}]")
    return "\n".join(sections)


def retrieve_chunks(topic, text, limit=5):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    chunks = [text[i:i + 1000] for i in range(0, len(text), 850)]
    terms = set(re.findall(r"[A-Za-z0-9]{3,}|[\u4e00-\u9fff]{2,}", topic.lower()))
    ranked = sorted(chunks, key=lambda chunk: sum(chunk.lower().count(t) for t in terms), reverse=True)
    return "\n\n".join(ranked[:limit])


def demo_report(topic, context, sources):
    return f"""# Research Report: {topic}

## 1. Research focus
This is a demonstration draft. It has not performed live web research or verified external sources.

## 2. Real-world problem and background
Describe the problem related to {topic}, who is affected, and why it matters. Add verified facts and statistics before using this in an academic submission.

## 3. Evidence from uploaded documents
{context[:7000] if context else "No supporting documents were uploaded."}

## 4. Analysis
- Identify recurring themes and important evidence.
- Separate supported findings from assumptions.
- Compare benefits, risks, and implementation challenges.
- Identify missing information requiring further research.

## 5. Key findings and contributions
Use uploaded evidence and independently verified sources to develop this section. This demo does not invent findings.

## 6. Limitations and areas for improvement
- Demo Mode does not perform live web search.
- Retrieval uses keyword matching, not a vector database.
- Scanned PDFs and text inside images are not interpreted.
- Verify every factual claim and citation before submission.

## 7. Sources supplied by the user
{sources.strip() or "No source URLs supplied."}

## 8. Suggested next steps
1. Collect credible academic papers and official reports.
2. Record complete citations.
3. Compare evidence across sources.
4. Review the report for accuracy and academic integrity.

**Mode:** Demo Mode. This is a structured draft, not a verified literature review.
"""


def crew_report(topic, context, sources):
    from crewai import Agent, Crew, Process, Task, LLM

    llm = LLM(
        model=os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini"),
        api_key=os.environ["OPENAI_API_KEY"],
        temperature=0.2,
    )
    research = Agent(
        role="Research Organizer",
        goal="Organize supplied evidence and identify research questions without inventing sources.",
        backstory="You carefully distinguish evidence from assumptions.",
        llm=llm, verbose=False, allow_delegation=False,
    )
    analyst = Agent(
        role="Critical Analyst",
        goal="Analyze supplied material, identify themes, findings, limitations, and gaps.",
        backstory="You are rigorous and evidence-focused.",
        llm=llm, verbose=False, allow_delegation=False,
    )
    writer = Agent(
        role="Academic Report Writer",
        goal="Write a clear structured report based only on supplied material.",
        backstory="You write balanced academic drafts and never fabricate citations.",
        llm=llm, verbose=False, allow_delegation=False,
    )
    reviewer = Agent(
        role="Report Reviewer",
        goal="Review clarity, completeness, limitations, and unsupported claims.",
        backstory="You are a strict academic editor.",
        llm=llm, verbose=False, allow_delegation=False,
    )
    t1 = Task(
        description="Topic: {topic}\nDocument excerpts:\n{context}\nUser-provided source URLs (not verified):\n{sources}\nCreate an evidence map and list missing evidence. Do not invent sources.",
        expected_output="Evidence map, research questions, and evidence gaps.",
        agent=research,
    )
    t2 = Task(
        description="Analyze the evidence map. Identify themes, supported findings, limitations, and possible improvements. Do not add unsupported facts.",
        expected_output="Critical analysis with findings and limitations.",
        agent=analyst, context=[t1],
    )
    t3 = Task(
        description="Write a Markdown report with background/problem, methods if applicable, findings, contributions, limitations, improvements, and supplied sources. Mark missing details for verification.",
        expected_output="Structured Markdown research report.",
        agent=writer, context=[t1, t2],
    )
    t4 = Task(
        description="Review the draft. Qualify unsupported claims. Do not fabricate bibliographic details. Add a verification checklist.",
        expected_output="Corrected final Markdown report.",
        agent=reviewer, context=[t1, t2, t3],
    )
    crew = Crew(
        agents=[research, analyst, writer, reviewer],
        tasks=[t1, t2, t3, t4],
        process=Process.sequential,
        verbose=False,
    )
    return str(crew.kickoff(inputs={
        "topic": topic,
        "context": context[:12000],
        "sources": sources[:4000],
    }))


def generate(topic, files, sources, mode):
    topic = (topic or "").strip()
    if not topic:
        raise gr.Error("Please enter a research topic.")
    source_text = read_uploaded_files(files)
    context = retrieve_chunks(topic, source_text)
    if mode == "Demo Mode" or not os.getenv("OPENAI_API_KEY"):
        result = demo_report(topic, context, sources or "")
    else:
        try:
            result = crew_report(topic, context, sources or "")
        except Exception as exc:
            result = (
                "## CrewAI run failed\n"
                f"Error: {exc}\n\n"
                "Check the OPENAI_API_KEY setting in Render. You can switch to Demo Mode to test the app."
            )
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", topic[:45]).strip("_") or "research"
    output = f"/tmp/{safe}_report.md"
    Path(output).write_text(result, encoding="utf-8")
    return result, output


with gr.Blocks(title=APP_TITLE, theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# " + APP_TITLE + "\n"
        "Upload PDF, TXT, or Markdown notes and generate a structured report. "
        "Document retrieval currently uses lightweight keyword matching."
    )
    with gr.Row():
        topic = gr.Textbox(label="Research topic", placeholder="e.g. AI applications in retail", scale=2)
        mode = gr.Radio(["Demo Mode", "CrewAI Mode"], value="Demo Mode", label="Generation mode", scale=1)
    files = gr.File(
        label="Supporting documents (PDF, TXT, MD)",
        file_count="multiple",
        file_types=[".pdf", ".txt", ".md"],
        type="filepath",
    )
    sources = gr.Textbox(
        label="Source URLs (optional)",
        placeholder="Paste source URLs, one per line. They are not automatically verified.",
        lines=3,
    )
    button = gr.Button("Generate Research Report", variant="primary")
    report = gr.Markdown()
    download = gr.File(label="Download report (Markdown)")
    button.click(
        generate,
        inputs=[topic, files, sources, mode],
        outputs=[report, download],
        show_progress="hidden",
    )
    gr.Markdown(
        "---\n"
        "CrewAI Mode requires OPENAI_API_KEY configured in the hosting dashboard. "
        "Demo Mode works without a key. This version does not perform live web search, "
        "image understanding, OCR, or vector-database RAG. Do not upload confidential documents."
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    demo.launch(server_name="0.0.0.0", server_port=port)
