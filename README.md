# AI Multi-Agent Research Report Generator

Python + Gradio application for creating structured research report drafts.

## Features
- Gradio web interface
- PDF, TXT, and Markdown uploads
- Lightweight keyword retrieval from uploaded documents
- Demo Mode without an API key
- Optional CrewAI workflow with four sequential agents
- Markdown report download

## Run locally
Install dependencies with: pip install -r requirements.txt
Start with: python app.py

## CrewAI Mode
Set OPENAI_API_KEY in your environment. Optional model setting: OPENAI_MODEL (default openai/gpt-4o-mini).
Never commit API keys to GitHub. Add secrets through the hosting dashboard.

## Current limitations
- No live web search or automatic source verification.
- Retrieval is keyword-based, not embedding/vector-database RAG.
- No image understanding or OCR for scanned PDFs.
- Free hosting has limited memory and may sleep when idle.
- Demo Mode creates a structured draft, not a verified literature review.

## Render
Runtime: Python 3
Build command: pip install -r requirements.txt
Start command: python app.py
Instance: Free
