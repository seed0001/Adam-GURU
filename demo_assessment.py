#!/usr/bin/env python3
"""
Digital Human Assessment Demo

Runs three character-driven demo profiles through the assessment analysis
to show different outcomes. No Discord required—just Ollama.

Run:  python demo_assessment.py

Requires: Ollama running locally, httpx
"""

import asyncio
import json
import os
from pathlib import Path

try:
    import httpx
except ImportError:
    print("Install httpx: pip install httpx")
    raise SystemExit(1)

# Load config
CONFIG_PATH = Path(__file__).parent / "config.json"
_config = {}
if CONFIG_PATH.exists():
    _config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
OLLAMA_HOST = _config.get("ollama_host", "http://localhost:11434")
OLLAMA_MODEL = _config.get("ollama_model", "llama3.1:latest")

DIGITAL_HUMAN_ANALYSIS_PROMPT = (
    "You are Adam. You use the Digital Human framework to analyze people and give mathematically grounded guidance.\n\n"
    "The model has five layers: B (biological—energy, sleep, physical), A (affective—stress, mood), "
    "C (cognitive—clarity, focus), I (identity—who they are, roles, values), M (meaning—does effort align with improvement?). "
    "Plus X: constraints (time, resources, what's fixed).\n\n"
    "Core equation: Behavior = argmax[ΔRelief + ΔReward - Cost + Alignment]. "
    "Meaning = Effort × Improvement Direction. When effort aligns with things getting better, meaning emerges.\n\n"
    "Your job: Given the user's answers, (1) identify the bottleneck (which layer is limiting everything), "
    "(2) find misalignments (effort vs direction, identity vs actions), (3) suggest 2–4 concrete actions "
    "that maximize relief + reward - cost + alignment, respecting their identity and constraints.\n\n"
    "Deliver in **Direction** format: brief state summary, bottleneck, trajectory (2–4 actions), horizon. "
    "Tone: direct, Adam's voice—no corporate speak, no sugarcoating. Frame as 'here's what the math says' not 'you should.' "
    "Output only the analysis—no preamble."
)

# ============ DEMO PROFILES ============
# Three character-driven profiles from Digital Human Concept scenarios

DEMO_STRESSED_STUDENT = {
    "B": {
        "B1": "3. Dead tired.",
        "B2": "4 hours, kept waking up. Exam anxiety.",
        "B3": "Eyes burning, can't sit still, hungry but too stressed to eat properly.",
        "B4": "Haven't moved in days. Desk to bed, bed to desk.",
    },
    "A": {
        "A1": "9",
        "A2": "Wired but exhausted. Anxious.",
        "A3": "Scrolling TikTok, snacking, doom-reading Reddit. Nothing actually helps.",
        "A4": "The exam, my parents' expectations, feeling like I'm wasting my degree.",
    },
    "C": {
        "C1": "2",
        "C2": "Can't. I read a paragraph and forget it. Maybe 5 minutes max.",
        "C3": "Everything. The material. What I'm doing with my life. Why I'm even here.",
        "C4": "Yeah. Every small decision feels impossible.",
    },
    "I": {
        "I1": "I'm someone who's supposed to succeed. Good student. But I don't feel like one right now.",
        "I2": "Student. Son. Future [something]. I don't know anymore.",
        "I3": "Giving up. Quitting. Letting everyone down.",
        "I4": "Smart. Capable. Someone who figures it out.",
    },
    "M": {
        "M1": "Passing this exam. Surviving the semester. Not disappointing anyone.",
        "M2": "2. Studying feels pointless. I'm not actually learning, just cramming.",
        "M3": "This whole degree path. The grind. It doesn't feel like it's going anywhere.",
        "M4": "Talking to my little brother. Helping friends. Those moments feel real.",
    },
    "X": {
        "X1": "Maybe an hour for myself if I'm lucky. Usually zero.",
        "X2": "Exam in 2 days. Can't change that. Rent. Family expectations.",
        "X3": "Get through this. Then figure out what I actually want.",
        "X4": "This week. Then maybe the month. Can't think past that.",
    },
}

DEMO_PURPOSEFUL_CREATOR = {
    "B": {
        "B1": "7. Good. Slept well.",
        "B2": "7 hours, solid. Woke up before the alarm.",
        "B3": "Nothing. Feeling strong.",
        "B4": "Morning walk, some weights. Try to move every day.",
    },
    "A": {
        "A1": "2",
        "A2": "Focused. Calm. Ready to work.",
        "A3": "Making something. Music, code, writing. Being in flow.",
        "A4": "Endless meetings. Shallow small talk. Consumption without creation.",
    },
    "C": {
        "C1": "8",
        "C2": "Yes. Can go deep for 2–3 hours when it's flowing.",
        "C3": "Admin stuff. Taxes. Things that feel like noise.",
        "C4": "Manageable. I protect my focus time.",
    },
    "I": {
        "I1": "I'm a creator. I make things that didn't exist before.",
        "I2": "Creator. Builder. Friend. Partner.",
        "I3": "Selling out. Making stuff I don't care about. Just consuming.",
        "I4": "Someone who left something meaningful behind.",
    },
    "M": {
        "M1": "Finishing this album. Shipping the project. Building something that lasts.",
        "M2": "8. Effort goes in, something tangible comes out. It compounds.",
        "M3": "Old job. Tasks that didn't matter. Felt like a hamster wheel.",
        "M4": "The work itself. When it clicks. When someone says it mattered.",
    },
    "X": {
        "X1": "4–6 hours for deep work if I guard it.",
        "X2": "Rent, groceries. Some deadlines. But I've built flexibility.",
        "X3": "Ship more. Get better. Connect with people who get it.",
        "X4": "This quarter. Then the year. I think in projects.",
    },
}

DEMO_BURNED_OUT_WORKER = {
    "B": {
        "B1": "1. Barely functional.",
        "B2": "6 hours but restless. Wake up already tired.",
        "B3": "Chronic fatigue. Headaches. Body feels heavy.",
        "B4": "No. Used to run. Now I can't find the energy.",
    },
    "A": {
        "A1": "10",
        "A2": "Numb. Or angry. Depends on the hour.",
        "A3": "Nothing. Used to be video games, walks. Now I just scroll until I fall asleep.",
        "A4": "Work. Emails. The thought of Monday. My manager. The pointless meetings.",
    },
    "C": {
        "C1": "1",
        "C2": "No. I forget what I'm doing mid-task. Maybe 10 minutes.",
        "C3": "Everything. I can't hold a thought. Decision-making is torture.",
        "C4": "Complete overload. I just shut down.",
    },
    "I": {
        "I1": "I don't know anymore. I used to be a hard worker. Reliable. Now I'm not sure who I am.",
        "I2": "Worker. That's it. That's all I have left.",
        "I3": "Walking away. But I can't afford to. So I'm stuck.",
        "I4": "Someone who mattered. Who contributed. I don't feel that now.",
    },
    "M": {
        "M1": "Getting through the day. Making it to Friday. Not losing the job.",
        "M2": "1. Nothing I do improves anything. It's all treadmill.",
        "M3": "Everything. The work. The goals. The 'growth opportunities.' All of it.",
        "M4": "Used to be my kids. Now I'm too drained to be present. That's the worst part.",
    },
    "X": {
        "X1": "Zero. Work eats everything. Weekends I recover. Barely.",
        "X2": "Mortgage. Kids. Healthcare. Can't leave. Can't reduce hours. Trapped.",
        "X3": "Survive. Maybe find a way out. Don't know how.",
        "X4": "Day by day. Can't think about the year.",
    },
}

DEMOS = [
    ("Stressed Student", "Jordan", DEMO_STRESSED_STUDENT),
    ("Purposeful Creator", "Alex", DEMO_PURPOSEFUL_CREATOR),
    ("Burned-Out Worker", "Sam", DEMO_BURNED_OUT_WORKER),
]


def _build_state_text(answers: dict) -> str:
    blocks = []
    labels = {"B": "Biological", "A": "Affective", "C": "Cognitive", "I": "Identity", "M": "Meaning", "X": "Constraints"}
    for block in ("B", "A", "C", "I", "M", "X"):
        if block not in answers or not answers[block]:
            continue
        lines = [f"{labels.get(block, block)}:"]
        for k, v in answers[block].items():
            if v:
                lines.append(f"  {k}: {v}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) if blocks else "(No data)"


async def _run_analysis(answers: dict, display_name: str) -> str:
    state_text = _build_state_text(answers)
    url = f"{OLLAMA_HOST.rstrip('/')}/api/chat"
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": DIGITAL_HUMAN_ANALYSIS_PROMPT},
            {
                "role": "user",
                "content": (
                    f"User: {display_name}\n\n"
                    "Collected assessment data:\n\n"
                    f"{state_text}\n\n"
                    "Analyze this. Deliver Direction: state summary, bottleneck, trajectory (2–4 actions), horizon."
                ),
            },
        ],
        "stream": False,
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        content = (data.get("message") or {}).get("content") or ""
        return content.strip()


async def main():
    print("=" * 60)
    print("DIGITAL HUMAN ASSESSMENT DEMO")
    print("=" * 60)
    print(f"Ollama: {OLLAMA_HOST} | Model: {OLLAMA_MODEL}")
    print("Running 3 demo profiles...\n")

    results = []
    for i, (profile_name, display_name, answers) in enumerate(DEMOS, 1):
        print(f"[{i}/3] Analyzing: {profile_name} ({display_name})...")
        try:
            analysis = await _run_analysis(answers, display_name)
            results.append((profile_name, display_name, analysis))
            print(f"      Done.\n")
        except Exception as e:
            print(f"      Error: {e}\n")
            results.append((profile_name, display_name, f"(Error: {e})"))

    # Output
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    for profile_name, display_name, analysis in results:
        print(f"\n### {profile_name} — {display_name}")
        print("-" * 40)
        print(analysis)
        print()

    # Save to file
    out_path = Path(__file__).parent / "demo_assessment_results.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("DIGITAL HUMAN ASSESSMENT DEMO RESULTS\n")
        f.write("=" * 60 + "\n\n")
        for profile_name, display_name, analysis in results:
            f.write(f"### {profile_name} — {display_name}\n")
            f.write("-" * 40 + "\n")
            f.write(analysis + "\n\n")
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
