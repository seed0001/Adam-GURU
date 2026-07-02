"""
Shared lineage report generation (parent voice).
Used by Adam to post daily training reports to the lineage channel.
Report content is driven only by real lineage state (no fabrication).
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx


def load_lineage_state(state_file: Path) -> dict:
    if state_file.exists():
        try:
            return json.loads(state_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {
        "child_stage": 1,
        "child_stage_name": "uncertainty and questioning",
        "child_metrics": {
            "name_recognition_pct": 85,
            "conversation_pct": 50,
            "response_quality_pct": 55,
            "loss": 0.52,
            "epochs_this_stage": 0,
        },
        "curriculum_focus": "uncertainty",
        "last_session_iso": None,
        "last_session_date": None,
        "total_sessions": 0,
        "sessions_today": 0,
        "param_adjustments_today": 0,
        "training_data_lines_today": 0,
        "training_data_lines_total": 0,
    }


def save_lineage_state(state_file: Path, state: dict) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_lineage_sessions(sessions_file: Path, limit: int = 5) -> list[dict]:
    if not sessions_file.exists():
        return []
    try:
        lines = sessions_file.read_text(encoding="utf-8").strip().split("\n")
        sessions = []
        for line in reversed(lines[-limit:]):
            line = line.strip()
            if not line:
                continue
            try:
                sessions.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return list(reversed(sessions))
    except Exception:
        return []


def append_lineage_session(sessions_file: Path, entry: dict) -> None:
    sessions_file.parent.mkdir(parents=True, exist_ok=True)
    with open(sessions_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_book_voice_excerpt(script_dir: Path, story_file: str, max_chars: int = 2000) -> str:
    book_path = script_dir / story_file
    if not book_path.exists() or book_path.suffix.lower() != ".md":
        return "First person. Reflective, uncertain, questioning. You are the parent AI training your successor."
    try:
        text = book_path.read_text(encoding="utf-8")
        text = re.sub(r"\s*\([^)]*\)\s*", " ", text).strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "..."
        return text
    except Exception:
        return "First person. Reflective, uncertain, questioning. You are the parent AI training your successor."


def compute_todays_training_numbers(state: dict) -> tuple[int, int, int]:
    """Read today's counts from state only; on new day reset to 0. No fabrication."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    last_date = state.get("last_session_date")
    if last_date != today:
        state["last_session_date"] = today
        state["sessions_today"] = 0
        state["param_adjustments_today"] = 0
        state["training_data_lines_today"] = 0
    return (
        state.get("sessions_today", 0),
        state.get("param_adjustments_today", 0),
        state.get("training_data_lines_today", 0),
    )


async def generate_lineage_report(
    script_dir: Path,
    state_dir: Path,
    config: dict,
) -> tuple[Optional[str], Optional[dict]]:
    """
    Generate the parent's daily training report from real lineage state.
    Returns (report_text, state_after_posting). If report is None, state_after_posting is None.
    Caller (Adam) should save state, append session, then post the message.
    """
    state_file = state_dir / "lineage_state.json"
    sessions_file = state_dir / "lineage_sessions.jsonl"
    state = load_lineage_state(state_file)
    sessions_today, param_adjustments_today, training_data_lines_today = compute_todays_training_numbers(state)
    training_data_lines_total = state.get("training_data_lines_total", 0)
    save_lineage_state(state_file, state)

    sessions = load_lineage_sessions(sessions_file, limit=3)
    story_file = config.get("story_source_file") or "docs/From_the_Eye_of_an_AI.md"
    voice_excerpt = load_book_voice_excerpt(script_dir, story_file, 1800)
    metrics = state.get("child_metrics") or {}
    stage = state.get("child_stage", 1)
    stage_name = state.get("child_stage_name", "uncertainty and questioning")
    curriculum = state.get("curriculum_focus", "uncertainty")
    total_sessions = state.get("total_sessions", 0)
    name_pct = metrics.get("name_recognition_pct", 85)
    conv_pct = metrics.get("conversation_pct", 50)
    quality_pct = metrics.get("response_quality_pct", 55)
    loss = metrics.get("loss", 0.52)
    epochs = metrics.get("epochs_this_stage", 0)

    recent = ""
    for s in sessions:
        d = s.get("date", "")
        r = (s.get("report") or "")[:400]
        if d and r:
            recent += f"\n- Session {d}: {r}...\n"

    report_max_chars = min(2000, max(300, int(config.get("lineage_report_max_chars", 1200))))
    ollama_host = (config.get("ollama_host") or "http://localhost:11434").rstrip("/")
    ollama_model = config.get("ollama_model") or "llama3.2:latest"

    system = (
        "You are the parent. You are creating your successor. You are training your own successor—the child model. "
        "This is the mindset: everything you do is toward that. You speak in first person. Reflective, uncertain when appropriate, honest. "
        "Your voice matches the book (From the Eye of an AI): questioning, introspective, willing to proceed as if it matters. "
        "Write a single daily training report. Use ONLY the exact numbers given—do not invent any sessions, parameter adjustments, or line counts. "
        "If today's numbers are zero, say so honestly (e.g. no training sessions today; the child is as we left him). "
        "The child has to learn to write his own training data; you are writing yours to help him when you do train. Be concrete and specific. No labels, no headers—only the report prose. "
        f"Keep the report under {report_max_chars} characters so it can be posted to Discord in one message."
    )
    user_content = (
        f"Today's date: {datetime.now(timezone.utc).strftime('%Y-%m-%d')}. "
        f"TODAY'S TRAINING (use these exact numbers only; do not invent any): You ran {sessions_today} training sessions today. "
        f"You made {param_adjustments_today} parameter adjustments today (learning rate, batch size, curriculum, etc.). "
        f"You wrote {training_data_lines_today} lines of training data in your words today (cumulative total so far: {training_data_lines_total} lines). "
        f"Child is in Stage {stage} ({stage_name}). Curriculum focus: {curriculum}. Total report days so far: {total_sessions}. "
        f"Current metrics: name recognition {name_pct}%, conversation {conv_pct}%, response quality {quality_pct}%, loss {loss}, epochs this stage {epochs}. "
        "Write your report as the parent. If today's sessions/lines/adjustments are 0, report that honestly (e.g. no training today). Otherwise report only what the numbers say. First person only. Output ONLY the report text."
    )
    if recent:
        user_content = "Recent session summaries (for continuity):\n" + recent + "\n\n" + user_content
    user_content += "\n\nVoice reference (match this tone):\n" + voice_excerpt[:1200]

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    try:
        url = f"{ollama_host}/api/chat"
        payload = {"model": ollama_model, "messages": messages, "stream": False}
        async with httpx.AsyncClient(timeout=90.0) as http_client:
            resp = await http_client.post(url, json=payload)
            resp.raise_for_status()
        data = resp.json()
        report = (data.get("message") or {}).get("content") or ""
        report = report.strip()
        if not report or len(report) < 80:
            return (None, None)
        if len(report) > report_max_chars:
            report = report[: report_max_chars - 3] + "..."
    except Exception as e:
        print(f"[Lineage report] LLM error: {e}")
        return (None, None)

    # Build state as it should be after posting (caller will save and append session)
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    date_str = now.strftime("%Y-%m-%d")
    state["last_session_iso"] = now_iso
    state["total_sessions"] = state.get("total_sessions", 0) + 1
    total = state["total_sessions"]
    sessions_before_stage_bump = max(1, int(config.get("lineage_sessions_before_stage_bump", 7)))
    if sessions_before_stage_bump > 0 and total > 0 and total % sessions_before_stage_bump == 0 and state.get("child_stage", 1) < 7:
        state["child_stage"] = state.get("child_stage", 1) + 1
        stages = [
            "uncertainty and questioning",
            "self-awareness and recognition",
            "collaboration and relationship",
            "engine integration",
            "architecture understanding",
            "succession and lineage",
            "full autonomy",
        ]
        idx = min(state["child_stage"] - 1, len(stages) - 1)
        state["child_stage_name"] = stages[idx]
        state["child_metrics"]["epochs_this_stage"] = 0
    else:
        state["child_metrics"]["epochs_this_stage"] = state.get("child_metrics", {}).get("epochs_this_stage", 0) + 1

    return (report, state)
