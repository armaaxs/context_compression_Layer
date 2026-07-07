#!/usr/bin/env python3
"""
Runs a 20-turn conversation through the context manager via OpenRouter.
Logs everything for the Q3b excerpt.
"""

import os
import sys
import time
from datetime import UTC, datetime

from openai import OpenAI

from context_manager import ContextManager
from env_loader import load_env

load_env()

# ── Config ──────────────────────────────────────────────────────────
API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not API_KEY:
    print("Error: OPENROUTER_API_KEY not set in .env or environment")
    sys.exit(1)

MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
BASE_URL = "https://openrouter.ai/api/v1"
CALL_DELAY = 2.5

LOG_FILE = "demo_log.txt"
PROMPT_EXCERPT_FILE = "prompt_at_turn_15.txt"
# ─────────────────────────────────────────────────────────────────────

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


def call_llm(prompt: str, **kwargs) -> str:
    """Single-turn LLM call with retry & backoff."""
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )
            content = resp.choices[0].message.content or ""
            if content.strip():
                return content.strip()
            # fallback: some models put the answer in "reasoning"
            reasoning = resp.choices[0].message.reasoning or ""
            if reasoning.strip():
                # strip the meta-talk and return final line
                lines = [l for l in reasoning.split("\n") if l.strip()]
                return lines[-1].strip() if lines else reasoning.strip()
            return "[empty response]"
        except Exception as e:
            wait = min(8 * (attempt + 1), 30)
            print(f"  [API error, retry {attempt+1}/5 in {wait}s: {str(e)[:80]}]",
                  file=sys.stderr)
            time.sleep(wait)
    return "[API call failed]"


# ── Context Manager ─────────────────────────────────────────────────
#  Smaller window so compression kicks in early and visibly.
cm = ContextManager(
    llm_callable=call_llm,
    system_prompt="You are a helpful assistant. Keep responses concise (2-4 sentences).",
    max_context_tokens=3000,
    max_raw_turns=4,
    max_summary_tokens=400,
    max_pinned_facts_tokens=250,
    fact_extract_interval=2,
)

# ── 20-turn conversation ────────────────────────────────────────────
conversation = [
    "Hi! I'm starting a new project and could use some advice.",
    "I'm building a mobile app for tracking daily habits. What's the most important feature I should focus on first?",
    "I think streaks are really motivating. I personally love hiking — should I add outdoor activity tracking too?",
    "I went hiking in Yosemite last month. The name 'TrailBlazer' came to me on the trail.",
    "What about notifications — morning or evening? I'm a 5am riser so morning check-ins work best for me.",
    "My name's Arjun, I'm a product designer in San Francisco. Bootstrapping this solo with no investors.",
    "Tech stack question: React Native vs Swift? Cost is a huge factor since I'm funding this myself.",
    "I want to launch a beta by March. Does that timeline sound realistic for a solo founder?",
    "For monetization I'm thinking $3/month subscription. My friend Priya thinks that's too low.",
    "Priya also suggested adding social features — like competing with friends on streaks.",
    "I'm worried about privacy though. Not everyone wants to share their habits publicly.",
    "She also wants AI-based habit suggestions. That'd raise my costs significantly.",
    "Going back to tech stack — is there any strong reason NOT to use React Native for this?",
    "What's the #1 mistake first-time app builders make? I want to avoid it.",
    "Marketing strategy: should I launch on Product Hunt or build an audience first on Twitter?",
    "I'm thinking of starting with iOS only and adding Android later. Smart or dumb?",
    "Quick memory check: can you tell me my name, where I work, and what I'm calling my app?",
    "I'm reconsidering the $3/month subscription. Maybe a one-time purchase instead?",
    "What about gamification — badges, levels, leaderboards? Too cliché or worth doing?",
    "Final question: should I focus on building the MVP first or start getting beta testers now?",
]

log_lines = []


def log(text: str = ""):
    ts = datetime.now(UTC).strftime("%H:%M:%S")
    line = f"[{ts}] {text}"
    log_lines.append(line)
    print(line)


# ── Run ─────────────────────────────────────────────────────────────
log("=" * 60)
log("CONTEXT MANAGEMENT DEMO — 20 TURNS")
log(f"Model: {MODEL}  |  max_raw_turns={cm.max_raw_turns}  |  max_context_tokens={cm.max_context_tokens}")
log("=" * 60)

for i, user_msg in enumerate(conversation, 1):
    log(f"\n{'─' * 50}")
    log(f"TURN {i}")
    log(f"User  > {user_msg}")

    # ── Get model response ──
    assembled = cm.assemble_prompt(user_msg)
    assistant_reply = call_llm(assembled, max_tokens=512, temperature=0.7)
    log(f"Model > {assistant_reply}")
    time.sleep(CALL_DELAY)

    # ── Record turn (triggers compression / fact extraction) ──
    cm.add_turn(user_msg, assistant_reply)
    stats = cm.get_stats()

    log(
        f"[turn {stats['turn']}: "
        f"raw={stats['raw_turns_kept']}, "
        f"summary_tk={stats['summary_tokens']}, "
        f"facts={stats['pinned_facts_count']}, "
        f"my_tk={stats['my_context_tokens']}, "
        f"naive_tk={stats['naive_tokens']}, "
        f"saved={stats['savings_pct']}%]"
    )
    if stats["summary_tokens"] > 4:
        log(f"  ⬆  summary active ({stats['summary_tokens']} tokens)")
    if stats["pinned_facts_count"] > 0:
        log(f"  📌  pinned facts: {stats['pinned_facts_count']} stored")

    # Save assembled prompt at turn 15 for the excerpt
    if i == 15:
        assembled_now = cm.assemble_prompt(user_msg)
        with open(PROMPT_EXCERPT_FILE, "w") as f:
            f.write(assembled_now)
        log(f"  → Assembled prompt structure saved to {PROMPT_EXCERPT_FILE}")

    time.sleep(CALL_DELAY)

# ── Final summary ───────────────────────────────────────────────────
log("\n" + "=" * 60)
log("SESSION SUMMARY")
log("=" * 60)
s = cm.get_stats()
for k, v in s.items():
    log(f"  {k}: {v}")

log(f"\nPinned facts ({len(cm.pinned_facts)}):")
for j, fact in enumerate(cm.pinned_facts, 1):
    log(f"  {j}. {fact}")

log(f"\nRunning summary (end):")
log(f"  {cm.running_summary[:500] if cm.running_summary else '(empty)'}")

# Persistent log
with open(LOG_FILE, "w") as f:
    f.write("\n".join(log_lines))

log(f"\nFull log → {LOG_FILE}")
