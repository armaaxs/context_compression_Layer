#!/usr/bin/env python3
"""
Terminal chat interface for the context management demo.
Runs a turn-by-turn conversation using a real LLM API.

Usage:
    export OPENAI_API_KEY="sk-..."
    python3 chat.py
"""

import os
import sys

from openai import OpenAI

from context_manager import ContextManager
from env_loader import load_env

load_env()


def build_llm(client: OpenAI, model: str = "gpt-4o-mini"):
    """Return a callable that sends prompts to the LLM API."""
    def _call(prompt: str, **kwargs) -> str:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        return response.choices[0].message.content
    return _call


def main():
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY not set in .env or environment")
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    # Optionally use a cheaper model for internal summarization & fact extraction
    main_llm = build_llm(client, model="gpt-4o-mini")
    cheap_llm = build_llm(client, model="gpt-4o-mini")

    cm = ContextManager(
        llm_callable=cheap_llm,           # summarization & facts use the cheap model
        system_prompt="You are a helpful assistant with a sharp memory. "
                       "Keep responses concise and natural.",
    )

    # ── Welcome ──────────────────────────────────────────────────────
    banner = r"""
  ╔══════════════════════════════════════════════════════╗
  ║  Memory & Context Management Architecture  (Demo)   ║
  ╚══════════════════════════════════════════════════════╝
    """
    print(banner)
    print(f"  Tier 1 : Episodic Buffer  — last {cm.max_raw_turns} raw turns (sliding window)")
    print(f"  Tier 2 : Semantic Summary  — compressed older history")
    print(f"  Tier 3 : Pinned Facts      — extracted key info")
    print(f"  Model  : gpt-4o-mini")
    print(f"  Budget : {cm.max_context_tokens} tokens total")
    print()

    # ── REPL ─────────────────────────────────────────────────────────
    commands = {"quit", "exit", "stats", "prompt", "help"}
    while True:
        try:
            user_input = input("You  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue

        cmd = user_input.lower()

        if cmd in ("quit", "exit"):
            break

        if cmd == "help":
            print("  Commands:  quit/exit  stats  prompt  help")
            continue

        if cmd == "stats":
            s = cm.get_stats()
            print(f"\n  ── Memory Stats (Turn {s['turn']}) ──")
            print(f"  Raw turns in context  : {s['raw_turns_kept']}")
            print(f"  Summary tokens        : {s['summary_tokens']}")
            print(f"  Pinned facts          : {s['pinned_facts_count']}")
            print(f"  Compressions so far   : {s['compressions']}")
            print(f"  ───────────────────────────────")
            print(f"  Our context tokens    : {s['my_context_tokens']}")
            print(f"  Naive context tokens  : {s['naive_tokens']}")
            print(f"  Tokens saved          : {s['tokens_saved']}  ({s['savings_pct']}%)")
            print()
            continue

        if cmd == "prompt":
            dummy_msg = "test"
            prompt = cm.assemble_prompt(dummy_msg)
            print(f"Assembled prompt ({cm.count_tokens(prompt)} tokens):")
            print(prompt)
            print()
            continue

        # ── Send to model ────────────────────────────────────────────
        print("Model > ", end="", flush=True)

        assembled = cm.assemble_prompt(user_input)
        response = main_llm(assembled, max_tokens=512, temperature=0.7)
        print(response)

        # Record turn
        cm.add_turn(user_input, response)

        # Periodic stat summary
        if cm.turn_count % 5 == 0:
            s = cm.get_stats()
            print(
                f"\n  [Turn {s['turn']} | "
                f"ctx: {s['my_context_tokens']}t | "
                f"naive: {s['naive_tokens']}t | "
                f"saved: {s['savings_pct']}%]"
            )

    # ── Final summary ────────────────────────────────────────────────
    print("\n" + "=" * 54)
    print("  Session Summary")
    print("=" * 54)
    s = cm.get_stats()
    print(f"  Total turns             : {s['turn']}")
    print(f"  Final context tokens    : {s['my_context_tokens']}")
    print(f"  Naive would have been   : {s['naive_tokens']}")
    print(f"  Total savings           : {s['tokens_saved']} tokens ({s['savings_pct']}%)")
    print(f"  Compressions performed  : {s['compressions']}")
    print(f"  Pinned facts extracted  : {s['pinned_facts_count']}")
    print(f"  Raw turns kept in window: {s['raw_turns_kept']}")


if __name__ == "__main__":
    main()
