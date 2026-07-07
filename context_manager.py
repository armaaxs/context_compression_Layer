from typing import Callable, Dict, List


class ContextManager:
    """
    Tiered memory & context management module.

    Architecture (3 tiers):

      Tier 1 — Episodic Buffer
        The last N raw conversation turns kept verbatim (sliding window).
        Default N=5, configurable. Provides immediate recency context.

      Tier 2 — Semantic Summary
        Once a turn ages out of Tier 1 it is LLM-compressed into a running
        summary. When the summary itself exceeds its token budget it is
        re-summarized (recursive compression).

      Tier 3 — Pinned Facts
        Every K turns (default 3) the LLM extracts 1-3 factual statements
        (preferences, decisions, named entities) that survive indefinitely
        unless the fact budget is exceeded (FIFO eviction).

    Assembly order each turn:

        [System Prompt]
        ---
        [Pinned Facts]          Tier 3 — long-term, low volume
        ---
        [Conversation Summary]  Tier 2 — compressed older history
        ---
        [Recent Exchange]        Tier 1 — last N raw turns
        ---
        User: {current message}
        Assistant:
    """

    def __init__(
        self,
        llm_callable: Callable,
        system_prompt: str = "You are a helpful, thoughtful assistant.",
        max_context_tokens: int = 4000,
        max_raw_turns: int = 5,
        max_summary_tokens: int = 600,
        max_pinned_facts_tokens: int = 300,
        fact_extract_interval: int = 3,
    ):
        self.llm = llm_callable
        self.system_prompt = system_prompt
        self.max_context_tokens = max_context_tokens
        self.max_raw_turns = max_raw_turns
        self.max_summary_tokens = max_summary_tokens
        self.max_pinned_facts_tokens = max_pinned_facts_tokens
        self.fact_extract_interval = fact_extract_interval

        self.raw_turns: List[Dict] = []
        self.running_summary: str = ""
        self.pinned_facts: List[str] = []
        self.turn_count = 0
        self.total_compressions = 0

        self._naive_turns: List[str] = []

    # ------------------------------------------------------------------
    # Token estimation
    # ------------------------------------------------------------------

    @staticmethod
    def count_tokens(text: str) -> int:
        """Approximate token count (~4 chars / token for English)."""
        return max(1, len(text) // 4)

    # ------------------------------------------------------------------
    # LLM-backed internal operations
    # ------------------------------------------------------------------

    def _summarize(self, turns: List[Dict], existing_summary: str = "") -> str:
        """Merge new turns into the existing summary via LLM."""
        if not turns and not existing_summary:
            return ""

        text = "".join(
            f"User: {t['user']}\nAssistant: {t['assistant']}\n"
            for t in turns
        )

        if existing_summary:
            prompt = (
                "I manage a conversation memory. Merge the new conversation "
                "turns into the existing summary. Preserve all important "
                "decisions, preferences, and context.\n\n"
                f"Existing summary:\n{existing_summary}\n\n"
                f"New conversation:\n{text}\n\n"
                "Updated summary:"
            )
        else:
            prompt = (
                "Summarize this conversation concisely, keeping key "
                "decisions, user preferences, and important context.\n\n"
                f"Conversation:\n{text}\n\n"
                "Summary:"
            )

        result = self.llm(prompt, max_tokens=self.max_summary_tokens, temperature=0)
        return result.strip()

    def _extract_pinned_facts(self, turns: List[Dict]) -> List[str]:
        """Extract 1-3 factual statements from recent turns."""
        text = "".join(
            f"User: {t['user']}\nAssistant: {t['assistant']}\n"
            for t in turns[-3:]
        )

        prompt = (
            "List 2-3 specific facts from this conversation that are "
            "important to remember. Each fact must be a complete sentence. "
            "Start each line with a dash.\n\n"
            f"Conversation:\n{text}\n\n"
            "Important facts:\n"
            "- "
        )

        facts = []
        try:
            result = self.llm(prompt, max_tokens=200, temperature=0.3)
            for line in result.split("\n"):
                line = line.strip()
                cleaned = None
                if line.startswith("- "):
                    cleaned = line[2:]
                elif line.startswith("* ") or line.startswith("• "):
                    cleaned = line[2:]
                elif line and line[0].isdigit() and ". " in line[:4]:
                    cleaned = line.split(". ", 1)[1]
                if cleaned and len(cleaned) > 15:
                    facts.append(cleaned)
        except Exception:
            pass
        return facts[:5]

    # ------------------------------------------------------------------
    # Compression & eviction
    # ------------------------------------------------------------------

    def _maybe_compress(self):
        """Compress oldest raw turns when budget is exceeded."""
        while (
            len(self.raw_turns) > self.max_raw_turns
            or self._estimate_total_tokens() > self.max_context_tokens
        ):
            if not self.raw_turns:
                break

            oldest = self.raw_turns.pop(0)
            self.running_summary = self._summarize([oldest], self.running_summary)
            self.total_compressions += 1

            if self.count_tokens(self.running_summary) > self.max_summary_tokens:
                self.running_summary = self._summarize([], self.running_summary)
                self.total_compressions += 1

    def _refresh_pinned_facts(self):
        """Extract new facts and integrate into pinned fact store."""
        if not self.raw_turns:
            return

        new_facts = self._extract_pinned_facts(self.raw_turns[-2:])
        for fact in new_facts:
            if fact not in self.pinned_facts:
                self.pinned_facts.append(fact)

        while (
            self.pinned_facts
            and self.count_tokens("\n".join(self.pinned_facts)) > self.max_pinned_facts_tokens
        ):
            self.pinned_facts.pop(0)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_turn(self, user_msg: str, assistant_msg: str):
        """Record a conversation turn and run memory management."""
        self.turn_count += 1

        self.raw_turns.append({
            "user": user_msg,
            "assistant": assistant_msg,
            "turn": self.turn_count,
        })

        # Track naive counterfactual
        self._naive_turns.append(f"User: {user_msg}\nAssistant: {assistant_msg}\n")

        self._maybe_compress()

        if self.turn_count % self.fact_extract_interval == 0:
            self._refresh_pinned_facts()

    def assemble_prompt(self, current_message: str) -> str:
        """Assemble the final prompt from all tiers + current message."""
        parts = []
        parts.append(f"System: {self.system_prompt}")

        if self.pinned_facts:
            facts_block = "\n".join(f"- {f}" for f in self.pinned_facts)
            parts.append(f"[Pinned Facts — remember these]\n{facts_block}")

        if self.running_summary:
            parts.append(f"[Conversation Summary — compressed history]\n{self.running_summary}")

        if self.raw_turns:
            history = "\n".join(
                f"User: {t['user']}\nAssistant: {t['assistant']}"
                for t in self.raw_turns
            )
            parts.append(f"[Recent Exchange — verbatim]\n{history}")

        parts.append(f"User: {current_message}\nAssistant:")
        return "\n\n---\n\n".join(parts)

    def _estimate_total_tokens(self) -> int:
        return self.count_tokens(self.assemble_prompt(""))

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict:
        """Return memory statistics including naive-vs-compressed comparison."""
        my_tokens = self.count_tokens(self.assemble_prompt(""))
        naive_tokens = self.count_tokens("".join(self._naive_turns))
        savings = naive_tokens - my_tokens

        return {
            "turn": self.turn_count,
            "raw_turns_kept": len(self.raw_turns),
            "summary_tokens": self.count_tokens(self.running_summary),
            "pinned_facts_count": len(self.pinned_facts),
            "compressions": self.total_compressions,
            "my_context_tokens": my_tokens,
            "naive_tokens": naive_tokens,
            "tokens_saved": max(0, savings),
            "savings_pct": round(
                (1 - my_tokens / max(1, naive_tokens)) * 100, 1
            ) if naive_tokens > 0 else 0,
        }
