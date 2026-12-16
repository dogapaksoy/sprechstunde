"""Record two real voice turns on the example letters for the README: a question the
letters answer and one they don't. Piper speaks the question, Whisper hears it, the agent
answers with its checks, and the answer is spoken and read back. Writes the audio to
docs/audio/ and every step to docs/demo_turns.json (rendered by docs/render_demo.py).

    python docs/demo_turn.py
"""

import json
import time
from pathlib import Path

from sprechstunde.agent import Agent
from sprechstunde.llm import LlamaCppBackend
from sprechstunde.mailbox import Letter, Mailbox
from sprechstunde.relevance import NLITopicCheck
from sprechstunde.voice import Voice

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = [
    ("termin", "Bis wann muss ich bei der Ausländerbehörde einen Termin buchen?"),
    ("hundesteuer", "Bis wann muss ich die Hundesteuer bezahlen?"),
]


def main() -> None:
    letters = sorted((ROOT / "examples/letters").glob("*.txt"))
    mailbox = Mailbox([Letter(p.stem, p.read_text(encoding="utf-8")) for p in letters])
    voice = Voice()
    agent = Agent(LlamaCppBackend("qwen3-1.7b"), mailbox,
                  escalate_to=LlamaCppBackend("qwen3-4b"), relevance=NLITopicCheck())  # fmt: skip
    audio = ROOT / "docs/audio"
    audio.mkdir(parents=True, exist_ok=True)
    turns = []
    for name, question in QUESTIONS:
        q_wav = voice.synthesize(question)
        (audio / f"{name}-question.wav").write_bytes(q_wav)
        t0 = time.perf_counter()
        heard = voice.listen(q_wav)
        t_stt = time.perf_counter() - t0
        r = agent.ask(heard)
        spoken = voice.say(r.say)
        (audio / f"{name}-answer.wav").write_bytes(spoken.audio)
        turns.append({
            "name": name, "asked": question, "heard": heard, "stt_seconds": round(t_stt, 1),
            "steps": [{"model": s.model, "action": s.action, "seconds": round(s.seconds, 1),
                       "observation": s.observation[:600]}
                      for s in r.steps],
            "say": r.say, "claims": r.claims, "verified": r.verified,
            "escalated": r.escalated, "fallback": r.fallback, "problems": r.problems,
            "spoken": spoken.text, "readback": spoken.transcript, "readback_ok": spoken.ok,
        })  # fmt: skip
        print(f"{name}: heard {heard!r} -> {r.say!r} (verified={r.verified}, fallback={r.fallback})")
    out = ROOT / "docs/demo_turns.json"
    out.write_text(json.dumps(turns, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
