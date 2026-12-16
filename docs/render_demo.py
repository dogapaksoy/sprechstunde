"""Render docs/demo.png from docs/demo_turns.json (written by docs/demo_turn.py): every
step of two recorded voice turns, the answers the checks rejected, and what was spoken.

    CHROMIUM=/path/to/chrome python docs/render_demo.py   # CHROMIUM optional
"""

import html
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FALLBACK_NOTE = "nothing in the letters confirms an answer, so none is given"


def esc(s: str) -> str:
    return html.escape(str(s))


def step_html(step: dict, previous_model: str | None, replaced: bool = False) -> str:
    a, model = step["action"], step["model"]
    out = ""
    if previous_model and model != previous_model:
        out += f'<div class="escalate">escalated to {esc(model)}</div>'
    tool = a.get("tool")
    if tool == "search_letters":
        query = esc(a.get("query", ""))
        return out + f'<div class="step"><span class="tag">search</span>{query}</div>'
    if tool == "read_letter":
        lid = str(a.get("letter_id", ""))
        what = f"the letter with sentence {lid}" if lid[:1] == "S" and lid[1:].isdigit() else lid
        return out + f'<div class="step"><span class="tag">read</span>{esc(what)}</div>'
    if tool == "answer":
        obs = step.get("observation", "")
        rejected = "NOT spoken" in obs
        reasons = [line[2:] for line in obs.splitlines() if line.startswith("- ")][:1]
        why = f'<div class="why">{esc(reasons[0])}</div>' if reasons else ""
        if replaced and not rejected:
            why = '<div class="why">no date or amount: replaced by the standard sentence</div>'
        cls = "rejected" if rejected or replaced else "accepted"
        label = "rejected" if rejected else "replaced" if replaced else "draft"
        said = esc(a.get("say", ""))
        return out + (f'<div class="step {cls}"><span class="tag">{label}</span>'
                      f'<span class="said">„{said}“</span>{why}</div>')  # fmt: skip
    return out


def turn_html(t: dict) -> str:
    steps, prev = [], None
    last = len(t["steps"]) - 1
    for i, s in enumerate(t["steps"]):
        if "already did exactly this" in s.get("observation", ""):
            prev = s["model"]
            continue  # repeated actions the agent stopped; noise in a picture
        steps.append(step_html(s, prev, replaced=t["fallback"] and i == last))
        prev = s["model"]
    final_cls = "fallback" if t["fallback"] else "spoken"
    note = FALLBACK_NOTE if t["fallback"] else "every date and amount verified in the letter"
    readback = ("readback: Whisper hears the same values"
                if t["readback_ok"] else "readback failed")  # fmt: skip
    return f"""<div class="turn">
      <div class="q"><span class="tag mic">question (Piper voice, heard by Whisper)</span>
        „{esc(t["heard"])}“</div>
      <div class="steps">{''.join(steps)}</div>
      <div class="final {final_cls}"><span class="tag">spoken</span>„{esc(t["spoken"])}“
        <div class="why">{note}{'' if t['fallback'] else ' · ' + readback}</div></div>
    </div>"""


PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
body {{ margin: 0; background: #f6f5f1; color: #1d1d1d;
       font: 14.5px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }}
.wrap {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; padding: 22px; width: 1120px; }}
.turn {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 14px 16px; }}
.tag {{ display: inline-block; font-size: 11px; font-weight: 600; letter-spacing: .04em;
        text-transform: uppercase; border-radius: 4px; padding: 1px 6px; margin-right: 8px;
        background: #eceae4; color: #555; vertical-align: 1px; }}
.q {{ font-weight: 600; margin-bottom: 10px; }}
.q .tag {{ display: block; width: fit-content; margin-bottom: 4px; background: #e3ecf8;
           color: #24518f; }}
.step {{ padding: 5px 0 5px 10px; border-left: 2px solid #ddd; margin-left: 4px; color: #333; }}
.step.rejected {{ border-left-color: #b3261e; }}
.step.rejected .tag {{ background: #f8d7d5; color: #8c1d18; }}
.step.rejected .said {{ text-decoration: line-through #b3261e88; }}
.step .why, .final .why {{ text-decoration: none; display: block; font-size: 12.5px; color: #8c1d18;
                         margin-top: 2px; }}
.escalate {{ margin: 6px 0 6px 4px; font-size: 12px; font-weight: 600; color: #6b4f00;
            background: #fdf0c8; border-radius: 4px; padding: 2px 8px; width: fit-content; }}
.final {{ margin-top: 10px; border-radius: 6px; padding: 8px 10px; font-weight: 600; }}
.final.spoken {{ background: #e3f3e4; }}
.final.spoken .tag {{ background: #c3e6c6; color: #1b5e20; }}
.final.spoken .why {{ color: #2e7d32; }}
.final.fallback {{ background: #eef1f6; }}
.final.fallback .tag {{ background: #d6dde9; color: #334; }}
.final.fallback .why {{ color: #445; }}
</style></head><body><div class="wrap">{turns}</div></body></html>"""


def main() -> None:
    from playwright.sync_api import sync_playwright

    turns = json.loads((ROOT / "docs/demo_turns.json").read_text(encoding="utf-8"))
    page = PAGE.format(turns="".join(turn_html(t) for t in turns))
    out = ROOT / "docs/demo.png"
    with sync_playwright() as p:
        exe = os.environ.get("CHROMIUM")
        b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        pg = b.new_page(viewport={"width": 1164, "height": 400}, device_scale_factor=2)
        pg.set_content(page)
        pg.locator(".wrap").screenshot(path=str(out))
        b.close()
    print(out)


if __name__ == "__main__":
    main()
