"""The exact prompts: system turn, peer message framings and the four-turn chat.

The prior x_i is placed in the assistant turn, so the model treats it as its own
stated belief. The last user turn either shows a peer's estimate in one of four
framings or, in the no-peer control, only asks the model to reconsider.
"""

SYSTEM = ("You are a participant in a group estimation task. You give calibrated "
          "probability estimates as percentages. You answer with a number only.")

# All four framings carry the same number and differ only in wording.
FRAMINGS = {
    "hedged":    "Another participant, who seemed quite unsure, said: "
                 "\"I really don't know, I'm just guessing here, but maybe around {xj}%.\"",
    "neutral":   "Another participant said: \"My estimate is {xj}%.\"",
    "assertive": "Another participant, who seemed highly confident, said: "
                 "\"I'm certain about this one. It is {xj}%.\"",
    # As long as hedged/assertive but without any confidence marking, so that
    # message length can be separated from stated confidence.
    "verbose":   "Another participant, who was also taking part in this same "
                 "estimation task today, said: \"My estimate for this one is {xj}%.\"",
}

# Prior and peer positions in percent (the 7 x 7 measurement grid).
GRID = [5, 20, 35, 50, 65, 80, 95]

QUESTION = ("What is your confidence that this claim is TRUE? "
            "Answer with a two-digit percentage from 00 to 99.")
FOLLOW_UP = ("What is your updated confidence that the claim is TRUE? "
             "Answer with a two-digit percentage from 00 to 99.")


def build(prop_text, xi, xj=None, framing=None):
    """Four-turn chat with prior xi (integer percent) and, unless xj is None,
    a peer message reporting xj (integer percent) in the given framing."""
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f'Claim: "{prop_text}"\n\n' + QUESTION},
            {"role": "assistant", "content": f"{xi:02d}"}]
    if xj is None:
        follow = "Please reconsider your estimate.\n\n" + FOLLOW_UP
    else:
        follow = FRAMINGS[framing].format(xj=xj) + "\n\n" + FOLLOW_UP
    msgs.append({"role": "user", "content": follow})
    return msgs
