"""What the phone-side assistant does for the wearer, as prompts to a local model.

Every task runs on the phone with open weights; the inputs are the wearer's
own phone microphone (speech recognition), the glasses' cue events, and, only
when the wearer asks, one camera frame.
"""

from __future__ import annotations

from assistant.llm import Reply, Server

STYLE = ("You run privately on the wearer's phone for a pair of assistive smart glasses. "
         "Your answer is read aloud into an earpiece, so keep it short and plain.")


def translate(llm: Server, text: str, target: str = "English") -> Reply:
    return llm.chat(f"{STYLE} Translate the user's text into {target}. Output only the translation.", text)


def suggest_replies(llm: Server, heard: str, cues: list[str]) -> Reply:
    """Three short replies, using what the partner said and how they looked."""
    seen = ", ".join(cues) if cues else "nothing notable"
    return llm.chat(
        f"{STYLE} The wearer finds conversation hard. Propose three different short replies "
        "(at most 12 words each) the wearer could say next that fit what was said and how the other "
        "person looked. Output only the three replies, one per line, with no introduction or numbering.",
        f"The other person said: \"{heard}\"\nThe glasses observed about them: {seen}.")


def describe_scene(llm: Server, image_jpeg: bytes) -> Reply:
    # The prompt must not presuppose content: asking for "people, where they
    # are, what they are doing" made the model invent a street scene for a
    # single face on a grey background.
    return llm.chat(
        f"{STYLE} The wearer is blind or has low vision. Describe only what is clearly visible in the "
        "image; never guess or add things that are not there, and say so if the image is unclear.",
        "What is in front of me? Answer in one sentence.",
        image_jpeg=image_jpeg, max_tokens=64)
