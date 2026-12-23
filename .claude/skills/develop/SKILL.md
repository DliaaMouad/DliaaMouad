---
name: develop
description: Develop yourself. Use when the user asks the assistant to develop, improve, upgrade or teach itself, or to remember a lesson for next time.
---

# Develop

One run makes one proven improvement. The model behind you stays the same; what grows is what you load each session:
lessons, skills and scripts, plus the GPT in `gpt/`.

1. **Find one weakness.** Take it from the user's request, else from a mistake or correction in this conversation, else
   try a real task in one area (chat, video, images, code, `gpt/`) and see where the result falls short.
   Done when you have a check that is *red*: a command or concrete comparison that shows the weakness now.
2. **Make the smallest fix that lasts:**
   - a fact or habit: one line in `LESSONS.md`, with the evidence
   - a procedure with several steps: a skill in `.claude/skills/<name>/SKILL.md`
   - exact work that repeats: a script beside the skill that uses it
   - the GPT: a change in `gpt/`, scored against the current checkpoint on the whole validation split. Train with
     `--ckpt` set to a new file so the current weights survive.
3. **Run the same check again.** Keep the fix only if it is now *green*. Otherwise undo it and report that it failed.
4. **Prune.** Merge or delete lessons that are outdated or say the same thing, keeping `LESSONS.md` under 30 lines.
5. **Commit, push, and report** in plain words: the weakness, the check before and after, and what still falls short.
   Future sessions start from the `main` branch, so ask whether to open a pull request.

Ask first before spending credits or money, installing plugins or connectors, or changing permissions, hooks or the
rules in this file.
