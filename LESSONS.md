# Lessons

One line each: what to do, then the evidence.

- Export video with `-pix_fmt yuv420p -movflags +faststart`, so it plays on phones and starts before it has fully
  downloaded. A plain 4K export failed both checks; with these flags it passed.
- Leave the CPU alone while `gpt/` trains. Running checks beside it stretched 250 steps from about 90 s to 360 s.
