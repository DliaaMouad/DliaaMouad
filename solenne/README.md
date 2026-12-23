# Solenne

A phone-first assistant app: chat, saved chats, lessons it keeps, and a mode that runs the GPT from
[`../gpt`](../gpt) on your own phone. The name comes from *sol*, the sun, and the logo is a split sun.

| File | What it does |
|---|---|
| `index.html` | The whole app: screen, chat, saved chats and lessons |
| `teachers.js` | Business ideas from six well-known teachers, in our own words, with links |
| `gpt.js` | Runs your GPT in the browser, with the same maths as `gpt.py` |
| `gpt.json` | The trained model, shrunk to 2.5 MB |
| `logo.svg` | The logo |
| `test_app.js` | Opens the app at phone size and tries everything, using a stand-in for Claude |

**The two minds.** "Solenne" is Claude, reached through your own Claude account, so chatting counts toward your Claude
usage. "Your GPT" is the small model trained here. It continues sentences in the style of old business books and
can't answer questions.

**Develop yourself.** Tap the button in the menu, or type it. Solenne reads your recent chats, suggests one lesson, and
follows it in every later chat if you keep it. You can delete lessons at any time.

**Where it runs.** It is published as a private page on claude.ai, which is what lets it reach Claude and save chats.
Opened anywhere else, only "Your GPT" works.

The teachers are not connected to this app and don't endorse it.

**After training the GPT again**, from the `gpt` folder:

```bash
python export.py business.pt ../solenne/gpt.json
node ../solenne/test_app.js
```
