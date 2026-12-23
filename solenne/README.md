# Solenne

A personal AI app that runs on your own phone. After one download it works without internet, and your chats stay on the
phone. The name comes from *sol*, the sun, and the logo is a split sun.

## Two minds

- **Solenne** is [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), a small open model by Alibaba (Apache 2.0
  licence), with its own name, instructions and lessons. It chats in many languages about anything. It is tiny next to
  ChatGPT or Claude, so it gets facts wrong more often. Check what matters.
- **Your GPT** is the model trained from scratch in [`../gpt`](../gpt). It continues sentences in the style of old
  business books and can't answer questions.

No Claude, no ChatGPT, no account and no running costs.

## Put it on your phone

The app has to be on a website before a phone can install it. GitHub can host it for free:

1. In this repository on GitHub, open **Settings**, then **Pages**.
2. Under **Branch**, choose the branch that holds this folder, keep `/ (root)`, and tap **Save**. Wait a few minutes.
3. On your phone, open the address GitHub shows, with `/solenne/` at the end.
4. Add it to your home screen. iPhone: in Safari, Share, then **Add to Home Screen**. Android: in Chrome, the menu, then
   **Add to Home screen**.
5. Open Solenne from the new icon, and tap **Download Solenne** while on Wi-Fi. It is 507 MB.

The website is public, but it holds only the app. Chats and lessons are saved on each person's own device.

## Files

| File | What it does |
|---|---|
| `index.html` | The whole app: screen, chat, saved chats and lessons |
| `teachers.js` | Business ideas from six well-known teachers, in our own words, with links |
| `gpt.js`, `gpt.json` | Run your GPT in the browser, with the same maths as `gpt.py` |
| `sw.js` | Keeps a copy of the app so it opens offline |
| `manifest.webmanifest`, `logo.*` | The name, colours and icon phones use |
| `test_app.js` | Opens the app at phone size and tries everything; `--real` also chats with the real model |

**Develop yourself** (in the menu) makes Solenne read what you wrote in recent chats and suggest one lesson. You can edit
it, keep it or skip it. Solenne follows kept lessons in every chat. The model itself doesn't change.

The teachers are not connected to this app and don't endorse it. The model runs with
[wllama](https://github.com/ngxson/wllama), which is llama.cpp for browsers.
