# Mouad

A personal AI app that runs on your own phone. After one download it works without internet, and your chats stay on the
phone.

## Two minds

- **Mouad** is [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), a small open model by Alibaba (Apache 2.0
  licence), with its own name, instructions and lessons. It chats in many languages about anything. It is tiny next to
  ChatGPT or Claude, so it gets facts wrong more often. Check what matters.
- **Your GPT** is the model trained from scratch in [`../gpt`](../gpt). It continues sentences in the style of old
  business books and can't answer questions.

No Claude, no ChatGPT, no account and no running costs.

## Put it on an Android phone

You need Android 10 or newer, 2 GB of free space, and a phone from the last few years with 4 GB of memory or more.

1. On the phone, open [`mouad.apk`](mouad.apk) here on GitHub and tap **Download raw file** (the arrow).
2. Open the downloaded file. The first time, Android asks to allow installs from your browser: allow it, go back, and
   tap **Install**.
3. Open Mouad and tap **Download Mouad** while on Wi-Fi. It is 507 MB, only once.

If the icon isn't on the home screen, swipe up, hold the Mouad icon and drag it there.

**iPhone or computer:** the same app runs in the browser, more slowly. Host this folder on a website, such as GitHub Pages,
and add that page to the home screen.

## Files

| File | What it does |
|---|---|
| `index.html` | The whole app: screen, chat, saved chats and lessons |
| `teachers.js` | Business ideas from six well-known teachers, in our own words, with links |
| `gpt.js`, `gpt.json` | Run your GPT in the browser, with the same maths as `gpt.py` |
| `sw.js` | Keeps a copy of the app so it opens offline |
| `android/`, `mouad.apk` | The Android app: shows `index.html` and runs the model with llama.cpp. `android/build.sh` builds it |
| `manifest.webmanifest`, `logo.*` | The name, colours and icon phones use |
| `test_app.js` | Opens the app at phone size and tries everything; `--real` also chats with the real model |

**Develop yourself** (in the menu) makes Mouad read what you wrote in recent chats and suggest one lesson. You can edit
it, keep it or skip it. Mouad follows kept lessons in every chat. The model itself doesn't change.

The teachers are not connected to this app and don't endorse it. The model runs with
[llama.cpp](https://github.com/ggml-org/llama.cpp) in the Android app, and with
[wllama](https://github.com/ngxson/wllama), its browser version, on a website.
