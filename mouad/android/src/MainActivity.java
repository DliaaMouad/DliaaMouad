package io.github.dliaamouad.mouad;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.util.Log;
import android.webkit.JavascriptInterface;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.security.MessageDigest;
import java.util.Map;
import java.util.UUID;

/** Shows the app's page, downloads the model once, and runs it with llama.cpp's server on this phone. */
public class MainActivity extends Activity {
    // shortcut: a fixed port, because saved chats belong to this address. Change it only if another app turns out to use it.
    static final int PORT = 48213;
    static final String HOME = "http://127.0.0.1:" + PORT + "/";
    static final Map<String, String> TYPES = Map.of("html", "text/html", "js", "text/javascript", "json", "application/json",
            "svg", "image/svg+xml", "png", "image/png", "webmanifest", "application/manifest+json");

    WebView web;
    String key;
    Process engine;
    Thread worker;
    volatile String state = "idle";  // idle, downloading, starting, ready or failed
    volatile long done, total;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        // Other apps can reach the port, so the engine only answers to this secret.
        key = getPreferences(MODE_PRIVATE).getString("key", null);
        if (key == null) {
            key = UUID.randomUUID().toString();
            getPreferences(MODE_PRIVATE).edit().putString("key", key).apply();
        }
        web = new WebView(this);
        web.setBackgroundColor(getColor(R.color.page));
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.addJavascriptInterface(new Phone(), "Phone");
        web.setWebViewClient(new Pages());
        setContentView(web);
        web.loadUrl(HOME);
    }

    @Override
    public void onBackPressed() {  // back closes the menu first
        web.evaluateJavascript("(m => m.open && (m.close(), true))(document.getElementById('menu'))", closed -> {
            if (!"true".equals(closed)) super.onBackPressed();
        });
    }

    @Override
    protected void onDestroy() {
        if (engine != null) engine.destroy();
        web.destroy();
        super.onDestroy();
    }

    /** Serves the page from inside the app. Only the engine's own /v1/ address goes further. */
    class Pages extends WebViewClient {
        @Override
        public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
            Uri url = request.getUrl();
            boolean home = url.toString().startsWith(HOME);
            String path = url.getPath() == null ? "/" : url.getPath();
            if (home && path.startsWith("/v1/")) return null;
            String file = home ? path.equals("/") ? "index.html" : path.substring(1) : "lib/" + url.getLastPathSegment();
            try {
                String type = TYPES.get(file.substring(file.lastIndexOf('.') + 1));
                return new WebResourceResponse(type, "utf-8", 200, "OK", Map.of("Access-Control-Allow-Origin", "*"), getAssets().open(file));
            } catch (IOException e) {
                return new WebResourceResponse("text/plain", "utf-8", 404, "Not found", Map.of(), new ByteArrayInputStream(new byte[0]));
            }
        }

        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
            Uri url = request.getUrl();
            if (url.toString().startsWith(HOME)) return false;
            if ("https".equals(url.getScheme()) || "http".equals(url.getScheme())) {
                try { startActivity(new Intent(Intent.ACTION_VIEW, url)); } catch (RuntimeException e) { Log.w("Mouad", e); }
            }
            return true;
        }

        @Override
        public boolean onRenderProcessGone(WebView view, RenderProcessGoneDetail detail) {
            recreate();  // Android stopped the page, usually to free memory: open it again. Saved chats are still there.
            return true;
        }
    }

    /** What the page can ask the phone to do. */
    class Phone {
        @JavascriptInterface
        public String key() { return key; }

        @JavascriptInterface
        public String status() { return state + " " + done + " " + total; }

        @JavascriptInterface
        public void copy(String text) {
            getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("Mouad", text));
        }

        /** Gets everything running. Does nothing if it already is. */
        @JavascriptInterface
        public synchronized void start(String url, String sha256) {
            if (worker != null && worker.isAlive()) return;
            if (state.equals("ready") && engine.isAlive()) return;
            state = "starting";
            worker = new Thread(() -> {
                try {
                    File model = new File(getFilesDir(), sha256 + ".gguf");
                    if (!model.exists()) download(url, sha256, model);
                    run(model);
                    state = "ready";
                } catch (Exception e) {
                    Log.e("Mouad", "start", e);
                    state = "failed";
                }
            });
            worker.start();
        }
    }

    void download(String url, String sha256, File model) throws Exception {
        runOnUiThread(() -> web.setKeepScreenOn(true));
        File part = new File(getFilesDir(), "model.part");
        try {
            HttpURLConnection from = (HttpURLConnection) new URL(url).openConnection();
            from.setConnectTimeout(20000);
            from.setReadTimeout(30000);
            from.setRequestProperty("Accept-Encoding", "identity");  // so the size is known
            if (part.length() > 0) from.setRequestProperty("Range", "bytes=" + part.length() + "-");
            int code = from.getResponseCode();
            if (code == 416) part.delete();
            if (code != 200 && code != 206) throw new IOException("Download answered " + code);
            done = code == 206 ? part.length() : 0;  // carry on where a broken download stopped
            total = done + from.getContentLengthLong();
            state = "downloading";
            byte[] buffer = new byte[1 << 16];
            try (InputStream in = from.getInputStream(); FileOutputStream out = new FileOutputStream(part, code == 206)) {
                for (int n; (n = in.read(buffer)) > 0; done += n) out.write(buffer, 0, n);
            }
            if (part.length() != total) throw new IOException("Download stopped early");
            state = "starting";
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            try (InputStream in = new FileInputStream(part)) {
                for (int n; (n = in.read(buffer)) > 0; ) digest.update(buffer, 0, n);
            }
            StringBuilder hex = new StringBuilder();
            for (byte b : digest.digest()) hex.append(String.format("%02x", b));
            if (!hex.toString().equals(sha256)) {
                part.delete();
                throw new IOException("The download was damaged");
            }
            if (!part.renameTo(model)) throw new IOException("Could not save the model");
        } finally {
            runOnUiThread(() -> web.setKeepScreenOn(false));
        }
    }

    void run(File model) throws Exception {
        if (engine != null) engine.destroy();
        String bin = getApplicationInfo().nativeLibraryDir;
        int threads = Math.max(2, Math.min(6, Runtime.getRuntime().availableProcessors() / 2));  // the fast half of the chip
        ProcessBuilder command = new ProcessBuilder(bin + "/libllama-server.so", "-m", model.getPath(), "--host", "127.0.0.1",
                "--port", "" + PORT, "-c", "4096", "-np", "1", "-t", "" + threads, "--cache-ram", "0", "--ctx-checkpoints", "4");
        command.environment().put("LD_LIBRARY_PATH", bin);
        command.environment().put("LLAMA_API_KEY", key);
        command.redirectErrorStream(true).redirectOutput(new File(getCacheDir(), "engine.log"));
        engine = command.start();
        for (int i = 0; i < 240; i++) {  // up to two minutes
            Thread.sleep(500);
            if (!engine.isAlive()) throw new IOException("The engine stopped with code " + engine.exitValue());
            try {
                HttpURLConnection health = (HttpURLConnection) new URL(HOME + "health").openConnection();
                health.setConnectTimeout(2000);
                health.setReadTimeout(5000);
                if (health.getResponseCode() == 200) return;
            } catch (IOException notYet) { /* still loading */ }
        }
        throw new IOException("The engine took too long");
    }
}
