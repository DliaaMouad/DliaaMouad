#!/bin/bash
# Builds mouad.apk. Needs Java 17+, cmake and ninja; downloads the Android tools and the engine's source (about 1 GB).
#   KEYSTORE=/path/to/mouad.keystore KEYPASS=... android/build.sh
# Updates only install over the old app when signed with the same key, so keep that file safe and out of git.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd) app=$(dirname "$here") work=${WORK:-$HOME/.cache/mouad-android} abi=${ABI:-arm64-v8a}
google=https://dl.google.com/android/repository
engine=https://files.pythonhosted.org/packages/6c/50/e3eba8a25c3927659da15d80bdc3f5ce8692f4f7cda16eeabde5185e1164/llama_cpp_python-0.3.38.tar.gz
mkdir -p "$work" && cd "$work"
get() { [ -d "$1" ] || { curl -fsSL -o "$1.zip" "$2" && unzip -q "$1.zip" -d "$1.tmp" && mv "$1.tmp" "$1" && rm "$1.zip"; }; }
get ndk $google/android-ndk-r29-linux.zip & get bt $google/build-tools_r36.1_linux.zip & get plat $google/platform-36_r02.zip & wait
[ -d src ] || { mkdir src.tmp && curl -fsSL $engine | tar xz -C src.tmp && mv src.tmp src; }
ndk=$(echo "$work"/ndk/*) bt=$(echo "$work"/bt/*) jar=$(echo "$work"/plat/*)/android.jar

# the engine: llama.cpp's server, with a version for each generation of phone chip
cmake -G Ninja -S src/*/vendor/llama.cpp -B "$abi" -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI="$abi" -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF > cmake.log
ninja -C "$abi" llama-server $(ninja -C "$abi" -t targets all | grep -oE '^ggml-cpu-[^:]+' | sort -u)

rm -rf out && mkdir -p out/lib/"$abi" out/classes out/assets/lib
strip="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip"
triple=$([ "$abi" = x86_64 ] && echo x86_64 || echo aarch64)-linux-android
for f in "$abi"/bin/*.so "$ndk/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/$triple/libc++_shared.so"; do "$strip" -o "out/lib/$abi/$(basename "$f")" "$f"; done
"$strip" -o "out/lib/$abi/libllama-server.so" "$abi/bin/llama-server"

# the page, with its two libraries so it opens offline
cp "$app"/{index.html,teachers.js,gpt.js,gpt.json,logo.svg,logo.png,manifest.webmanifest} out/assets/
cp src/*/vendor/llama.cpp/LICENSE out/assets/lib/llama.cpp-LICENSE.txt
grep -oE 'https://cdn.jsdelivr.net/npm/(marked|dompurify)[^"]*' "$app/index.html" | while read -r u; do curl -fsSL -o "out/assets/lib/$(basename "$u")" "$u"; done

"$bt/aapt2" compile --dir "$here/res" -o out/res.zip
"$bt/aapt2" link -I "$jar" --manifest "$here/AndroidManifest.xml" -A out/assets --java out/gen -o out/app.apk out/res.zip
javac -nowarn --release 11 -cp "$jar" -d out/classes "$here"/src/*.java out/gen/io/github/dliaamouad/mouad/R.java
"$bt/d8" --release --min-api 29 --lib "$jar" --output out $(find out/classes -name '*.class')
(cd out && zip -qr app.apk classes.dex lib)
"$bt/zipalign" -f -P 16 4 out/app.apk out/aligned.apk
"$bt/apksigner" sign --ks "$KEYSTORE" --ks-pass env:KEYPASS --out "$app/mouad.apk" out/aligned.apk
rm -f "$app/mouad.apk.idsig"
"$bt/apksigner" verify --print-certs "$app/mouad.apk" | head -2; ls -la "$app/mouad.apk"
