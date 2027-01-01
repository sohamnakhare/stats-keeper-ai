# StatsKeeper Broadcaster for Android

This app uses an Android phone's camera and microphone to broadcast a game over RTMP (with a live ScoreBug overlay) and record full-game MP4s + instant replay/highlight clips locally.

**No Android Studio is required.** This project is built and installed using **Java 17 + Android SDK Command-Line Tools + Gradle Wrapper (`gradlew`)**. (If you already use Android Studio, you can still open the folder there optionally.)

## What you need

- **Java 17** (for example, Microsoft OpenJDK 17; make sure `java -version` shows 17 and `JAVA_HOME` is set).
- **Android SDK** with:
  - `platform-tools` (includes `adb` for installing to your phone)
  - `platforms;android-35` (Android 15 / API 35)
  - `build-tools` (e.g., `35.0.0`)
  *(You can install just the lightweight **Android Command-Line Tools** without installing Android Studio.)*
- An Android phone running **Android 7.0 (API 24) or newer**, with **Developer options** and **USB debugging** enabled.
- An internet connection on the first build so Gradle can download dependencies.
- For live streaming, a **stream key or RTMP URL** (for example, YouTube Live). You can test camera preview, local recording, and instant replay offline without one.

## Quick Setup & Build (CLI — Recommended)

1. If you don't have Android Studio, download **Android SDK Command-Line Tools** (from developer.android.com/studio#command-line-tools-only), then install the required SDK packages and accept licenses:

   ```powershell
   sdkmanager --licenses
   sdkmanager "platform-tools" "platforms;android-35" "build-tools;35.0.0"
   ```

2. Point Gradle to your Android SDK by creating `android-broadcaster/local.properties` (this file is gitignored):

   **Windows PowerShell:**
   ```powershell
   "sdk.dir=C:/Users/$env:USERNAME/AppData/Local/Android/Sdk" | Out-File -Encoding ascii local.properties
   ```
   **macOS / Linux:**
   ```bash
   echo "sdk.dir=$HOME/Library/Android/sdk" > local.properties   # Linux: $HOME/Android/Sdk
   ```
   *(Alternatively, set the `ANDROID_HOME` environment variable.)*

3. Build the debug APK from `android-broadcaster/`:

   **Windows PowerShell:**
   ```powershell
   .\gradlew.bat assembleDebug
   ```
   **macOS / Linux:**
   ```bash
   ./gradlew assembleDebug
   ```

   Output APK:
   ```text
   app/build/outputs/apk/debug/app-debug.apk
   ```

4. Connect your Android phone via USB (approve the USB debugging prompt) and install:

   ```powershell
   .\gradlew.bat installDebug
   # or with adb directly:
   adb install -r app/build/outputs/apk/debug/app-debug.apk
   ```

5. When the app opens, allow **Camera**, **Microphone**, and **Notifications** permissions.

## Optional: Using Android Studio

If you prefer Android Studio:
1. Choose **File > Open** and select `android-broadcaster` (the folder containing `settings.gradle.kts`).
2. Wait for **Gradle Sync** (install Android SDK Platform 35 in **Tools > SDK Manager** if prompted).
3. Select your USB-connected phone and click **Run**.

## Try it out

- **Offline testing:** On the setup screen, tap **Test camera offline** to preview the camera and record local MP4s without going live.
- **Live broadcast:** Choose the manual stream-key option, enter your YouTube stream key (or full `rtmp://` / `rtmps://` URL) and Game ID, save, then tap **Go Live**.
- Treat a stream key like a password—never share it or commit it to git.
- The Google sign-in button is currently a demo placeholder; use the manual stream-key option to broadcast.

## Key Features & Project Structure

- **RTMP Live Streaming + Auto-Reconnect (`BroadcastService.kt`):** Runs as an Android foreground service using `RootEncoder` (`GenericStream`) so broadcasting and recording stay alive if the screen turns off or the network briefly drops.
- **Live ScoreBug Overlay (`BroadcastService.kt`):** Loads the StatsKeeper ScoreBug web overlay into an offscreen `WebView` by Game ID and composites it onto the live video stream via OpenGL (`ViewSurfaceFilterRender`).
- **Continuous Recording & Instant Replay (`ReplayBufferRecordController.kt`, `HighlightExtractor.kt`):** Records full-game MP4s locally and lets you save/preview recent highlight clips without interrupting the live stream.
- **Screens & Controls (`SetupActivity.kt`, `MainActivity.kt`, `VerticalZoomSliderView.kt`):** Setup screen for Game ID / Stream Key / camera testing, landscape camera HUD with zoom slider, mic mute, camera flip, Go Live, Rec, and Replay/Clip controls.
- **Git Hygiene (`.gitignore`):** Local machine files (`local.properties`, `.gradle/`, `.kotlin/`, `build/`, `.apk`/`.aab`, keystores) are ignored automatically.

## Common setup problems

- **`SDK location not found`:** Create `local.properties` with your `sdk.dir` path or set `ANDROID_HOME`.
- **Java version error:** Ensure `JAVA_HOME` points to **Java 17**.
- **Phone not listed in `adb devices`:** Check the USB cable, enable USB debugging, accept the phone's RSA prompt, and install OEM USB drivers on Windows if needed.
- **Black camera preview or no audio:** Grant Camera and Microphone permissions in Android App Settings.
- **Cannot go live:** Verify phone internet access and that your stream key or RTMP URL is valid.
