package com.statskeeper.broadcaster

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Color
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.net.Uri
import android.net.wifi.WifiManager
import android.os.Binder
import android.os.Build
import android.os.Environment
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.StatFs
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.view.LayoutInflater
import android.view.SurfaceView
import android.view.View
import android.webkit.JavascriptInterface
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Toast
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import com.pedro.common.ConnectChecker
import com.pedro.encoder.input.gl.render.filters.ViewFilterRender
import com.pedro.encoder.input.gl.render.filters.`object`.ViewSurfaceFilterRender
import com.pedro.encoder.input.sources.audio.MicrophoneSource
import com.pedro.encoder.input.sources.video.Camera2Source
import com.pedro.encoder.input.video.CameraHelper
import com.pedro.encoder.utils.gl.TranslateTo
import com.pedro.library.base.recording.RecordController
import com.pedro.library.generic.GenericStream
import com.pedro.library.util.BitrateAdapter
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.min
import kotlin.math.pow

data class BroadcastUiState(
    val isStreaming: Boolean,
    val isRecording: Boolean,
    val isReconnecting: Boolean,
    val isMuted: Boolean,
    val statusBadge: String,
    val videoTimerText: String,
    val statsLine: String,
    val gameId: String,
    val scoreBugWidthFraction: Float,
    val scoreBugHeightFraction: Float,
    val minZoom: Float,
    val maxZoom: Float,
    val currentZoom: Float
)

/**
 * Foreground service that owns [GenericStream], the ScoreBug overlay,
 * continuous local MP4 recording, and resilient RTMP reconnection so
 * minimizing the app, notifications, or phone-call interruptions never
 * break the live broadcast or recording.
 */
class BroadcastService : Service(), ConnectChecker {

    inner class LocalBinder : Binder() {
        fun getService(): BroadcastService = this@BroadcastService
    }

    private val binder = LocalBinder()
    private val prefs by lazy { getSharedPreferences(PREFS_NAME, MODE_PRIVATE) }
    private val mainHandler = Handler(Looper.getMainLooper())
    private val replayExecutor = Executors.newSingleThreadExecutor()
    private val replayRecordController = ReplayBufferRecordController()

    private lateinit var genericStream: GenericStream
    private lateinit var bitrateAdapter: BitrateAdapter

    // Remote HTML ScoreBug WebView OpenGL overlay
    private var scoreBugWebView: WebView? = null
    private val scoreBugFilter = ViewSurfaceFilterRender()

    // Burned-in company watermark OpenGL overlay (positioned below ScoreBug)
    private lateinit var watermarkView: View
    private val watermarkFilter = ViewFilterRender()
    private var watermarkWidthPct = 16f
    private var watermarkHeightPct = 4.6f

    private var recordingStartElapsedMs = -1L
    private var videoTimerStartElapsedMs = -1L
    private val highlightMarkers = mutableListOf<HighlightMarker>()

    private val todayDate by lazy { SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date()) }
    private var streamTitle = ""
    private var currentGameId = ""
    private var scoreBugStatus = ""
    private var scoreBugLeftFrac = DEFAULT_BUG_LEFT_FRAC
    private var scoreBugRightFrac = 0f
    private var scoreBugBottomFrac = DEFAULT_BUG_BOTTOM_FRAC

    private var isMuted = false
    private var shouldStream = false
    private var isReconnecting = false
    private var usingFallbackReconnect = false
    private var activeStreamUrl: String? = null
    private var reconnectAttempts = 0
    private var currentBitrateKbps: Long? = null
    private var activeRecordingFile: File? = null
    private var isForegroundActive = false

    private var activeVideoWidth = VIDEO_WIDTH
    private var activeVideoHeight = VIDEO_HEIGHT
    private var activeVideoBitrate = VIDEO_BITRATE
    private var activeMinBitrate = MIN_VIDEO_BITRATE
    private var activeQualityLabel = "720p30"

    private var boundActivities = 0
    private var stateListener: ((BroadcastUiState) -> Unit)? = null
    private var replayListener: ((File, Int, Int) -> Unit)? = null

    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var networkCallbackRegistered = false

    private val connectivityManager by lazy {
        getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
    }

    private val networkCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) {
            mainHandler.post {
                if (shouldStream && !genericStream.isStreaming && isReconnecting && usingFallbackReconnect) {
                    Log.d(TAG, "Network restored, triggering immediate RTMP reconnect")
                    reconnectAttempts = 0
                    scheduleReconnect(delayMs = 500L)
                }
            }
        }
    }

    private val reconnectRunnable = Runnable {
        val url = activeStreamUrl
        if (!shouldStream || url.isNullOrEmpty() || genericStream.isStreaming) return@Runnable
        if (!prepareEncoders()) {
            scheduleReconnect(delayMs = 3000L)
            return@Runnable
        }
        Log.d(TAG, "Attempting RTMP reconnect (attempt=${reconnectAttempts + 1})")
        try {
            genericStream.startStream(url)
        } catch (e: Exception) {
            Log.e(TAG, "RTMP reconnect startStream failed", e)
            reconnectAttempts += 1
            val backoff = min(15_000L, 2_000L * (1 shl min(reconnectAttempts, 3)))
            scheduleReconnect(backoff)
        }
        emitState()
    }

    private val videoTimerRunnable = object : Runnable {
        override fun run() {
            if (videoTimerStartElapsedMs <= 0L || (!shouldStream && !genericStream.isStreaming && !genericStream.isRecording)) {
                return
            }
            emitState()
            val elapsedMs = (SystemClock.elapsedRealtime() - videoTimerStartElapsedMs).coerceAtLeast(0L)
            val delayToNextSecond = (1000L - (elapsedMs % 1000L)) + 15L
            mainHandler.postDelayed(this, delayToNextSecond)
        }
    }

    override fun onCreate() {
        super.onCreate()
        streamTitle = "Home vs Away - $todayDate"
        createNotificationChannel()
        genericStream = GenericStream(this, this).apply {
            getStreamClient().setReTries(Int.MAX_VALUE)
            getStreamClient().setCheckServerAlive(true)
            setRecordController(replayRecordController)
        }
        bitrateAdapter = BitrateAdapter(object : BitrateAdapter.Listener {
            override fun onBitrateAdapted(bitrate: Int) {
                genericStream.setVideoBitrateOnFly(bitrate.coerceIn(activeMinBitrate, activeVideoBitrate))
            }
        }).apply {
            setMaxBitrate(activeVideoBitrate)
        }

        applyVideoQualityFromPrefs()
        initRemoteScoreBugOverlay()
        initWatermarkOverlay()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP_ALL) {
            stopLiveAndRecording()
        }
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder {
        boundActivities += 1
        return binder
    }

    override fun onRebind(intent: Intent?) {
        boundActivities += 1
    }

    override fun onUnbind(intent: Intent?): Boolean {
        boundActivities = (boundActivities - 1).coerceAtLeast(0)
        stopServiceIfIdle()
        return true
    }

    fun setStateListener(listener: ((BroadcastUiState) -> Unit)?) {
        stateListener = listener
        emitState()
    }

    fun setReplayListener(listener: ((File, Int, Int) -> Unit)?) {
        replayListener = listener
    }

    fun attachPreview(surfaceView: SurfaceView) {
        if (!surfaceView.holder.surface.isValid) return
        if (!prepareEncoders()) return
        val wasGlRunning = genericStream.getGlInterface().isRunning()
        if (!genericStream.isOnPreview) {
            genericStream.startPreview(surfaceView)
        }
        if (!wasGlRunning) {
            attachFilters()
        }
        emitState()
        mainHandler.postDelayed({ emitState() }, 450L)
    }

    fun detachPreview() {
        if (genericStream.isOnPreview) {
            genericStream.stopPreview()
        }
        emitState()
    }

    fun switchCamera() {
        val videoSource = genericStream.videoSource
        if (videoSource is Camera2Source) {
            videoSource.switchCamera()
            mainHandler.postDelayed({ emitState() }, 450L)
        }
    }

    fun getZoomRange(): Pair<Float, Float> {
        val videoSource = genericStream.videoSource
        if (videoSource is Camera2Source) {
            return runCatching {
                val range = videoSource.getZoomRange()
                val minZ = range.lower.coerceAtLeast(0.1f)
                val maxZ = range.upper.coerceAtLeast(minZ)
                minZ to maxZ
            }.getOrDefault(1f to 1f)
        }
        return 1f to 1f
    }

    fun getCurrentZoom(): Float {
        val videoSource = genericStream.videoSource
        return if (videoSource is Camera2Source) {
            runCatching { videoSource.getZoom() }.getOrDefault(1f)
        } else {
            1f
        }
    }

    fun setZoomNormalized(fraction: Float): Pair<Float, Float> {
        val clamped = fraction.coerceIn(0f, 1f)
        val videoSource = genericStream.videoSource
        if (videoSource !is Camera2Source) return 1f to 0f
        val (minZ, maxZ) = getZoomRange()
        if (maxZ <= minZ + 0.01f) return minZ to 0f
        val target = (minZ * (maxZ / minZ).toDouble().pow(clamped.toDouble())).toFloat()
            .coerceIn(minZ, maxZ)
        runCatching { videoSource.setZoom(target) }
        return target to clamped
    }

    fun zoomToNormalized(zoom: Float, minZ: Float, maxZ: Float): Float {
        if (maxZ <= minZ + 0.01f || minZ <= 0f) return 0f
        val z = zoom.coerceIn(minZ, maxZ)
        return (ln((z / minZ).toDouble()) / ln((maxZ / minZ).toDouble())).toFloat().coerceIn(0f, 1f)
    }

    fun toggleMute(): Boolean {
        val audioSource = genericStream.audioSource
        if (audioSource is MicrophoneSource) {
            isMuted = !isMuted
            if (isMuted) audioSource.mute() else audioSource.unMute()
            emitState()
        }
        return isMuted
    }

    fun setScoreBugGameId(rawInput: String) {
        val cleanId = extractGameId(rawInput)
        prefs.edit().putString(KEY_SCOREBUG_GAME_ID, cleanId).apply()
        loadScoreBugForConfiguredGame()
    }

    fun saveHighlightWithReplay() {
        val isActive = genericStream.isRecording || shouldStream || genericStream.isStreaming
        if (!isActive) {
            showToast("Start recording or Go Live first to save highlights")
            return
        }

        val clipSec = prefs.getInt(KEY_HIGHLIGHT_CLIP_SEC, DEFAULT_HIGHLIGHT_SEC).coerceIn(5, 15)
        val highlightIndex: Int
        if (genericStream.isRecording && recordingStartElapsedMs > 0L) {
            val elapsedMs = (SystemClock.elapsedRealtime() - recordingStartElapsedMs).coerceAtLeast(1000L)
            highlightIndex = highlightMarkers.size + 1
            highlightMarkers.add(
                HighlightMarker(
                    index = highlightIndex,
                    endOffsetMs = elapsedMs,
                    durationSec = clipSec
                )
            )
            emitState()
        } else {
            highlightIndex = highlightMarkers.size + 1
        }

        val replayFile = File(cacheDir, "instant_replay_${SystemClock.elapsedRealtime()}.mp4")
        replayExecutor.execute {
            val ok = replayRecordController.writeLastSecondsToMp4(replayFile, clipSec)
            mainHandler.post {
                if (!ok) {
                    runCatching { replayFile.delete() }
                    showToast("Buffering video... try Save Highlight in a few seconds")
                    return@post
                }
                showToast("Highlight #$highlightIndex saved (last ${clipSec}s)")
                replayListener?.invoke(replayFile, highlightIndex, clipSec)
            }
        }
    }

    private fun applyVideoQualityFromPrefs(): Boolean {
        val quality = prefs.getString(KEY_VIDEO_QUALITY, QUALITY_720P)
        val newWidth: Int
        val newHeight: Int
        val newMaxBitrate: Int
        val newMinBitrate: Int
        val newLabel: String
        if (quality == QUALITY_1080P) {
            newWidth = 1920
            newHeight = 1080
            newMaxBitrate = 4_500_000
            newMinBitrate = 1_000_000
            newLabel = "1080p30"
        } else {
            newWidth = VIDEO_WIDTH
            newHeight = VIDEO_HEIGHT
            newMaxBitrate = VIDEO_BITRATE
            newMinBitrate = MIN_VIDEO_BITRATE
            newLabel = "720p30"
        }
        val changed = newWidth != activeVideoWidth || newHeight != activeVideoHeight
        activeVideoWidth = newWidth
        activeVideoHeight = newHeight
        activeVideoBitrate = newMaxBitrate
        activeMinBitrate = newMinBitrate
        activeQualityLabel = newLabel
        bitrateAdapter.setMaxBitrate(activeVideoBitrate)
        return changed
    }

    fun reloadSettings(previewSurface: SurfaceView? = null) {
        val qualityChanged = applyVideoQualityFromPrefs()
        if (qualityChanged && !shouldStream && !genericStream.isStreaming && !genericStream.isRecording) {
            if (genericStream.isOnPreview) {
                genericStream.stopPreview()
            }
            if (previewSurface != null && previewSurface.holder.surface.isValid) {
                attachPreview(previewSurface)
            }
        } else if (qualityChanged && (genericStream.isStreaming || genericStream.isRecording)) {
            showToast("Quality change applies after stopping current stream/recording")
        }
        val configuredId = resolveConfiguredGameId()
        if (configuredId != currentGameId) {
            loadScoreBugForConfiguredGame()
        } else {
            emitState()
        }
    }

    fun toggleRecordOnly() {
        if (shouldStream || genericStream.isStreaming) return
        if (genericStream.isRecording) {
            stopRecording()
            stopVideoTimerIfIdle()
            stopForegroundIfIdle()
        } else {
            ensureForegroundStarted()
            if (prepareEncoders()) {
                startRecordingIfNeeded()
                startVideoTimerIfNeeded()
            } else {
                stopForegroundIfIdle()
            }
        }
        emitState()
    }

    fun isBroadcastActive(): Boolean = shouldStream || genericStream.isStreaming

    fun toggleGoLive(rtmpUrl: String) {
        if (shouldStream || genericStream.isStreaming) {
            stopLiveAndRecording()
            return
        }

        ensureForegroundStarted()
        if (!prepareEncoders()) {
            stopForegroundIfIdle()
            return
        }

        shouldStream = true
        isReconnecting = false
        usingFallbackReconnect = false
        reconnectAttempts = 0
        activeStreamUrl = rtmpUrl
        currentBitrateKbps = null
        bitrateAdapter.reset()
        registerNetworkCallbackIfNeeded()

        val wasGlRunning = genericStream.getGlInterface().isRunning()
        startRecordingIfNeeded()
        startVideoTimerIfNeeded()

        Log.d(TAG, "Starting RTMP stream: $streamTitle")
        genericStream.getStreamClient().setReTries(Int.MAX_VALUE)
        genericStream.startStream(rtmpUrl)
        if (!wasGlRunning) {
            attachFilters()
        }
        emitState()
    }

    private fun stopLiveAndRecording() {
        shouldStream = false
        isReconnecting = false
        usingFallbackReconnect = false
        activeStreamUrl = null
        currentBitrateKbps = null
        mainHandler.removeCallbacks(reconnectRunnable)
        unregisterNetworkCallback()

        if (genericStream.isStreaming) {
            genericStream.stopStream()
        }
        if (genericStream.isRecording) {
            stopRecording()
        }
        stopVideoTimerIfIdle()
        stopForegroundIfIdle()
        emitState()
    }

    private fun startVideoTimerIfNeeded() {
        if (videoTimerStartElapsedMs <= 0L) {
            videoTimerStartElapsedMs = if (recordingStartElapsedMs > 0L) {
                recordingStartElapsedMs
            } else {
                SystemClock.elapsedRealtime()
            }
        }
        mainHandler.removeCallbacks(videoTimerRunnable)
        mainHandler.postDelayed(videoTimerRunnable, 1000L)
    }

    private fun stopVideoTimerIfIdle() {
        if (shouldStream || genericStream.isStreaming || genericStream.isRecording) return
        videoTimerStartElapsedMs = -1L
        mainHandler.removeCallbacks(videoTimerRunnable)
    }

    private fun formatElapsedHhMmSs(elapsedMs: Long): String {
        val totalSec = (elapsedMs / 1000L).coerceAtLeast(0L)
        val hours = totalSec / 3600L
        val minutes = (totalSec % 3600L) / 60L
        val seconds = totalSec % 60L
        return String.format(Locale.US, "%02d:%02d:%02d", hours, minutes, seconds)
    }

    private fun prepareEncoders(): Boolean {
        if (genericStream.isOnPreview || genericStream.isStreaming || genericStream.isRecording) {
            return true
        }
        val videoPrepared = genericStream.prepareVideo(
            width = activeVideoWidth,
            height = activeVideoHeight,
            bitrate = activeVideoBitrate,
            fps = VIDEO_FPS,
            iFrameInterval = 2,
            rotation = CameraHelper.getCameraOrientation(this)
        )
        val audioPrepared = genericStream.prepareAudio(
            sampleRate = 44_100,
            isStereo = true,
            bitrate = 128_000
        )
        if (!videoPrepared || !audioPrepared) {
            showToast("Failed to initialize hardware encoder")
            return false
        }
        return true
    }

    private fun resolveConfiguredGameId(): String {
        if (!prefs.contains(KEY_SCOREBUG_GAME_ID)) {
            prefs.edit().putString(KEY_SCOREBUG_GAME_ID, DEFAULT_SCOREBUG_GAME_ID).apply()
        }
        return extractGameId(prefs.getString(KEY_SCOREBUG_GAME_ID, "").orEmpty())
    }

    @Suppress("SetJavaScriptEnabled")
    private fun initRemoteScoreBugOverlay() {
        val bridge = object {
            @JavascriptInterface
            fun onBugBounds(leftFrac: Float, rightFrac: Float, topFrac: Float, bottomFrac: Float) {
                mainHandler.post {
                    if (
                        currentGameId.isEmpty() ||
                        leftFrac !in 0f..1f ||
                        rightFrac <= leftFrac ||
                        rightFrac > 1f ||
                        bottomFrac <= topFrac ||
                        bottomFrac > 1f
                    ) {
                        return@post
                    }
                    val changed = abs(rightFrac - scoreBugRightFrac) > 0.004f ||
                        abs(leftFrac - scoreBugLeftFrac) > 0.004f ||
                        abs(bottomFrac - scoreBugBottomFrac) > 0.004f
                    scoreBugLeftFrac = leftFrac
                    scoreBugRightFrac = rightFrac
                    scoreBugBottomFrac = bottomFrac
                    if (changed) {
                        applyWatermarkGeometry()
                        emitState()
                    }
                }
            }
        }

        scoreBugWebView = WebView(this).apply {
            setBackgroundColor(Color.TRANSPARENT)
            settings.apply {
                javaScriptEnabled = true
                domStorageEnabled = true
                useWideViewPort = false
                loadWithOverviewMode = false
                cacheMode = WebSettings.LOAD_DEFAULT
                mediaPlaybackRequiresUserGesture = false
            }
            addJavascriptInterface(bridge, "AndroidScoreBug")
            webViewClient = object : WebViewClient() {
                override fun onPageFinished(view: WebView?, url: String?) {
                    if (url.isNullOrEmpty() || url == "about:blank") return
                    scoreBugStatus = "ScoreBug Live"
                    view?.evaluateJavascript(BUG_METRICS_JS, null)
                    emitState()
                }

                override fun onReceivedError(
                    view: WebView?,
                    request: WebResourceRequest?,
                    error: WebResourceError?
                ) {
                    if (request?.isForMainFrame == true) {
                        scoreBugStatus = "ScoreBug Retry"
                        emitState()
                    }
                }
            }
        }
        loadScoreBugForConfiguredGame()
    }

    private fun loadScoreBugForConfiguredGame() {
        val wv = scoreBugWebView ?: return
        currentGameId = resolveConfiguredGameId()
        if (currentGameId.isEmpty()) {
            scoreBugStatus = "No Game ID"
            scoreBugLeftFrac = DEFAULT_BUG_LEFT_FRAC
            scoreBugRightFrac = 0f
            scoreBugBottomFrac = DEFAULT_BUG_BOTTOM_FRAC
            wv.visibility = View.INVISIBLE
            wv.loadUrl("about:blank")
            applyScoreBugFilterGeometry()
            applyWatermarkGeometry()
            emitState()
            return
        }
        val embedUrl = buildScoreBugUrl(currentGameId)
        scoreBugStatus = "Loading Bug"
        scoreBugLeftFrac = DEFAULT_BUG_LEFT_FRAC
        scoreBugRightFrac = DEFAULT_BUG_RIGHT_FRAC
        scoreBugBottomFrac = DEFAULT_BUG_BOTTOM_FRAC
        wv.visibility = View.VISIBLE
        wv.loadUrl(embedUrl)
        applyScoreBugFilterGeometry()
        applyWatermarkGeometry()
        emitState()
    }

    private fun applyScoreBugFilterGeometry() {
        scoreBugFilter.setScale(100f, 100f)
        scoreBugFilter.setPosition(TranslateTo.TOP_LEFT)
        scoreBugFilter.alpha = if (currentGameId.isEmpty()) 0f else 1f
    }

    private fun attachFilters() {
        val wasGlRunning = genericStream.getGlInterface().isRunning()
        val gl = genericStream.getGlInterface()
        gl.clearFilters()

        applyScoreBugFilterGeometry()
        gl.addFilter(scoreBugFilter)
        scoreBugWebView?.let { scoreBugFilter.setView(it) }

        applyWatermarkGeometry()
        gl.addFilter(watermarkFilter)
        watermarkFilter.view = watermarkView

        Log.d(TAG, "Attached GL filters (wasGlRunning=$wasGlRunning)")
    }

    private fun initWatermarkOverlay() {
        watermarkView = LayoutInflater.from(this).inflate(R.layout.view_watermark, null, false)
        watermarkView.measure(
            View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED),
            View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED)
        )
        watermarkView.layout(0, 0, watermarkView.measuredWidth, watermarkView.measuredHeight)
        val measuredW = watermarkView.measuredWidth.coerceAtLeast(1)
        val measuredH = watermarkView.measuredHeight.coerceAtLeast(1)
        val aspect = measuredW.toFloat() / measuredH.toFloat()
        watermarkHeightPct = WATERMARK_HEIGHT_PCT
        watermarkWidthPct = (((VIDEO_HEIGHT * (watermarkHeightPct / 100f) * aspect) / VIDEO_WIDTH) * 100f)
            .coerceIn(8f, 28f)
        applyWatermarkGeometry()
    }

    private fun applyWatermarkGeometry() {
        watermarkFilter.setScale(watermarkWidthPct, watermarkHeightPct)
        val xPct = (scoreBugLeftFrac * 100f).coerceIn(1f, 100f - watermarkWidthPct - 1f)
        val yPct = (scoreBugBottomFrac * 100f + 0.8f).coerceIn(0f, 100f - watermarkHeightPct - 0.8f)
        watermarkFilter.setPosition(xPct, yPct)
    }

    private fun startRecordingIfNeeded() {
        if (genericStream.isRecording) return
        val dir = getExternalFilesDir(Environment.DIRECTORY_MOVIES) ?: filesDir
        if (!dir.exists()) dir.mkdirs()

        if (!hasEnoughStorage(dir)) {
            showToast("Low storage (< 200 MB free); cannot record locally")
            return
        }

        val wasGlRunning = genericStream.getGlInterface().isRunning()
        val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val outFile = File(dir, "match_$timestamp.mp4")
        activeRecordingFile = outFile
        highlightMarkers.clear()
        recordingStartElapsedMs = SystemClock.elapsedRealtime()
        try {
            genericStream.startRecord(outFile.absolutePath) { status ->
                if (status == RecordController.Status.RECORDING) {
                    mainHandler.post { emitState() }
                }
            }
            if (!wasGlRunning) {
                attachFilters()
            }
        } catch (e: Exception) {
            Log.e(TAG, "Record error", e)
            activeRecordingFile = null
            showToast("Record error: ${e.message}")
        }
    }

    private fun stopRecording() {
        if (genericStream.isRecording) {
            try {
                genericStream.stopRecord()
            } catch (e: Exception) {
                Log.e(TAG, "Stop record error", e)
            }
            exportRecordingToGallery()
        }
    }

    private fun hasEnoughStorage(dir: File): Boolean {
        return try {
            val stats = StatFs(dir.absolutePath)
            stats.availableBytes >= MIN_FREE_BYTES
        } catch (_: Exception) {
            true
        }
    }

    private fun exportRecordingToGallery() {
        val source = activeRecordingFile ?: return
        activeRecordingFile = null
        val markersSnapshot = highlightMarkers.toList()
        highlightMarkers.clear()
        recordingStartElapsedMs = -1L
        if (!source.exists() || source.length() == 0L) return

        Thread {
            // 1. Slice any marked 10s / 20s highlights BEFORE moving/deleting the source MP4
            val highlightsDir = File(source.parentFile ?: filesDir, "Highlights")
            val clipFiles = if (markersSnapshot.isNotEmpty()) {
                HighlightExtractor.extractAll(source, highlightsDir, markersSnapshot)
            } else {
                emptyList()
            }

            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
                val hlNote = if (clipFiles.isNotEmpty()) " (+${clipFiles.size} highlights)" else ""
                showToast("Saved: ${source.name}$hlNote")
                return@Thread
            }

            // 2. Export each highlight clip separately to Gallery -> Movies/StatsKeeper/Highlights
            for (clip in clipFiles) {
                try {
                    val clipValues = ContentValues().apply {
                        put(MediaStore.Video.Media.DISPLAY_NAME, clip.name)
                        put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                        put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MOVIES}/StatsKeeper/Highlights")
                        put(MediaStore.Video.Media.IS_PENDING, 1)
                    }
                    val clipUri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, clipValues)
                    if (clipUri != null) {
                        contentResolver.openOutputStream(clipUri)?.use { out ->
                            clip.inputStream().use { input -> input.copyTo(out) }
                        }
                        clipValues.clear()
                        clipValues.put(MediaStore.Video.Media.IS_PENDING, 0)
                        contentResolver.update(clipUri, clipValues, null, null)
                        clip.delete()
                    }
                } catch (e: Exception) {
                    Log.e(TAG, "Highlight export error for ${clip.name}", e)
                }
            }

            // 3. Export full match recording to Gallery -> Movies/StatsKeeper
            try {
                val values = ContentValues().apply {
                    put(MediaStore.Video.Media.DISPLAY_NAME, source.name)
                    put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                    put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MOVIES}/StatsKeeper")
                    put(MediaStore.Video.Media.IS_PENDING, 1)
                }
                val uri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values) ?: return@Thread
                contentResolver.openOutputStream(uri)?.use { out ->
                    source.inputStream().use { input -> input.copyTo(out) }
                }
                values.clear()
                values.put(MediaStore.Video.Media.IS_PENDING, 0)
                contentResolver.update(uri, values, null, null)
                source.delete()
                val hlNote = if (clipFiles.isNotEmpty()) " + ${clipFiles.size} highlight(s)" else ""
                showToast("Saved to Gallery: ${source.name}$hlNote")
            } catch (e: Exception) {
                Log.e(TAG, "Gallery export error", e)
            }
        }.start()
    }

    private fun ensureForegroundStarted() {
        acquireLocks()
        val notification = buildNotification(buildUiState())
        if (!isForegroundActive) {
            val serviceTypes = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            } else {
                0
            }
            ServiceCompat.startForeground(this, NOTIFICATION_ID, notification, serviceTypes)
            isForegroundActive = true
        } else {
            val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            nm.notify(NOTIFICATION_ID, notification)
        }
    }

    private fun stopForegroundIfIdle() {
        if (shouldStream || genericStream.isStreaming || genericStream.isRecording) return
        releaseLocks()
        if (isForegroundActive) {
            ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
            isForegroundActive = false
        }
        stopServiceIfIdle()
    }

    private fun stopServiceIfIdle() {
        if (boundActivities == 0 && !shouldStream && !genericStream.isStreaming && !genericStream.isRecording) {
            stopSelf()
        }
    }

    @Suppress("DEPRECATION")
    private fun acquireLocks() {
        if (wakeLock == null) {
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "$TAG::WakeLock").apply {
                setReferenceCounted(false)
            }
        }
        if (wakeLock?.isHeld == false) {
            wakeLock?.acquire(4 * 60 * 60 * 1000L)
        }

        if (wifiLock == null) {
            val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
            val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                WifiManager.WIFI_MODE_FULL_LOW_LATENCY
            } else {
                WifiManager.WIFI_MODE_FULL_HIGH_PERF
            }
            wifiLock = wm.createWifiLock(mode, "$TAG::WifiLock").apply {
                setReferenceCounted(false)
            }
        }
        if (wifiLock?.isHeld == false) {
            wifiLock?.acquire()
        }
    }

    private fun releaseLocks() {
        if (wakeLock?.isHeld == true) wakeLock?.release()
        if (wifiLock?.isHeld == true) wifiLock?.release()
    }

    private fun registerNetworkCallbackIfNeeded() {
        if (networkCallbackRegistered) return
        try {
            val req = NetworkRequest.Builder()
                .addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
                .build()
            connectivityManager.registerNetworkCallback(req, networkCallback)
            networkCallbackRegistered = true
        } catch (e: Exception) {
            Log.w(TAG, "Failed to register network callback", e)
        }
    }

    private fun unregisterNetworkCallback() {
        if (!networkCallbackRegistered) return
        try {
            connectivityManager.unregisterNetworkCallback(networkCallback)
        } catch (_: Exception) {
        }
        networkCallbackRegistered = false
    }

    private fun scheduleReconnect(delayMs: Long) {
        mainHandler.removeCallbacks(reconnectRunnable)
        isReconnecting = true
        usingFallbackReconnect = true
        mainHandler.postDelayed(reconnectRunnable, delayMs)
    }

    private fun buildUiState(): BroadcastUiState {
        val streaming = genericStream.isStreaming
        val recording = genericStream.isRecording
        val reconnecting = shouldStream && !streaming && isReconnecting
        val timerText = if (videoTimerStartElapsedMs > 0L && (shouldStream || streaming || recording)) {
            formatElapsedHhMmSs(SystemClock.elapsedRealtime() - videoTimerStartElapsedMs)
        } else {
            "00:00:00"
        }

        val badge = when {
            reconnecting && recording -> "RETRY + REC"
            reconnecting -> "RECONNECT"
            streaming && recording -> "LIVE + REC"
            streaming -> "LIVE"
            recording -> "REC"
            else -> "READY"
        }

        val streamPart = when {
            reconnecting -> "RTMP Reconnecting..."
            streaming && currentBitrateKbps != null -> "LIVE • $activeQualityLabel • ${currentBitrateKbps} kbps"
            streaming -> "LIVE • $activeQualityLabel"
            shouldStream -> "Connecting RTMP..."
            recording -> "REC $activeQualityLabel MP4"
            else -> "$activeQualityLabel • RTMP + ScoreBug"
        }

        val parts = mutableListOf(streamPart)
        if (highlightMarkers.isNotEmpty()) parts.add("HL: ${highlightMarkers.size}")
        if (currentGameId.isNotEmpty()) parts.add("Game: ${currentGameId.take(8)}")
        if (scoreBugStatus.isNotEmpty()) parts.add(scoreBugStatus)

        val (minZ, maxZ) = getZoomRange()
        val curZ = getCurrentZoom().coerceIn(minZ, maxZ)

        return BroadcastUiState(
            isStreaming = streaming || shouldStream,
            isRecording = recording,
            isReconnecting = reconnecting,
            isMuted = isMuted,
            statusBadge = badge,
            videoTimerText = timerText,
            statsLine = parts.joinToString(" • "),
            gameId = currentGameId,
            scoreBugWidthFraction = scoreBugRightFrac,
            scoreBugHeightFraction = (1f - scoreBugBottomFrac).coerceAtLeast(0f),
            minZoom = minZ,
            maxZoom = maxZ,
            currentZoom = curZ
        )
    }

    private fun emitState() {
        val state = buildUiState()
        if (isForegroundActive) {
            val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            nm.notify(NOTIFICATION_ID, buildNotification(state))
        }
        stateListener?.invoke(state)
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "Live Broadcast & Recording",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "Keeps live stream and local MP4 recording active in background"
            }
            val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            nm.createNotificationChannel(channel)
        }
    }

    private fun buildNotification(state: BroadcastUiState): Notification {
        val openIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val openPending = PendingIntent.getActivity(
            this,
            0,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val stopIntent = Intent(this, BroadcastService::class.java).apply {
            action = ACTION_STOP_ALL
        }
        val stopPending = PendingIntent.getService(
            this,
            1,
            stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.presence_video_online)
            .setContentTitle("StatsKeeper Broadcaster • ${state.statusBadge}")
            .setContentText(state.statsLine)
            .setOngoing(true)
            .setContentIntent(openPending)
            .addAction(android.R.drawable.ic_media_pause, "Stop", stopPending)
            .build()
    }

    private fun showToast(message: String) {
        mainHandler.post {
            Toast.makeText(applicationContext, message, Toast.LENGTH_LONG).show()
        }
    }

    // --- ConnectChecker callbacks ---

    override fun onConnectionStarted(url: String) {
        mainHandler.post { emitState() }
    }

    override fun onConnectionSuccess() {
        mainHandler.post {
            isReconnecting = false
            usingFallbackReconnect = false
            reconnectAttempts = 0
            emitState()
        }
    }

    override fun onConnectionFailed(reason: String) {
        Log.w(TAG, "RTMP connection failed: $reason")
        mainHandler.post {
            currentBitrateKbps = null
            if (shouldStream && !activeStreamUrl.isNullOrEmpty()) {
                isReconnecting = true
                val handledByLibrary = genericStream.getStreamClient().reTry(3000L, reason, null)
                if (handledByLibrary) {
                    usingFallbackReconnect = false
                } else {
                    reconnectAttempts += 1
                    val backoff = min(15_000L, 2_000L * (1 shl min(reconnectAttempts, 3)))
                    scheduleReconnect(backoff)
                }
                emitState()
            } else {
                showToast("Stream failed: $reason")
                if (genericStream.isStreaming) {
                    genericStream.stopStream()
                }
                stopVideoTimerIfIdle()
                stopForegroundIfIdle()
                emitState()
            }
        }
    }

    override fun onNewBitrate(bitrate: Long) {
        bitrateAdapter.adaptBitrate(bitrate, genericStream.getStreamClient().hasCongestion())
        mainHandler.post {
            currentBitrateKbps = bitrate / 1000L
            emitState()
        }
    }

    override fun onDisconnect() {
        mainHandler.post {
            currentBitrateKbps = null
            if (shouldStream && !activeStreamUrl.isNullOrEmpty() && !genericStream.isStreaming && !isReconnecting) {
                reconnectAttempts += 1
                scheduleReconnect(2000L)
            }
            emitState()
        }
    }

    override fun onAuthError() {
        mainHandler.post {
            shouldStream = false
            isReconnecting = false
            usingFallbackReconnect = false
            activeStreamUrl = null
            currentBitrateKbps = null
            mainHandler.removeCallbacks(reconnectRunnable)
            unregisterNetworkCallback()
            if (genericStream.isStreaming) {
                genericStream.stopStream()
            }
            showToast("Stream Key rejected (local recording kept running if active)")
            stopVideoTimerIfIdle()
            stopForegroundIfIdle()
            emitState()
        }
    }

    override fun onAuthSuccess() {}

    override fun onDestroy() {
        super.onDestroy()
        shouldStream = false
        videoTimerStartElapsedMs = -1L
        mainHandler.removeCallbacksAndMessages(null)
        replayExecutor.shutdownNow()
        cacheDir.listFiles { file -> file.name.startsWith("instant_replay_") }?.forEach {
            runCatching { it.delete() }
        }
        unregisterNetworkCallback()
        if (genericStream.isStreaming) genericStream.stopStream()
        if (genericStream.isRecording) stopRecording()
        if (genericStream.isOnPreview) genericStream.stopPreview()
        scoreBugWebView?.apply {
            stopLoading()
            destroy()
        }
        scoreBugWebView = null
        releaseLocks()
    }

    companion object {
        private const val TAG = "BroadcastService"
        const val PREFS_NAME = "broadcaster_prefs"
        const val KEY_STREAM_KEY = "yt_stream_key"
        const val KEY_SCOREBUG_GAME_ID = "scorebug_game_id"
        const val DEFAULT_SCOREBUG_GAME_ID = "5d1c34c5-d96c-478d-bae4-d3016e711ce2"
        const val SCOREBUG_BASE_URL = "https://www.statskeeperbasketball.com/obs/scorebug.html"
        const val KEY_VIDEO_QUALITY = "video_quality"
        const val QUALITY_720P = "720p"
        const val QUALITY_1080P = "1080p"
        const val KEY_AUTH_MODE = "auth_mode"
        const val AUTH_MODE_GOOGLE = "google"
        const val AUTH_MODE_MANUAL = "manual"
        const val KEY_HIGHLIGHT_CLIP_SEC = "highlight_clip_sec"
        const val KEY_SELECTED_GAME_TITLE = "selected_game_title"
        const val KEY_SELECTED_GAME_VENUE = "selected_game_venue"
        const val KEY_HOME_ABBR = "selected_home_abbr"
        const val KEY_AWAY_ABBR = "selected_away_abbr"
        const val KEY_GAME_STATUS = "selected_game_status"

        private const val CHANNEL_ID = "statskeeper_broadcast_channel"
        private const val NOTIFICATION_ID = 1001
        private const val ACTION_STOP_ALL = "com.statskeeper.broadcaster.STOP_ALL"

        const val VIDEO_WIDTH = 1280
        const val VIDEO_HEIGHT = 720
        private const val VIDEO_BITRATE = 2_500_000
        private const val MIN_VIDEO_BITRATE = 400_000
        private const val VIDEO_FPS = 30
        private const val MIN_FREE_BYTES = 200L * 1024L * 1024L
        const val DEFAULT_HIGHLIGHT_SEC = 10
        private const val WATERMARK_HEIGHT_PCT = 4.6f
        private const val DEFAULT_BUG_LEFT_FRAC = 64f / 1920f
        private const val DEFAULT_BUG_RIGHT_FRAC = 0.42f
        private const val DEFAULT_BUG_BOTTOM_FRAC = (1080f - 76f) / 1080f

        private const val BUG_METRICS_JS = """
            (function() {
              if (window.__statsKeeperBugHooked) return;
              window.__statsKeeperBugHooked = true;
              function report() {
                var bug = document.getElementById('bug');
                if (!bug || !window.innerWidth || !window.innerHeight) return;
                var r = bug.getBoundingClientRect();
                if (r.width <= 0 || r.height <= 0) return;
                AndroidScoreBug.onBugBounds(
                  r.left / window.innerWidth,
                  r.right / window.innerWidth,
                  r.top / window.innerHeight,
                  r.bottom / window.innerHeight
                );
              }
              report();
              var el = document.getElementById('bug');
              if (el && window.ResizeObserver) {
                new ResizeObserver(report).observe(el);
              }
              if (el && window.MutationObserver) {
                new MutationObserver(report).observe(el, {
                  childList: true,
                  subtree: true,
                  characterData: true
                });
              }
              window.addEventListener('resize', report);
              setInterval(report, 1500);
            })();
        """

        fun extractGameId(rawInput: String): String {
            val trimmed = rawInput.trim()
            if (trimmed.isEmpty()) return ""
            if (trimmed.startsWith("http://", ignoreCase = true) || trimmed.startsWith("https://", ignoreCase = true)) {
                runCatching {
                    Uri.parse(trimmed).getQueryParameter("game")?.trim()?.takeIf { it.isNotEmpty() }?.let {
                        return it
                    }
                }
            }
            return trimmed
        }

        fun buildScoreBugUrl(gameId: String): String {
            return Uri.parse(SCOREBUG_BASE_URL)
                .buildUpon()
                .appendQueryParameter("game", gameId)
                .appendQueryParameter("mode", "basic")
                .build()
                .toString()
        }
    }
}
