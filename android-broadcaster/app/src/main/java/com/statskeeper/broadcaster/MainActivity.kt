package com.statskeeper.broadcaster

import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.graphics.SurfaceTexture
import android.media.MediaPlayer
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import android.view.Surface
import android.view.SurfaceHolder
import android.view.TextureView
import android.view.View
import android.view.animation.DecelerateInterpolator
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.statskeeper.broadcaster.databinding.ActivityMainBinding
import java.io.File
import java.util.Locale

class MainActivity : AppCompatActivity(), SurfaceHolder.Callback {

    private lateinit var binding: ActivityMainBinding
    private val prefs by lazy { getSharedPreferences(BroadcastService.PREFS_NAME, MODE_PRIVATE) }
    private val mainHandler = Handler(Looper.getMainLooper())

    private var broadcastService: BroadcastService? = null
    private var isServiceBound = false
    private var isSurfaceReady = false
    private var lastBugWidthFraction = 0.42f
    private var lastMinZoom = 1f
    private var lastMaxZoom = 1f

    private var replayMediaPlayer: MediaPlayer? = null
    private var isReplayPrepared = false
    private var isUserSeekingReplay = false
    private var lastScrubSeekMs = 0L
    private var currentReplayFile: File? = null
    private var pendingReplayFile: File? = null
    private var replaySurface: Surface? = null

    private val corePermissions = arrayOf(
        Manifest.permission.CAMERA,
        Manifest.permission.RECORD_AUDIO
    )

    private val requestedPermissions: Array<String>
        get() = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            corePermissions + Manifest.permission.POST_NOTIFICATIONS
        } else {
            corePermissions
        }

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) {
        if (hasCameraAndMicPermissions()) {
            bindBroadcastServiceIfPermitted()
            attachPreviewIfReady()
        } else {
            Toast.makeText(this, "Camera and Microphone permissions are required.", Toast.LENGTH_LONG).show()
        }
    }

    private val replayProgressRunnable = object : Runnable {
        override fun run() {
            val mp = replayMediaPlayer
            if (mp == null || !isReplayPrepared) return
            if (!isUserSeekingReplay) {
                val pos = runCatching { mp.currentPosition }.getOrDefault(0).coerceAtLeast(0)
                val dur = binding.seekReplay.max.coerceAtLeast(1)
                val clamped = pos.coerceAtMost(dur)
                binding.seekReplay.progress = clamped
                binding.tvReplayTime.text = "${formatDurationMs(clamped)} / ${formatDurationMs(dur)}"
            }
            val playing = runCatching { mp.isPlaying }.getOrDefault(false)
            if (playing) {
                mainHandler.postDelayed(this, 100L)
            }
        }
    }

    private val replayAutoHideRunnable = Runnable {
        closeReplayOverlay(animate = true)
    }

    private val serviceConnection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            val binder = service as? BroadcastService.LocalBinder ?: return
            broadcastService = binder.getService().also { svc ->
                svc.setStateListener { state ->
                    runOnUiThread { renderUiState(state) }
                }
                svc.setReplayListener { file, highlightIndex, durationSec ->
                    runOnUiThread { showReplayOverlay(file, highlightIndex, durationSec) }
                }
            }
            isServiceBound = true
            attachPreviewIfReady()
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            broadcastService = null
            isServiceBound = false
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        binding.openGlView.holder.addCallback(this)
        binding.openGlView.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            updateControlsBarPosition(lastBugWidthFraction)
        }
        loadSettings()
        setupButtons()
        setupReplayControls()

        if (!hasCameraAndMicPermissions()) {
            permissionLauncher.launch(requestedPermissions)
        }
    }

    override fun onStart() {
        super.onStart()
        if (hasCameraAndMicPermissions()) {
            bindBroadcastServiceIfPermitted()
        }
    }

    override fun onStop() {
        super.onStop()
        closeReplayOverlay(animate = false)
        if (isServiceBound) {
            broadcastService?.setStateListener(null)
            broadcastService?.setReplayListener(null)
            unbindService(serviceConnection)
            isServiceBound = false
            broadcastService = null
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        closeReplayOverlay(animate = false)
        replaySurface?.release()
        replaySurface = null
    }

    private fun bindBroadcastServiceIfPermitted() {
        if (isServiceBound || !hasCameraAndMicPermissions()) return
        val intent = Intent(this, BroadcastService::class.java)
        startService(intent)
        bindService(intent, serviceConnection, Context.BIND_AUTO_CREATE)
    }

    private fun hasCameraAndMicPermissions(): Boolean = corePermissions.all {
        ContextCompat.checkSelfPermission(this, it) == PackageManager.PERMISSION_GRANTED
    }

    private fun loadSettings() {
        binding.etStreamKey.setText(prefs.getString(BroadcastService.KEY_STREAM_KEY, ""))
        when (prefs.getString(BroadcastService.KEY_VIDEO_QUALITY, BroadcastService.QUALITY_720P)) {
            BroadcastService.QUALITY_1080P -> binding.rbQuality1080p.isChecked = true
            else -> binding.rbQuality720p.isChecked = true
        }
        val storedGameId = if (prefs.contains(BroadcastService.KEY_SCOREBUG_GAME_ID)) {
            BroadcastService.extractGameId(prefs.getString(BroadcastService.KEY_SCOREBUG_GAME_ID, "").orEmpty())
        } else {
            BroadcastService.DEFAULT_SCOREBUG_GAME_ID
        }
        binding.etGameId.setText(storedGameId)

        val clipSec = prefs.getInt(BroadcastService.KEY_HIGHLIGHT_CLIP_SEC, BroadcastService.DEFAULT_HIGHLIGHT_SEC)
        binding.btnSaveHighlight.text = "Replay ${clipSec}s"

        val homeAbbr = prefs.getString(BroadcastService.KEY_HOME_ABBR, "LAL").orEmpty().ifBlank { "HOME" }
        val awayAbbr = prefs.getString(BroadcastService.KEY_AWAY_ABBR, "BOS").orEmpty().ifBlank { "AWAY" }
        binding.tvScoreBugSafeHint.text = "•  SCOREBUG SAFE AREA • $homeAbbr 0 vs $awayAbbr 0"
        binding.btnGameId.text = "$homeAbbr vs $awayAbbr"
    }

    private fun selectedQuality(): String = when (binding.rgQuality.checkedRadioButtonId) {
        R.id.rbQuality1080p -> BroadcastService.QUALITY_1080P
        else -> BroadcastService.QUALITY_720P
    }

    private fun saveSettingsFromInputs() {
        val streamKey = binding.etStreamKey.text.toString().trim()
        val gameId = BroadcastService.extractGameId(binding.etGameId.text.toString())
        binding.etGameId.setText(gameId)

        prefs.edit()
            .putString(BroadcastService.KEY_STREAM_KEY, streamKey)
            .putString(BroadcastService.KEY_VIDEO_QUALITY, selectedQuality())
            .putString(BroadcastService.KEY_SCOREBUG_GAME_ID, gameId)
            .apply()
    }

    private fun setupButtons() {
        binding.btnGameId.setOnClickListener {
            val intent = Intent(this, SetupActivity::class.java).apply {
                putExtra(SetupActivity.EXTRA_START_STEP, 2)
            }
            startActivity(intent)
        }

        binding.btnSettings.setOnClickListener {
            binding.settingsPanel.visibility =
                if (binding.settingsPanel.visibility == View.VISIBLE) View.GONE else View.VISIBLE
        }

        binding.btnSaveSettings.setOnClickListener {
            saveSettingsFromInputs()
            binding.settingsPanel.visibility = View.GONE
            broadcastService?.reloadSettings(binding.openGlView)
            Toast.makeText(this, "Settings saved", Toast.LENGTH_SHORT).show()
        }

        binding.btnSwitchCam.setOnClickListener {
            broadcastService?.switchCamera()
        }

        binding.btnMute.setOnClickListener {
            broadcastService?.toggleMute()
        }

        binding.zoomSlider.onProgressChanged = { fraction ->
            val svc = broadcastService
            if (svc != null) {
                val (zoomVal, _) = svc.setZoomNormalized(fraction)
                binding.tvZoomLevel.text = String.format(Locale.US, "%.1fx", zoomVal)
            }
        }

        binding.btnSaveHighlight.setOnClickListener {
            broadcastService?.saveHighlightWithReplay()
        }

        binding.btnRecordOnly.setOnClickListener {
            if (!hasCameraAndMicPermissions()) {
                permissionLauncher.launch(requestedPermissions)
                return@setOnClickListener
            }
            ContextCompat.startForegroundService(this, Intent(this, BroadcastService::class.java))
            broadcastService?.toggleRecordOnly()
        }

        binding.btnGoLive.setOnClickListener {
            if (!hasCameraAndMicPermissions()) {
                permissionLauncher.launch(requestedPermissions)
                return@setOnClickListener
            }
            val svc = broadcastService ?: return@setOnClickListener
            if (svc.isBroadcastActive()) {
                svc.toggleGoLive("")
                return@setOnClickListener
            }

            val rawKey = prefs.getString(BroadcastService.KEY_STREAM_KEY, "").orEmpty().trim()
            if (rawKey.isEmpty()) {
                binding.settingsPanel.visibility = View.VISIBLE
                Toast.makeText(this, "Enter your Stream Key or RTMP URL first", Toast.LENGTH_LONG).show()
                return@setOnClickListener
            }
            val rtmpUrl = if (rawKey.startsWith("rtmp://") || rawKey.startsWith("rtmps://")) {
                rawKey
            } else {
                "rtmp://a.rtmp.youtube.com/live2/$rawKey"
            }
            ContextCompat.startForegroundService(this, Intent(this, BroadcastService::class.java))
            svc.toggleGoLive(rtmpUrl)
        }
    }

    private fun attachPreviewIfReady() {
        if (hasCameraAndMicPermissions() && isSurfaceReady) {
            broadcastService?.attachPreview(binding.openGlView)
        }
    }

    private fun renderUiState(state: BroadcastUiState) {
        binding.btnGoLive.text = getString(if (state.isStreaming) R.string.btn_stop_live else R.string.btn_go_live)
        val recLabel = if (state.isRecording) "■  Stop" else "●  Rec"
        val recDotColor = ContextCompat.getColor(
            this,
            if (state.isRecording) R.color.accent_live else R.color.accent_live_soft
        )
        binding.btnRecordOnly.text = android.text.SpannableString(recLabel).apply {
            setSpan(
                android.text.style.ForegroundColorSpan(recDotColor),
                0,
                1,
                android.text.Spanned.SPAN_EXCLUSIVE_EXCLUSIVE
            )
        }
        binding.btnRecordOnly.isEnabled = !state.isStreaming
        binding.btnMute.setImageResource(if (state.isMuted) R.drawable.ic_mic_off else R.drawable.ic_mic_on)
        binding.btnMute.contentDescription = getString(if (state.isMuted) R.string.btn_unmute else R.string.btn_mute)

        binding.tvStatus.text = state.statusBadge
        val badgeColorRes = when {
            state.isReconnecting -> R.color.accent_rec
            state.isStreaming -> R.color.accent_live
            state.isRecording -> R.color.accent_rec
            else -> R.color.accent_ready
        }
        binding.tvStatus.backgroundTintList = android.content.res.ColorStateList.valueOf(
            ContextCompat.getColor(this, badgeColorRes)
        )
        binding.tvVideoTimer.text = state.videoTimerText
        binding.tvStats.text = state.statsLine

        val canZoom = state.maxZoom > state.minZoom + 0.01f
        binding.zoomSlider.isEnabled = canZoom
        binding.zoomSliderContainer.alpha = if (canZoom) 1f else 0.45f
        val svc = broadcastService
        if (svc != null) {
            val zoomChangedCamera = lastMinZoom != state.minZoom || lastMaxZoom != state.maxZoom
            lastMinZoom = state.minZoom
            lastMaxZoom = state.maxZoom
            if (zoomChangedCamera || !binding.zoomSlider.isPressed) {
                binding.zoomSlider.setNormalizedProgress(
                    svc.zoomToNormalized(state.currentZoom, state.minZoom, state.maxZoom)
                )
                binding.tvZoomLevel.text = String.format(Locale.US, "%.1fx", state.currentZoom)
            }
        }

        updateControlsBarPosition(state.scoreBugWidthFraction)
    }

    private fun showGameIdDialog() {
        val currentId = BroadcastService.extractGameId(
            prefs.getString(BroadcastService.KEY_SCOREBUG_GAME_ID, "").orEmpty()
        )
        val input = EditText(this).apply {
            hint = "Enter Game ID or scorebug.html?game=... URL"
            setText(currentId)
            setSelection(text.length)
            setSingleLine(true)
        }
        val pad = (18 * resources.displayMetrics.density).toInt()
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad / 2, pad, 0)
            addView(input)
        }

        AlertDialog.Builder(this)
            .setTitle("ScoreBug Game ID")
            .setMessage("Loads statskeeperbasketball.com scorebug for this game (leave blank to hide).")
            .setView(container)
            .setPositiveButton("Apply") { _, _ ->
                val extracted = BroadcastService.extractGameId(input.text.toString())
                binding.etGameId.setText(extracted)
                val svc = broadcastService
                if (svc != null) {
                    svc.setScoreBugGameId(extracted)
                } else {
                    prefs.edit().putString(BroadcastService.KEY_SCOREBUG_GAME_ID, extracted).apply()
                }
                Toast.makeText(
                    this,
                    if (extracted.isEmpty()) "ScoreBug hidden" else "ScoreBug loaded for $extracted",
                    Toast.LENGTH_SHORT
                ).show()
            }
            .setNeutralButton("Clear") { _, _ ->
                binding.etGameId.setText("")
                val svc = broadcastService
                if (svc != null) {
                    svc.setScoreBugGameId("")
                } else {
                    prefs.edit().putString(BroadcastService.KEY_SCOREBUG_GAME_ID, "").apply()
                }
                Toast.makeText(this, "ScoreBug cleared", Toast.LENGTH_SHORT).show()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun updateControlsBarPosition(bugWidthFraction: Float) {
        lastBugWidthFraction = bugWidthFraction
        val viewW = binding.openGlView.width
        val viewH = binding.openGlView.height
        if (viewW <= 0 || viewH <= 0) return

        val streamAspect = BroadcastService.VIDEO_WIDTH.toFloat() / BroadcastService.VIDEO_HEIGHT.toFloat()
        val previewAspect = viewW.toFloat() / viewH.toFloat()
        val vpW: Float
        val vpX: Float
        if (streamAspect > previewAspect) {
            vpW = viewW.toFloat()
            vpX = 0f
        } else {
            vpW = viewH * streamAspect
            vpX = (viewW - vpW) / 2f
        }

        val density = resources.displayMetrics.density
        val gapPx = (8 * density).toInt()
        val bugRightPx = if (bugWidthFraction > 0f) (vpX + vpW * bugWidthFraction).toInt() else 0
        val minControlsWidthPx = (120 * density).toInt()
        val desiredLeftPx = if (bugRightPx > 0) {
            (bugRightPx + gapPx).coerceIn(0, (viewW - minControlsWidthPx).coerceAtLeast(0))
        } else {
            0
        }

        val lp = binding.controlsBar.layoutParams as FrameLayout.LayoutParams
        if (lp.leftMargin != desiredLeftPx) {
            lp.leftMargin = desiredLeftPx
            binding.controlsBar.layoutParams = lp
        }

        val rightVideoInsetPx = (viewW - (vpX + vpW)).toInt().coerceAtLeast(0)
        val zoomRightMarginPx = rightVideoInsetPx + gapPx
        val zoomLp = binding.zoomSliderContainer.layoutParams as FrameLayout.LayoutParams
        if (zoomLp.rightMargin != zoomRightMarginPx) {
            zoomLp.rightMargin = zoomRightMarginPx
            binding.zoomSliderContainer.layoutParams = zoomLp
        }

        val replayLp = binding.replayOverlayCard.layoutParams as FrameLayout.LayoutParams
        val replayLeftMarginPx = (14 * density).toInt()
        if (replayLp.leftMargin != replayLeftMarginPx) {
            replayLp.leftMargin = replayLeftMarginPx
            binding.replayOverlayCard.layoutParams = replayLp
        }
    }

    private fun setupReplayControls() {
        binding.replayTextureView.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
                replaySurface?.release()
                val created = Surface(surface)
                replaySurface = created
                replayMediaPlayer?.setSurface(created)
                if (pendingReplayFile != null) {
                    prepareReplayPlayer()
                }
            }

            override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) {}

            override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
                runCatching { replayMediaPlayer?.setSurface(null) }
                replaySurface?.release()
                replaySurface = null
                return true
            }

            override fun onSurfaceTextureUpdated(surface: SurfaceTexture) {}
        }

        binding.btnReplayClose.setOnClickListener {
            closeReplayOverlay(animate = true)
        }

        binding.btnReplayRestart.setOnClickListener {
            mainHandler.removeCallbacks(replayAutoHideRunnable)
            val mp = replayMediaPlayer ?: return@setOnClickListener
            if (!isReplayPrepared) return@setOnClickListener
            seekPlayerTo(mp, 0)
            val dur = binding.seekReplay.max.coerceAtLeast(1)
            binding.seekReplay.progress = 0
            binding.tvReplayTime.text = "${formatDurationMs(0)} / ${formatDurationMs(dur)}"
            if (!runCatching { mp.isPlaying }.getOrDefault(false)) {
                mp.start()
            }
            binding.btnReplayPlayPause.setImageResource(R.drawable.ic_replay_pause)
            mainHandler.removeCallbacks(replayProgressRunnable)
            mainHandler.post(replayProgressRunnable)
        }

        binding.btnReplayPlayPause.setOnClickListener {
            mainHandler.removeCallbacks(replayAutoHideRunnable)
            val mp = replayMediaPlayer ?: return@setOnClickListener
            if (!isReplayPrepared) return@setOnClickListener
            if (runCatching { mp.isPlaying }.getOrDefault(false)) {
                mp.pause()
                mainHandler.removeCallbacks(replayProgressRunnable)
                binding.btnReplayPlayPause.setImageResource(R.drawable.ic_replay_play)
            } else {
                val dur = binding.seekReplay.max.coerceAtLeast(1)
                val pos = runCatching { mp.currentPosition }.getOrDefault(0)
                if (pos >= dur - 150) {
                    seekPlayerTo(mp, 0)
                    binding.seekReplay.progress = 0
                }
                mp.start()
                binding.btnReplayPlayPause.setImageResource(R.drawable.ic_replay_pause)
                mainHandler.removeCallbacks(replayProgressRunnable)
                mainHandler.post(replayProgressRunnable)
            }
        }

        binding.seekReplay.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onStartTrackingTouch(seekBar: SeekBar) {
                isUserSeekingReplay = true
                mainHandler.removeCallbacks(replayAutoHideRunnable)
            }

            override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) {
                if (!fromUser) return
                val dur = seekBar.max.coerceAtLeast(1)
                binding.tvReplayTime.text = "${formatDurationMs(progress)} / ${formatDurationMs(dur)}"
                val now = SystemClock.elapsedRealtime()
                val mp = replayMediaPlayer
                if (mp != null && isReplayPrepared && now - lastScrubSeekMs >= 60L) {
                    lastScrubSeekMs = now
                    seekPlayerTo(mp, progress)
                }
            }

            override fun onStopTrackingTouch(seekBar: SeekBar) {
                isUserSeekingReplay = false
                val dur = seekBar.max.coerceAtLeast(1)
                val mp = replayMediaPlayer
                if (mp != null && isReplayPrepared) {
                    seekPlayerTo(mp, seekBar.progress)
                }
                binding.tvReplayTime.text = "${formatDurationMs(seekBar.progress)} / ${formatDurationMs(dur)}"
            }
        })
    }

    private fun showReplayOverlay(file: File, highlightIndex: Int, durationSec: Int) {
        mainHandler.removeCallbacks(replayAutoHideRunnable)
        mainHandler.removeCallbacks(replayProgressRunnable)
        releaseReplayPlayerOnly()

        if (currentReplayFile != null && currentReplayFile != file) {
            runCatching { currentReplayFile?.delete() }
        }
        currentReplayFile = file
        pendingReplayFile = file

        val nominalMs = durationSec * 1000
        binding.tvReplayTitle.text = "#$highlightIndex • LAST ${durationSec}s"
        binding.seekReplay.max = nominalMs
        binding.seekReplay.progress = 0
        binding.tvReplayTime.text = "${formatDurationMs(0)} / ${formatDurationMs(nominalMs)}"
        binding.btnReplayPlayPause.setImageResource(R.drawable.ic_replay_pause)

        binding.replayOverlayCard.animate().cancel()
        binding.replayOverlayCard.animate().setListener(null)
        val wasVisible = binding.replayOverlayCard.visibility == View.VISIBLE
        binding.replayOverlayCard.visibility = View.VISIBLE
        if (!wasVisible) {
            val slideDist = -280f * resources.displayMetrics.density
            binding.replayOverlayCard.translationX = slideDist
            binding.replayOverlayCard.alpha = 0f
            binding.replayOverlayCard.animate()
                .translationX(0f)
                .alpha(1f)
                .setDuration(260L)
                .setInterpolator(DecelerateInterpolator())
                .start()
        } else {
            binding.replayOverlayCard.translationX = 0f
            binding.replayOverlayCard.alpha = 1f
        }

        if (replaySurface != null) {
            prepareReplayPlayer()
        }
    }

    private fun prepareReplayPlayer() {
        val file = pendingReplayFile ?: return
        val surface = replaySurface ?: return
        pendingReplayFile = null
        releaseReplayPlayerOnly()

        val player = MediaPlayer()
        replayMediaPlayer = player
        isReplayPrepared = false
        try {
            player.setDataSource(file.absolutePath)
            player.setSurface(surface)
            player.setVolume(0f, 0f)
            player.isLooping = false
            player.setOnPreparedListener { mp ->
                if (replayMediaPlayer !== mp) return@setOnPreparedListener
                mp.setVolume(0f, 0f)
                isReplayPrepared = true
                val dur = mp.duration.coerceAtLeast(1000)
                binding.seekReplay.max = dur
                binding.seekReplay.progress = 0
                binding.tvReplayTime.text = "${formatDurationMs(0)} / ${formatDurationMs(dur)}"
                binding.btnReplayPlayPause.setImageResource(R.drawable.ic_replay_pause)
                mp.start()
                mainHandler.removeCallbacks(replayProgressRunnable)
                mainHandler.post(replayProgressRunnable)
            }
            player.setOnCompletionListener { mp ->
                if (replayMediaPlayer !== mp) return@setOnCompletionListener
                mainHandler.removeCallbacks(replayProgressRunnable)
                val dur = binding.seekReplay.max.coerceAtLeast(1)
                binding.seekReplay.progress = dur
                binding.tvReplayTime.text = "${formatDurationMs(dur)} / ${formatDurationMs(dur)}"
                binding.btnReplayPlayPause.setImageResource(R.drawable.ic_replay_play)
                if (!isUserSeekingReplay) {
                    mainHandler.removeCallbacks(replayAutoHideRunnable)
                    mainHandler.postDelayed(replayAutoHideRunnable, REPLAY_AUTO_HIDE_MS)
                }
            }
            player.setOnErrorListener { mp, _, _ ->
                if (replayMediaPlayer === mp) {
                    Toast.makeText(this, "Replay playback unavailable", Toast.LENGTH_SHORT).show()
                    closeReplayOverlay(animate = false)
                }
                true
            }
            player.prepareAsync()
        } catch (e: Exception) {
            releaseReplayPlayerOnly()
            Toast.makeText(this, "Replay error: ${e.message}", Toast.LENGTH_SHORT).show()
            closeReplayOverlay(animate = false)
        }
    }

    private fun closeReplayOverlay(animate: Boolean) {
        mainHandler.removeCallbacks(replayAutoHideRunnable)
        mainHandler.removeCallbacks(replayProgressRunnable)
        isUserSeekingReplay = false
        releaseReplayPlayerOnly()

        pendingReplayFile?.let { file -> runCatching { file.delete() } }
        pendingReplayFile = null
        currentReplayFile?.let { file -> runCatching { file.delete() } }
        currentReplayFile = null

        binding.replayOverlayCard.animate().cancel()
        binding.replayOverlayCard.animate().setListener(null)
        if (!animate || binding.replayOverlayCard.visibility != View.VISIBLE) {
            binding.replayOverlayCard.visibility = View.GONE
            binding.replayOverlayCard.translationX = 0f
            binding.replayOverlayCard.alpha = 1f
            return
        }

        val slideDist = -280f * resources.displayMetrics.density
        binding.replayOverlayCard.animate()
            .translationX(slideDist)
            .alpha(0f)
            .setDuration(220L)
            .withEndAction {
                binding.replayOverlayCard.visibility = View.GONE
                binding.replayOverlayCard.translationX = 0f
                binding.replayOverlayCard.alpha = 1f
            }
            .start()
    }

    private fun releaseReplayPlayerOnly() {
        isReplayPrepared = false
        val player = replayMediaPlayer ?: return
        replayMediaPlayer = null
        runCatching {
            if (player.isPlaying) player.stop()
        }
        runCatching { player.setSurface(null) }
        runCatching { player.reset() }
        runCatching { player.release() }
    }

    private fun seekPlayerTo(mp: MediaPlayer, msec: Int) {
        val clamped = msec.coerceAtLeast(0)
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                mp.seekTo(clamped.toLong(), MediaPlayer.SEEK_CLOSEST)
            } else {
                mp.seekTo(clamped)
            }
        }
    }

    private fun formatDurationMs(ms: Int): String {
        val totalSec = (ms / 1000).coerceAtLeast(0)
        val mins = totalSec / 60
        val secs = totalSec % 60
        return String.format(Locale.US, "%02d:%02d", mins, secs)
    }

    override fun surfaceCreated(holder: SurfaceHolder) {
        isSurfaceReady = true
        attachPreviewIfReady()
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {}

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        isSurfaceReady = false
        broadcastService?.detachPreview()
    }

    companion object {
        private const val REPLAY_AUTO_HIDE_MS = 2500L
    }
}
