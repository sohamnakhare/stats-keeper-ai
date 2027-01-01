package com.statskeeper.broadcaster

import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Typeface
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.statskeeper.broadcaster.databinding.ActivitySetupBinding

data class ActiveGameOption(
    val id: String,
    val title: String,
    val homeAbbr: String,
    val awayAbbr: String,
    val venue: String,
    val statusBadge: String,
    val isLive: Boolean
)

class SetupActivity : AppCompatActivity() {

    private lateinit var binding: ActivitySetupBinding
    private val prefs by lazy { getSharedPreferences(BroadcastService.PREFS_NAME, MODE_PRIVATE) }

    private var authMode: String = BroadcastService.AUTH_MODE_MANUAL
    private var selectedQuality: String = BroadcastService.QUALITY_720P
    private var selectedClipSec: Int = BroadcastService.DEFAULT_HIGHLIGHT_SEC
    private var isKeyVisible = false

    private val activeGames = listOf(
        ActiveGameOption(
            id = BroadcastService.DEFAULT_SCOREBUG_GAME_ID,
            title = "Lakers vs Celtics",
            homeAbbr = "LAL",
            awayAbbr = "BOS",
            venue = "Crypto.com Arena",
            statusBadge = "LIVE • Q1",
            isLive = true
        ),
        ActiveGameOption(
            id = "demo-gsw-phx-2026",
            title = "Warriors vs Suns",
            homeAbbr = "GSW",
            awayAbbr = "PHX",
            venue = "Chase Center",
            statusBadge = "Tip-off 7:30 PM",
            isLive = false
        ),
        ActiveGameOption(
            id = "demo-mil-mia-2026",
            title = "Bucks vs Heat",
            homeAbbr = "MIL",
            awayAbbr = "MIA",
            venue = "Fiserv Forum",
            statusBadge = "LIVE • Q2",
            isLive = true
        ),
        ActiveGameOption(
            id = "demo-nyk-phi-2026",
            title = "Knicks vs 76ers",
            homeAbbr = "NYK",
            awayAbbr = "PHI",
            venue = "Madison Square Garden",
            statusBadge = "Scheduled",
            isLive = false
        )
    )

    private var selectedGame: ActiveGameOption = activeGames.first()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivitySetupBinding.inflate(layoutInflater)
        setContentView(binding.root)

        loadSavedState()
        setupAuthStep()
        setupConfigStep()
        renderGameList()
        renderScoreBugPreview()
        renderResolutionSelection()
        renderClipSelection()
        renderAuthModeSection()

        val startStep = intent.getIntExtra(EXTRA_START_STEP, 1)
        if (startStep == 2) {
            showStep(2)
        } else {
            showStep(1)
        }
    }

    private fun loadSavedState() {
        authMode = prefs.getString(BroadcastService.KEY_AUTH_MODE, BroadcastService.AUTH_MODE_MANUAL)
            ?: BroadcastService.AUTH_MODE_MANUAL
        selectedQuality = prefs.getString(BroadcastService.KEY_VIDEO_QUALITY, BroadcastService.QUALITY_720P)
            ?: BroadcastService.QUALITY_720P
        selectedClipSec = prefs.getInt(BroadcastService.KEY_HIGHLIGHT_CLIP_SEC, BroadcastService.DEFAULT_HIGHLIGHT_SEC)
            .let { if (it == 5 || it == 10 || it == 15) it else 10 }

        binding.etSetupStreamKey.setText(prefs.getString(BroadcastService.KEY_STREAM_KEY, ""))

        val savedGameId = prefs.getString(BroadcastService.KEY_SCOREBUG_GAME_ID, "").orEmpty()
        selectedGame = activeGames.firstOrNull { it.id == savedGameId } ?: activeGames.first()
    }

    private fun showStep(step: Int) {
        if (step == 1) {
            binding.stepAuthContainer.visibility = View.VISIBLE
            binding.stepConfigContainer.visibility = View.GONE
        } else {
            binding.stepAuthContainer.visibility = View.GONE
            binding.stepConfigContainer.visibility = View.VISIBLE
            renderAuthModeSection()
        }
    }

    private fun setupAuthStep() {
        binding.btnContinueGoogle.setOnClickListener {
            authMode = BroadcastService.AUTH_MODE_GOOGLE
            prefs.edit().putString(BroadcastService.KEY_AUTH_MODE, authMode).apply()
            Toast.makeText(
                this,
                "Google Auth linked (demo mode) — stream key skipped",
                Toast.LENGTH_SHORT
            ).show()
            showStep(2)
        }

        binding.btnUseManualKey.setOnClickListener {
            authMode = BroadcastService.AUTH_MODE_MANUAL
            prefs.edit().putString(BroadcastService.KEY_AUTH_MODE, authMode).apply()
            showStep(2)
        }

        binding.btnTestOffline.setOnClickListener {
            savePreferences()
            launchCamera()
        }
    }

    private fun setupConfigStep() {
        binding.btnBackToAuth.setOnClickListener {
            showStep(1)
        }

        binding.btnSwitchToGoogle.setOnClickListener {
            authMode = BroadcastService.AUTH_MODE_GOOGLE
            renderAuthModeSection()
            Toast.makeText(this, "Switched to Google Auth", Toast.LENGTH_SHORT).show()
        }

        binding.btnSwitchToManualKey.setOnClickListener {
            authMode = BroadcastService.AUTH_MODE_MANUAL
            renderAuthModeSection()
        }

        binding.btnToggleKeyVisibility.setOnClickListener {
            isKeyVisible = !isKeyVisible
            val pos = binding.etSetupStreamKey.selectionStart
            binding.etSetupStreamKey.inputType = if (isKeyVisible) {
                InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            } else {
                InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
            }
            binding.etSetupStreamKey.setSelection(pos.coerceAtLeast(0).coerceAtMost(binding.etSetupStreamKey.text.length))
            binding.btnToggleKeyVisibility.text = if (isKeyVisible) "Hide" else "Show"
        }

        binding.btnPasteKey.setOnClickListener {
            val clipboard = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            val pasted = clipboard.primaryClip?.getItemAt(0)?.coerceToText(this)?.toString()?.trim().orEmpty()
            if (pasted.isNotEmpty()) {
                binding.etSetupStreamKey.setText(pasted)
                binding.etSetupStreamKey.setSelection(pasted.length)
                Toast.makeText(this, "Stream key pasted", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(this, "Clipboard is empty", Toast.LENGTH_SHORT).show()
            }
        }

        binding.optRes720p.setOnClickListener {
            selectedQuality = BroadcastService.QUALITY_720P
            renderResolutionSelection()
        }

        binding.optRes1080p.setOnClickListener {
            selectedQuality = BroadcastService.QUALITY_1080P
            renderResolutionSelection()
        }

        binding.optClip5s.setOnClickListener {
            selectedClipSec = 5
            renderClipSelection()
        }

        binding.optClip10s.setOnClickListener {
            selectedClipSec = 10
            renderClipSelection()
        }

        binding.optClip15s.setOnClickListener {
            selectedClipSec = 15
            renderClipSelection()
        }

        binding.btnEnterCamera.setOnClickListener {
            savePreferences()
            launchCamera()
        }
    }

    private fun renderAuthModeSection() {
        val isGoogle = authMode == BroadcastService.AUTH_MODE_GOOGLE
        binding.cardGoogleConnected.visibility = if (isGoogle) View.VISIBLE else View.GONE
        binding.cardManualStreamKey.visibility = if (isGoogle) View.GONE else View.VISIBLE
    }

    private fun renderGameList() {
        val container = binding.gamesListContainer
        container.removeAllViews()
        val d = resources.displayMetrics.density

        activeGames.forEachIndexed { index, game ->
            val isSelected = game.id == selectedGame.id
            val card = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setBackgroundResource(if (isSelected) R.drawable.bg_card_selected else R.drawable.bg_card_surface)
                setPadding((14 * d).toInt(), (12 * d).toInt(), (14 * d).toInt(), (12 * d).toInt())
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply {
                    if (index > 0) topMargin = (8 * d).toInt()
                }
                setOnClickListener {
                    selectedGame = game
                    renderGameList()
                    renderScoreBugPreview()
                }
            }

            val abbrBadge = TextView(this).apply {
                text = "${game.homeAbbr}\n${game.awayAbbr}"
                textSize = 11f
                typeface = Typeface.MONOSPACE
                gravity = Gravity.CENTER
                setTextColor(ContextCompat.getColor(this@SetupActivity, R.color.text_primary))
                setBackgroundResource(R.drawable.bg_segment_container)
                setPadding((8 * d).toInt(), (6 * d).toInt(), (8 * d).toInt(), (6 * d).toInt())
                minWidth = (46 * d).toInt()
            }

            val infoCol = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginStart = (12 * d).toInt()
                }
            }

            val titleTv = TextView(this).apply {
                text = game.title
                textSize = 15f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(ContextCompat.getColor(this@SetupActivity, R.color.text_primary))
            }

            val venueTv = TextView(this).apply {
                text = game.venue
                textSize = 12f
                setTextColor(ContextCompat.getColor(this@SetupActivity, R.color.text_muted))
            }

            infoCol.addView(titleTv)
            infoCol.addView(venueTv)

            val statusTv = TextView(this).apply {
                text = if (isSelected) "✓ ${game.statusBadge}" else game.statusBadge
                textSize = 11f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(
                    ContextCompat.getColor(
                        this@SetupActivity,
                        if (game.isLive) R.color.accent_ready else R.color.text_secondary
                    )
                )
            }

            card.addView(abbrBadge)
            card.addView(infoCol)
            card.addView(statusTv)
            container.addView(card)
        }
    }

    private fun renderScoreBugPreview() {
        binding.tvPreviewHome.text = "${selectedGame.homeAbbr}  0"
        binding.tvPreviewAway.text = "${selectedGame.awayAbbr}  0"
        binding.tvPreviewStatus.text = if (selectedGame.isLive) selectedGame.statusBadge else "PRE"
        binding.tvPreviewStatus.setBackgroundColor(
            ContextCompat.getColor(
                this,
                if (selectedGame.isLive) R.color.accent_live else R.color.surface_elevated
            )
        )
    }

    private fun renderResolutionSelection() {
        val is720 = selectedQuality == BroadcastService.QUALITY_720P
        binding.optRes720p.setBackgroundResource(if (is720) R.drawable.bg_segment_selected else 0)
        binding.optRes1080p.setBackgroundResource(if (!is720) R.drawable.bg_segment_selected else 0)
    }

    private fun renderClipSelection() {
        val opts = listOf(
            5 to binding.optClip5s,
            10 to binding.optClip10s,
            15 to binding.optClip15s
        )
        for ((sec, tv) in opts) {
            val active = selectedClipSec == sec
            tv.setBackgroundResource(if (active) R.drawable.bg_segment_selected else 0)
            tv.setTextColor(
                ContextCompat.getColor(this, if (active) R.color.text_primary else R.color.text_secondary)
            )
        }
    }

    private fun savePreferences() {
        val key = binding.etSetupStreamKey.text.toString().trim()
        prefs.edit()
            .putString(BroadcastService.KEY_AUTH_MODE, authMode)
            .putString(BroadcastService.KEY_STREAM_KEY, key)
            .putString(BroadcastService.KEY_VIDEO_QUALITY, selectedQuality)
            .putInt(BroadcastService.KEY_HIGHLIGHT_CLIP_SEC, selectedClipSec)
            .putString(BroadcastService.KEY_SCOREBUG_GAME_ID, selectedGame.id)
            .putString(BroadcastService.KEY_SELECTED_GAME_TITLE, selectedGame.title)
            .putString(BroadcastService.KEY_SELECTED_GAME_VENUE, selectedGame.venue)
            .putString(BroadcastService.KEY_HOME_ABBR, selectedGame.homeAbbr)
            .putString(BroadcastService.KEY_AWAY_ABBR, selectedGame.awayAbbr)
            .putString(BroadcastService.KEY_GAME_STATUS, selectedGame.statusBadge)
            .apply()
    }

    private fun launchCamera() {
        startActivity(Intent(this, MainActivity::class.java))
        finish()
    }

    companion object {
        const val EXTRA_START_STEP = "extra_start_step"
    }
}
