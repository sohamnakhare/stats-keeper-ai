package com.statskeeper.broadcaster

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.util.TypedValue
import android.view.MotionEvent
import android.view.View

/**
 * Vertical camera zoom slider anchored along the right edge of the preview video.
 * Dragging/tapping toward the top zooms in (+); moving downward zooms out (-).
 */
class VerticalZoomSliderView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    var onProgressChanged: ((Float) -> Unit)? = null

    private var progress = 0f

    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#55CBD5E1")
        style = Paint.Style.FILL
    }

    private val activeTrackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#0EA5E9")
        style = Paint.Style.FILL
    }

    private val thumbFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.FILL
    }

    private val thumbStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#0EA5E9")
        style = Paint.Style.STROKE
        strokeWidth = 2.5f * resources.displayMetrics.density
    }

    private val symbolPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#E2E8F0")
        textSize = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 13f, resources.displayMetrics)
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }

    private val trackRect = RectF()
    private val activeRect = RectF()

    fun setNormalizedProgress(value: Float) {
        val clamped = value.coerceIn(0f, 1f)
        if (clamped != progress) {
            progress = clamped
            invalidate()
        }
    }

    fun getNormalizedProgress(): Float = progress

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val density = resources.displayMetrics.density
        val cx = width / 2f
        val topLabelPad = 20f * density
        val bottomLabelPad = 20f * density
        val topY = topLabelPad
        val bottomY = (height - bottomLabelPad).coerceAtLeast(topY + 1f)
        val halfTrackW = 2.5f * density

        // Draw top '+' and bottom '-' symbols
        canvas.drawText("+", cx, 14f * density, symbolPaint)
        canvas.drawText("−", cx, height - 5f * density, symbolPaint)

        // Full vertical track
        trackRect.set(cx - halfTrackW, topY, cx + halfTrackW, bottomY)
        canvas.drawRoundRect(trackRect, halfTrackW, halfTrackW, trackPaint)

        // Active fill from bottom up to current progress
        val thumbY = bottomY - progress * (bottomY - topY)
        activeRect.set(cx - halfTrackW, thumbY, cx + halfTrackW, bottomY)
        canvas.drawRoundRect(activeRect, halfTrackW, halfTrackW, activeTrackPaint)

        // Thumb circle
        val thumbR = 8f * density
        canvas.drawCircle(cx, thumbY, thumbR, thumbFillPaint)
        canvas.drawCircle(cx, thumbY, thumbR, thumbStrokePaint)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!isEnabled) return false
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN,
            MotionEvent.ACTION_MOVE,
            MotionEvent.ACTION_UP,
            MotionEvent.ACTION_CANCEL -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                if (event.actionMasked == MotionEvent.ACTION_DOWN || event.actionMasked == MotionEvent.ACTION_MOVE) {
                    isPressed = true
                    val density = resources.displayMetrics.density
                    val topY = 20f * density
                    val bottomY = (height - 20f * density).coerceAtLeast(topY + 1f)
                    val next = ((bottomY - event.y) / (bottomY - topY)).coerceIn(0f, 1f)
                    if (next != progress) {
                        progress = next
                        invalidate()
                        onProgressChanged?.invoke(progress)
                    }
                } else {
                    isPressed = false
                    if (event.actionMasked == MotionEvent.ACTION_UP) {
                        performClick()
                    }
                }
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun performClick(): Boolean = super.performClick()
}
