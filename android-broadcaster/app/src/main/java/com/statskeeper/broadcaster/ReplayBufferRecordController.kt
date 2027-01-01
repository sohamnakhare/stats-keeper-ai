package com.statskeeper.broadcaster

import android.media.MediaCodec
import android.media.MediaFormat
import android.media.MediaMuxer
import android.util.Log
import com.pedro.common.AudioCodec
import com.pedro.common.VideoCodec
import com.pedro.library.base.recording.RecordController
import com.pedro.library.util.AndroidMuxerRecordController
import java.io.File
import java.io.FileDescriptor
import java.nio.ByteBuffer

/**
 * Delegating [RecordController] that forwards every frame to [AndroidMuxerRecordController]
 * for uninterrupted full-game MP4 recording while simultaneously maintaining a rolling
 * ~16-second in-memory H.264/AAC GOP ring buffer for zero-reencode instant 10s replays.
 */
class ReplayBufferRecordController(
    private val delegate: RecordController = AndroidMuxerRecordController()
) : RecordController {

    private class BufferedPacket(
        val isVideo: Boolean,
        val data: ByteArray,
        val ptsUs: Long,
        val flags: Int,
        val isKeyFrame: Boolean
    )

    private val lock = Any()
    private val ringBuffer = ArrayDeque<BufferedPacket>()
    private var totalBufferBytes = 0
    private var cachedVideoFormat: MediaFormat? = null
    private var cachedAudioFormat: MediaFormat? = null

    override fun startRecord(
        path: String,
        listener: RecordController.Listener?,
        tracks: RecordController.RecordTracks
    ) {
        delegate.startRecord(path, listener, tracks)
    }

    override fun startRecord(
        fd: FileDescriptor,
        listener: RecordController.Listener?,
        tracks: RecordController.RecordTracks
    ) {
        delegate.startRecord(fd, listener, tracks)
    }

    override fun stopRecord() {
        delegate.stopRecord()
    }

    override fun recordVideo(videoBuffer: ByteBuffer, videoInfo: MediaCodec.BufferInfo) {
        capturePacket(isVideo = true, buffer = videoBuffer, info = videoInfo)
        delegate.recordVideo(videoBuffer, videoInfo)
    }

    override fun recordAudio(audioBuffer: ByteBuffer, audioInfo: MediaCodec.BufferInfo) {
        capturePacket(isVideo = false, buffer = audioBuffer, info = audioInfo)
        delegate.recordAudio(audioBuffer, audioInfo)
    }

    override fun setVideoFormat(videoFormat: MediaFormat) {
        synchronized(lock) {
            cachedVideoFormat = videoFormat
        }
        delegate.setVideoFormat(videoFormat)
    }

    override fun setAudioFormat(audioFormat: MediaFormat) {
        synchronized(lock) {
            cachedAudioFormat = audioFormat
        }
        delegate.setAudioFormat(audioFormat)
    }

    override fun resetFormats() {
        synchronized(lock) {
            cachedVideoFormat = null
            cachedAudioFormat = null
            ringBuffer.clear()
            totalBufferBytes = 0
        }
        delegate.resetFormats()
    }

    override fun isRunning(): Boolean = delegate.isRunning()
    override fun isRecording(): Boolean = delegate.isRecording()
    override fun setVideoCodec(videoCodec: VideoCodec) = delegate.setVideoCodec(videoCodec)
    override fun setAudioCodec(audioCodec: AudioCodec) = delegate.setAudioCodec(audioCodec)
    override fun pauseRecord() = delegate.pauseRecord()
    override fun resumeRecord() = delegate.resumeRecord()
    override fun updateInfo(videoCodec: VideoCodec, audioCodec: AudioCodec) =
        delegate.updateInfo(videoCodec, audioCodec)

    override fun getVideoCodec(): VideoCodec = delegate.getVideoCodec()
    override fun getAudioCodec(): AudioCodec = delegate.getAudioCodec()
    override fun setRequestKeyFrame(requestKeyFrame: RecordController.RequestKeyFrame?) =
        delegate.setRequestKeyFrame(requestKeyFrame)

    override fun getStatus(): RecordController.Status = delegate.getStatus()

    /**
     * Losslessly writes the last [durationSec] seconds (starting at the nearest
     * keyframe at or before that mark) into [outputFile] without interrupting the
     * active recording or stream.
     */
    fun writeLastSecondsToMp4(outputFile: File, durationSec: Int = 6): Boolean {
        val videoFmt: MediaFormat
        val audioFmt: MediaFormat?
        val snapshot: List<BufferedPacket>

        synchronized(lock) {
            videoFmt = cachedVideoFormat ?: return false
            audioFmt = cachedAudioFormat
            if (ringBuffer.isEmpty()) return false

            val latestVideoPts = ringBuffer.lastOrNull { it.isVideo }?.ptsUs ?: return false
            val targetStartPts = latestVideoPts - durationSec * 1_000_000L

            // Pick the latest keyframe <= targetStartPts so replay covers at least 10s cleanly,
            // or the earliest available keyframe if recording started < 10s ago.
            var startIdx = -1
            var earliestKfIdx = -1
            for (i in ringBuffer.indices) {
                val pkt = ringBuffer[i]
                if (pkt.isVideo && pkt.isKeyFrame) {
                    if (earliestKfIdx < 0) earliestKfIdx = i
                    if (pkt.ptsUs <= targetStartPts) {
                        startIdx = i
                    }
                }
            }
            if (startIdx < 0) startIdx = earliestKfIdx
            if (startIdx < 0) return false

            val startPtsUs = ringBuffer[startIdx].ptsUs
            snapshot = ArrayList<BufferedPacket>(ringBuffer.size - startIdx).apply {
                for (i in startIdx until ringBuffer.size) {
                    val pkt = ringBuffer[i]
                    if (pkt.ptsUs >= startPtsUs) {
                        add(pkt)
                    }
                }
            }
        }

        if (snapshot.isEmpty()) return false
        outputFile.parentFile?.mkdirs()

        var muxer: MediaMuxer? = null
        var muxerStarted = false
        try {
            muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            val videoTrack = muxer.addTrack(videoFmt)
            val audioTrack = if (audioFmt != null && snapshot.any { !it.isVideo }) {
                muxer.addTrack(audioFmt)
            } else {
                -1
            }

            muxer.start()
            muxerStarted = true

            val basePtsUs = snapshot.first().ptsUs
            val info = MediaCodec.BufferInfo()
            var lastVideoPts = -1L
            var lastAudioPts = -1L
            var videoFramesWritten = 0

            for (pkt in snapshot) {
                if (!pkt.isVideo && audioTrack < 0) continue
                val track = if (pkt.isVideo) videoTrack else audioTrack
                var relPts = (pkt.ptsUs - basePtsUs).coerceAtLeast(0L)
                if (pkt.isVideo) {
                    if (relPts <= lastVideoPts) relPts = lastVideoPts + 1L
                    lastVideoPts = relPts
                    videoFramesWritten += 1
                } else {
                    if (relPts <= lastAudioPts) relPts = lastAudioPts + 1L
                    lastAudioPts = relPts
                }

                val buf = ByteBuffer.wrap(pkt.data)
                info.set(0, pkt.data.size, relPts, pkt.flags)
                muxer.writeSampleData(track, buf, info)
            }

            return videoFramesWritten > 0
        } catch (e: Exception) {
            Log.e(TAG, "Failed to write instant replay MP4", e)
            runCatching { outputFile.delete() }
            return false
        } finally {
            try {
                if (muxerStarted) muxer?.stop()
            } catch (_: Exception) {
            }
            try {
                muxer?.release()
            } catch (_: Exception) {
            }
        }
    }

    private fun capturePacket(isVideo: Boolean, buffer: ByteBuffer, info: MediaCodec.BufferInfo) {
        if (info.size <= 0) return
        if ((info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) return

        val dup = buffer.duplicate()
        val end = (info.offset + info.size).coerceAtMost(dup.capacity())
        if (info.offset < 0 || info.offset >= end) return
        dup.position(info.offset)
        dup.limit(end)

        val bytes = ByteArray(end - info.offset)
        dup.get(bytes)

        val isKey = isVideo && (
            (info.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME) != 0 ||
                isH264IdrFrame(bytes)
            )
        val packet = BufferedPacket(
            isVideo = isVideo,
            data = bytes,
            ptsUs = info.presentationTimeUs,
            flags = info.flags,
            isKeyFrame = isKey
        )

        synchronized(lock) {
            if (cachedVideoFormat == null && !isVideo) return
            ringBuffer.addLast(packet)
            totalBufferBytes += bytes.size
            pruneBufferLocked()
        }
    }

    private fun pruneBufferLocked() {
        val newestVideoPts = ringBuffer.lastOrNull { it.isVideo }?.ptsUs ?: return
        val keepFromTargetUs = newestVideoPts - BUFFER_WINDOW_US

        // Trim oldest packets while preserving at least one keyframe <= newestVideoPts - MIN_WINDOW_US
        while (ringBuffer.isNotEmpty() &&
            (ringBuffer.first().ptsUs < keepFromTargetUs || totalBufferBytes > MAX_BUFFER_BYTES)
        ) {
            val first = ringBuffer.first()
            if (first.isVideo && first.isKeyFrame && totalBufferBytes <= MAX_BUFFER_BYTES) {
                val hasLaterCoveredKeyframe = ringBuffer.any { pkt ->
                    pkt !== first &&
                        pkt.isVideo &&
                        pkt.isKeyFrame &&
                        pkt.ptsUs <= newestVideoPts - MIN_REPLAY_SPAN_US
                }
                if (!hasLaterCoveredKeyframe) break
            }
            ringBuffer.removeFirst()
            totalBufferBytes = (totalBufferBytes - first.data.size).coerceAtLeast(0)
        }
    }

    private fun isH264IdrFrame(data: ByteArray): Boolean {
        var i = 0
        val limit = data.size - 4
        while (i < limit) {
            if (data[i] == 0.toByte() && data[i + 1] == 0.toByte()) {
                val startCodeLen = when {
                    data[i + 2] == 1.toByte() -> 3
                    data[i + 2] == 0.toByte() && i + 3 < data.size && data[i + 3] == 1.toByte() -> 4
                    else -> 0
                }
                if (startCodeLen > 0 && i + startCodeLen < data.size) {
                    val nalType = data[i + startCodeLen].toInt() and 0x1F
                    if (nalType == 5) return true
                    i += startCodeLen
                    continue
                }
            }
            i += 1
        }
        return false
    }

    companion object {
        private const val TAG = "ReplayBuffer"
        private const val MIN_REPLAY_SPAN_US = 11_000_000L // Keep >= 11s so 10s replay always starts on keyframe
        private const val BUFFER_WINDOW_US = 16_000_000L
        private const val MAX_BUFFER_BYTES = 18 * 1024 * 1024 // 18 MB hard ceiling (~30s+ @ 4.5 Mbps)
    }
}
