package com.statskeeper.broadcaster

import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.util.Log
import java.io.File
import java.nio.ByteBuffer

data class HighlightMarker(
    val index: Int,
    val endOffsetMs: Long,
    val durationSec: Int
)

/**
 * Losslessly extracts 10s / 20s highlight clips from a finished MP4 file
 * using Android's native MediaExtractor + MediaMuxer (no re-encoding,
 * zero extra CPU/heat while live streaming).
 */
object HighlightExtractor {
    private const val TAG = "HighlightExtractor"
    private const val BUFFER_SIZE = 1024 * 1024 // 1 MB sample buffer

    fun extractAll(
        sourceMp4: File,
        outputDir: File,
        markers: List<HighlightMarker>
    ): List<File> {
        if (!sourceMp4.exists() || sourceMp4.length() == 0L || markers.isEmpty()) {
            return emptyList()
        }
        if (!outputDir.exists()) outputDir.mkdirs()

        val baseName = sourceMp4.nameWithoutExtension
        val extracted = mutableListOf<File>()

        for (marker in markers) {
            val startMs = (marker.endOffsetMs - marker.durationSec * 1000L).coerceAtLeast(0L)
            val endMs = marker.endOffsetMs.coerceAtLeast(startMs + 500L)
            val clipFile = File(
                outputDir,
                "${baseName}_hl${String.format("%02d", marker.index)}_${marker.durationSec}s.mp4"
            )
            try {
                if (extractSegment(sourceMp4, clipFile, startMs * 1000L, endMs * 1000L)) {
                    extracted.add(clipFile)
                    Log.d(TAG, "Saved highlight clip: ${clipFile.name} (${startMs}ms..${endMs}ms)")
                } else {
                    clipFile.delete()
                }
            } catch (e: Exception) {
                Log.e(TAG, "Failed to extract highlight ${marker.index}", e)
                clipFile.delete()
            }
        }
        return extracted
    }

    private fun extractSegment(
        sourceMp4: File,
        outputMp4: File,
        startUs: Long,
        endUs: Long
    ): Boolean {
        val extractor = MediaExtractor()
        var muxer: MediaMuxer? = null
        var muxerStarted = false

        try {
            extractor.setDataSource(sourceMp4.absolutePath)
            val trackCount = extractor.trackCount
            if (trackCount <= 0) return false

            val sourceToMuxerTrack = mutableMapOf<Int, Int>()
            muxer = MediaMuxer(outputMp4.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)

            for (i in 0 until trackCount) {
                val format = extractor.getTrackFormat(i)
                val mime = format.getString(MediaFormat.KEY_MIME).orEmpty()
                if (mime.startsWith("video/") || mime.startsWith("audio/")) {
                    extractor.selectTrack(i)
                    sourceToMuxerTrack[i] = muxer.addTrack(format)
                }
            }
            if (sourceToMuxerTrack.isEmpty()) return false

            extractor.seekTo(startUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
            val buffer = ByteBuffer.allocate(BUFFER_SIZE)
            val bufferInfo = MediaCodec.BufferInfo()
            var baseTimeUs = -1L
            var samplesWritten = 0

            muxer.start()
            muxerStarted = true

            while (true) {
                val sampleTrack = extractor.sampleTrackIndex
                if (sampleTrack < 0) break

                val sampleTimeUs = extractor.sampleTime
                if (sampleTimeUs > endUs && samplesWritten > 0) break

                val dstTrack = sourceToMuxerTrack[sampleTrack]
                if (dstTrack == null) {
                    extractor.advance()
                    continue
                }

                buffer.clear()
                val sampleSize = extractor.readSampleData(buffer, 0)
                if (sampleSize < 0) break

                if (baseTimeUs < 0L) {
                    baseTimeUs = sampleTimeUs
                }

                bufferInfo.offset = 0
                bufferInfo.size = sampleSize
                bufferInfo.presentationTimeUs = (sampleTimeUs - baseTimeUs).coerceAtLeast(0L)
                bufferInfo.flags = extractor.sampleFlags

                muxer.writeSampleData(dstTrack, buffer, bufferInfo)
                samplesWritten += 1
                extractor.advance()
            }

            return samplesWritten > 0
        } finally {
            try {
                if (muxerStarted) muxer?.stop()
            } catch (_: Exception) {
            }
            try {
                muxer?.release()
            } catch (_: Exception) {
            }
            extractor.release()
        }
    }
}
