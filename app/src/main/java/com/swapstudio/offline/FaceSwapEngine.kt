package com.swapstudio.offline

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.*
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.sqrt

class FaceSwapEngine(private val context: Context) {

    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var arcfaceSession: OrtSession? = null
    private var inswapperSession: OrtSession? = null

    fun initModels(): Boolean {
        val dir = File(context.filesDir, "models")
        val arcFile = File(dir, "w600k_r50.onnx")
        val swapFile = File(dir, "inswapper_128.onnx")
        if (!arcFile.exists() || !swapFile.exists()) return false

        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        arcfaceSession = ortEnv.createSession(arcFile.absolutePath, opts)
        inswapperSession = ortEnv.createSession(swapFile.absolutePath, opts)
        return true
    }

    fun extractEmbedding(faceBitmap: Bitmap): FloatArray {
        val session = arcfaceSession ?: throw IllegalStateException("Models not initialized")
        val resized = Bitmap.createScaledBitmap(faceBitmap, 112, 112, true)
        val inputBuffer = bitmapToNCHW(resized, 112, 112, mean = 127.5f, std = 127.5f, bgr = false)
        val inputName = session.inputNames.iterator().next()
        val tensor = OnnxTensor.createTensor(ortEnv, inputBuffer, longArrayOf(1, 3, 112, 112))
        val results = session.run(mapOf(inputName to tensor))
        val raw = (results[0].value as Array<FloatArray>)[0]
        tensor.close()
        results.close()
        resized.recycle()

        var norm = 0f
        for (v in raw) norm += v * v
        norm = sqrt(norm) + 1e-6f
        return FloatArray(raw.size) { i -> raw[i] / norm }
    }

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        var dot = 0f
        for (i in a.indices) dot += a[i] * b[i]
        return dot
    }

    fun swapSingleFace(frame: Bitmap, faceRect: Rect, sourceEmbedding: FloatArray): Bitmap {
        val session = inswapperSession ?: return frame
        val padX = (faceRect.width() * 0.25f).toInt()
        val padY = (faceRect.height() * 0.25f).toInt()
        val left = (faceRect.left - padX).coerceAtLeast(0)
        val top = (faceRect.top - padY).coerceAtLeast(0)
        val right = (faceRect.right + padX).coerceAtMost(frame.width)
        val bottom = (faceRect.bottom + padY).coerceAtMost(frame.height)
        val cropW = right - left
        val cropH = bottom - top
        if (cropW <= 10 || cropH <= 10) return frame

        val cropped = Bitmap.createBitmap(frame, left, top, cropW, cropH)
        val resized = Bitmap.createScaledBitmap(cropped, 128, 128, true)

        val targetTensor = OnnxTensor.createTensor(
            ortEnv,
            bitmapToNCHW(resized, 128, 128, mean = 0f, std = 255f, bgr = false),
            longArrayOf(1, 3, 128, 128)
        )
        val sourceTensor = OnnxTensor.createTensor(
            ortEnv,
            FloatBuffer.wrap(sourceEmbedding),
            longArrayOf(1, sourceEmbedding.size.toLong())
        )

        val inputs = mutableMapOf<String, OnnxTensor>()
        for (name in session.inputNames) {
            if (name.contains("source", ignoreCase = true) || name.contains("latent", ignoreCase = true)) {
                inputs[name] = sourceTensor
            } else {
                inputs[name] = targetTensor
            }
        }

        val results = session.run(inputs)
        val outputData = results[0].value as Array<Array<Array<FloatArray>>>
        val swapped128 = nchwToBitmap(outputData[0], 128, 128)

        targetTensor.close()
        sourceTensor.close()
        results.close()
        resized.recycle()
        cropped.recycle()

        val scaledBack = Bitmap.createScaledBitmap(swapped128, cropW, cropH, true)
        swapped128.recycle()

        val resultFrame = frame.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(resultFrame)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        val ovalPath = Path().apply {
            addOval(RectF(left.toFloat(), top.toFloat(), right.toFloat(), bottom.toFloat()), Path.Direction.CW)
        }
        canvas.save()
        canvas.clipPath(ovalPath)
        canvas.drawBitmap(scaledBack, left.toFloat(), top.toFloat(), paint)
        canvas.restore()
        scaledBack.recycle()

        return resultFrame
    }

    private fun bitmapToNCHW(bmp: Bitmap, w: Int, h: Int, mean: Float, std: Float, bgr: Boolean): FloatBuffer {
        val pixels = IntArray(w * h)
        bmp.getPixels(pixels, 0, w, 0, 0, w, h)
        val buf = FloatBuffer.allocate(3 * w * h)
        val planeSize = w * h
        for (i in 0 until planeSize) {
            val p = pixels[i]
            val r = ((p shr 16) and 0xFF).toFloat()
            val g = ((p shr 8) and 0xFF).toFloat()
            val b = (p and 0xFF).toFloat()
            if (bgr) {
                buf.put(i, (b - mean) / std)
                buf.put(planeSize + i, (g - mean) / std)
                buf.put(2 * planeSize + i, (r - mean) / std)
            } else {
                buf.put(i, (r - mean) / std)
                buf.put(planeSize + i, (g - mean) / std)
                buf.put(2 * planeSize + i, (b - mean) / std)
            }
        }
        buf.rewind()
        return buf
    }

    private fun nchwToBitmap(chw: Array<Array<FloatArray>>, w: Int, h: Int): Bitmap {
        val pixels = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val r = (chw[0][y][x] * 255f).toInt().coerceIn(0, 255)
                val g = (chw[1][y][x] * 255f).toInt().coerceIn(0, 255)
                val b = (chw[2][y][x] * 255f).toInt().coerceIn(0, 255)
                pixels[y * w + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
    }

    fun close() {
        arcfaceSession?.close()
        inswapperSession?.close()
    }
}
