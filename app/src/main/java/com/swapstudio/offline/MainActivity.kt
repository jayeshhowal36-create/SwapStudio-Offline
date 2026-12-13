package com.swapstudio.offline

import android.content.ContentValues
import android.graphics.*
import android.media.*
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var engine: FaceSwapEngine
    private lateinit var tvStatus: TextView
    private lateinit var progressBar: ProgressBar
    private lateinit var spinnerPerson: Spinner

    private var sourcePhotoUri: Uri? = null
    private var targetVideoUri: Uri? = null
    private val detectedClusterEmbeddings = mutableListOf<FloatArray>()
    private val executor = Executors.newSingleThreadExecutor()

    private val detector by lazy {
        val opts = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .build()
        FaceDetection.getClient(opts)
    }

    private val pickPhoto = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            sourcePhotoUri = uri
            tvStatus.text = "Status: Source photo selected"
        }
    }

    private val pickVideo = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            targetVideoUri = uri
            tvStatus.text = "Status: Target video selected"
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        engine = FaceSwapEngine(this)
        tvStatus = findViewById(R.id.tvStatus)
        progressBar = findViewById(R.id.progressBar)
        spinnerPerson = findViewById(R.id.spinnerPerson)

        findViewById<Button>(R.id.btnDownloadModels).setOnClickListener { downloadOfflineModels() }
        findViewById<Button>(R.id.btnPickPhoto).setOnClickListener { pickPhoto.launch("image/*") }
        findViewById<Button>(R.id.btnPickVideo).setOnClickListener { pickVideo.launch("video/*") }
        findViewById<Button>(R.id.btnScanFaces).setOnClickListener { scanMultiPersonFaces() }
        findViewById<Button>(R.id.btnStartSwap).setOnClickListener { startOfflineSwap() }

        if (engine.initModels()) {
            tvStatus.text = "Status: Offline models ready!"
        }
    }

    private fun openRedirectStream(startUrl: String): HttpURLConnection {
        var currentUrl = startUrl
        var redirects = 0
        while (redirects < 8) {
            val conn = URL(currentUrl).openConnection() as HttpURLConnection
            conn.instanceFollowRedirects = true
            conn.setRequestProperty("User-Agent", "Mozilla/5.0 (Android)")
            conn.connectTimeout = 25000
            conn.readTimeout = 90000
            val code = conn.responseCode
            if (code in 300..399) {
                val next = conn.getHeaderField("Location") ?: break
                currentUrl = if (next.startsWith("http")) next else URL(URL(currentUrl), next).toString()
                conn.disconnect()
                redirects++
            } else {
                return conn
            }
        }
        throw RuntimeException("Too many redirects for $startUrl")
    }

    private fun downloadOfflineModels() {
        executor.execute {
            try {
                val dir = File(filesDir, "models").apply { mkdirs() }
                val models = listOf(
                    "w600k_r50.onnx" to "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
                    "inswapper_128.onnx" to "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
                )
                for ((name, link) in models) {
                    val outFile = File(dir, name)
                    if (outFile.exists() && outFile.length() > 10_000_000L) continue
                    runOnUiThread { tvStatus.text = "Downloading $name (First time only)..." }
                    val conn = openRedirectStream(link)
                    if (conn.responseCode != 200) {
                        throw RuntimeException("HTTP ${conn.responseCode} on $name")
                    }
                    val total = conn.contentLength.coerceAtLeast(1)
                    conn.inputStream.use { input ->
                        FileOutputStream(outFile).use { output ->
                            val buf = ByteArray(16384)
                            var read: Int
                            var downloaded = 0L
                            while (input.read(buf).also { read = it } != -1) {
                                output.write(buf, 0, read)
                                downloaded += read
                                val pct = ((downloaded * 100) / total).toInt().coerceIn(0, 100)
                                runOnUiThread { progressBar.progress = pct }
                            }
                        }
                    }
                }
                val ok = engine.initModels()
                runOnUiThread {
                    progressBar.progress = 100
                    tvStatus.text = if (ok) "Status: Offline Models Ready!" else "Status: Model load failed"
                }
            } catch (e: Exception) {
                runOnUiThread { tvStatus.text = "Download Error: ${e.message}" }
            }
        }
    }

    private fun scanMultiPersonFaces() {
        val vUri = targetVideoUri ?: run {
            tvStatus.text = "Status: Select target video first"
            return
        }
        if (!engine.initModels()) {
            tvStatus.text = "Status: Tap '0. Setup Offline Models' first"
            return
        }
        executor.execute {
            try {
                runOnUiThread { tvStatus.text = "Scanning people in video..." }
                detectedClusterEmbeddings.clear()
                val retriever = MediaMetadataRetriever()
                retriever.setDataSource(this, vUri)
                val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 3000L
                val stepMs = (durationMs / 8).coerceAtLeast(400L)

                var t = 0L
                while (t < durationMs) {
                    val bmp = retriever.getFrameAtTime(t * 1000L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                    if (bmp != null) {
                        val faces = com.google.android.gms.tasks.Tasks.await(detector.process(InputImage.fromBitmap(bmp, 0)))
                        for (face in faces) {
                            val r = face.boundingBox
                            val left = r.left.coerceAtLeast(0)
                            val top = r.top.coerceAtLeast(0)
                            val right = r.right.coerceAtMost(bmp.width)
                            val bottom = r.bottom.coerceAtMost(bmp.height)
                            if (right - left > 20 && bottom - top > 20) {
                                val crop = Bitmap.createBitmap(bmp, left, top, right - left, bottom - top)
                                val emb = engine.extractEmbedding(crop)
                                crop.recycle()
                                val isKnown = detectedClusterEmbeddings.any { engine.cosineSimilarity(it, emb) > 0.55f }
                                if (!isKnown) detectedClusterEmbeddings.add(emb)
                            }
                        }
                        bmp.recycle()
                    }
                    t += stepMs
                }
                retriever.release()

                val labels = if (detectedClusterEmbeddings.isEmpty()) {
                    listOf("No faces found")
                } else {
                    detectedClusterEmbeddings.indices.map { "Person #${it + 1}" }
                }
                runOnUiThread {
                    spinnerPerson.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, labels)
                    tvStatus.text = "Status: Found ${detectedClusterEmbeddings.size} person(s) in video"
                }
            } catch (e: Exception) {
                runOnUiThread { tvStatus.text = "Scan Error: ${e.message}" }
            }
        }
    }

        private fun startOfflineSwap() {
        val pUri = sourcePhotoUri
        val vUri = targetVideoUri
        if (pUri == null || vUri == null) {
            tvStatus.text = "Status: Select both photo and video first"
            return
        }
        if (!engine.initModels()) {
            tvStatus.text = "Status: Setup offline models first"
            return
        }
        val selectedIdx = spinnerPerson.selectedItemPosition
        val targetPersonEmb = detectedClusterEmbeddings.getOrNull(selectedIdx)

        executor.execute {
            try {
                runOnUiThread { tvStatus.text = "Extracting source face..." }
                val srcBmp = contentResolver.openInputStream(pUri).use { BitmapFactory.decodeStream(it) }
                val srcFaces = com.google.android.gms.tasks.Tasks.await(detector.process(InputImage.fromBitmap(srcBmp, 0)))
                if (srcFaces.isEmpty()) {
                    runOnUiThread { tvStatus.text = "Status: No face detected in source photo" }
                    return@execute
                }
                val sr = srcFaces[0].boundingBox
                val sCrop = Bitmap.createBitmap(
                    srcBmp,
                    sr.left.coerceAtLeast(0),
                    sr.top.coerceAtLeast(0),
                    (sr.right.coerceAtMost(srcBmp.width) - sr.left.coerceAtLeast(0)).coerceAtLeast(10),
                    (sr.bottom.coerceAtMost(srcBmp.height) - sr.top.coerceAtLeast(0)).coerceAtLeast(10)
                )
                val sourceEmbedding = engine.extractEmbedding(sCrop)
                sCrop.recycle()
                srcBmp.recycle()

                val retriever = MediaMetadataRetriever()
                retriever.setDataSource(this, vUri)
                val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 3000L
                val fps = 15
                val totalFrames = ((durationMs / 1000.0) * fps).toInt().coerceAtLeast(1)

                val firstFrame = retriever.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST)!!
                val outW = (firstFrame.width / 2) * 2
                val outH = (firstFrame.height / 2) * 2
                firstFrame.recycle()

                val outFile = File(cacheDir, "swapstudio_out_${System.currentTimeMillis()}.mp4")
                val encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
                val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, outW, outH).apply {
                    setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
                    setInteger(MediaFormat.KEY_BIT_RATE, 2_500_000)
                    setInteger(MediaFormat.KEY_FRAME_RATE, fps)
                    setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
                }
                encoder.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                encoder.start()

                val muxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
                var trackIndex = -1
                var muxerStarted = false
                val bufferInfo = MediaCodec.BufferInfo()

                for (i in 0 until totalFrames) {
                    val timeUs = (i * 1_000_000L) / fps
                    val rawFrame = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST) ?: continue
                    var working = Bitmap.createScaledBitmap(rawFrame, outW, outH, true)
                    rawFrame.recycle()

                    val faces = com.google.android.gms.tasks.Tasks.await(detector.process(InputImage.fromBitmap(working, 0)))
                    for (face in faces) {
                        val r = face.boundingBox
                        val l = r.left.coerceAtLeast(0)
                        val t = r.top.coerceAtLeast(0)
                        val ri = r.right.coerceAtMost(outW)
                        val bo = r.bottom.coerceAtMost(outH)
                        if (ri - l <= 20 || bo - t <= 20) continue

                        val shouldSwap = if (targetPersonEmb != null && faces.size > 1) {
                            val fCrop = Bitmap.createBitmap(working, l, t, ri - l, bo - t)
                            val fEmb = engine.extractEmbedding(fCrop)
                            fCrop.recycle()
                            engine.cosineSimilarity(fEmb, targetPersonEmb) > 0.52f
                        } else {
                            true
                        }

                        if (shouldSwap) {
                            val swapped = engine.swapSingleFace(working, Rect(l, t, ri, bo), sourceEmbedding)
                            working.recycle()
                            working = swapped
                        }
                    }

                    val yuv = bitmapToNV12(working, outW, outH)
                    working.recycle()

                    val inIdx = encoder.dequeueInputBuffer(10000)
                    if (inIdx >= 0) {
                        val inBuf = encoder.getInputBuffer(inIdx)!!
                        inBuf.clear()
                        inBuf.put(yuv)
                        encoder.queueInputBuffer(inIdx, 0, yuv.size, timeUs, 0)
                    }

                    var outIdx = encoder.dequeueOutputBuffer(bufferInfo, 10000)
                    while (outIdx >= 0) {
                        val outBuf = encoder.getOutputBuffer(outIdx)!!
                        if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) bufferInfo.size = 0
                        if (bufferInfo.size != 0) {
                            if (!muxerStarted) {
                                trackIndex = muxer.addTrack(encoder.outputFormat)
                                muxer.start()
                                muxerStarted = true
                            }
                            outBuf.position(bufferInfo.offset)
                            outBuf.limit(bufferInfo.offset + bufferInfo.size)
                            muxer.writeSampleData(trackIndex, outBuf, bufferInfo)
                        }
                        encoder.releaseOutputBuffer(outIdx, false)
                        outIdx = encoder.dequeueOutputBuffer(bufferInfo, 0)
                    }

                    val pct = ((i + 1) * 100) / totalFrames
                    runOnUiThread {
                        progressBar.progress = pct
                        tvStatus.text = "Swapping Frame ${i + 1}/$totalFrames ($pct%)"
                    }
                }

                encoder.stop()
                encoder.release()
                if (muxerStarted) muxer.stop()
                muxer.release()
                retriever.release()

                saveVideoToGallery(outFile)
                runOnUiThread {
                    tvStatus.text = "DONE! Saved to Movies/SwapStudio"
                }
            } catch (e: Exception) {
                runOnUiThread { tvStatus.text = "Swap Error: ${e.message}" }
            }
        }
    }

    private fun bitmapToNV12(bmp: Bitmap, w: Int, h: Int): ByteArray {
        val argb = IntArray(w * h)
        bmp.getPixels(argb, 0, w, 0, 0, w, h)
        val yuv = ByteArray(w * h * 3 / 2)
        var yIndex = 0
        var uvIndex = w * h
        for (j in 0 until h) {
            for (i in 0 until w) {
                val c = argb[j * w + i]
                val r = (c shr 16) and 0xff
                val g = (c shr 8) and 0xff
                val b = c and 0xff
                val y = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
                yuv[yIndex++] = y.coerceIn(0, 255).toByte()
                if (j % 2 == 0 && i % 2 == 0) {
                    val u = ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128
                    val v = ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                    yuv[uvIndex++] = u.coerceIn(0, 255).toByte()
                    yuv[uvIndex++] = v.coerceIn(0, 255).toByte()
                }
            }
        }
        return yuv
    }

    private fun saveVideoToGallery(file: File) {
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, file.name)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/SwapStudio")
            }
        }
        val uri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values) ?: return
        contentResolver.openOutputStream(uri)?.use { out ->
            file.inputStream().use { input -> input.copyTo(out) }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        engine.close()
    }
}
