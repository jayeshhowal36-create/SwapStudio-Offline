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
                        throw RuntimeException("HTTP ${conn.responseCode} on$name")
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
                    
