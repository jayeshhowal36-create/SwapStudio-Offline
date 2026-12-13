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
        
