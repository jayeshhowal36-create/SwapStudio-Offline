package com.swapstudio.offline

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.util.UUID

class CharacterMotionEngine(private val context: Context) {

    // Free public Hugging Face Spaces (No paid API key needed) - Auto-fallback list
    private val freeSpaces = listOf(
        "https://fffiloni-mimic-motion.hf.space",
        "https://tencent-mimicmotion.hf.space",
        "https://kwaivgi-liveportrait.hf.space"
    )

    fun runCharacterMotionSwap(
        characterImageUri: Uri,
        motionVideoUri: Uri,
        onStatus: (String, Int) -> Unit
    ) {
        onStatus("Preparing character photo & motion video...", 10)
        val imgFile = copyUriToTempFile(characterImageUri, "char_src.jpg")
        val vidFile = copyUriToTempFile(motionVideoUri, "motion_ref.mp4")

        try {
            var lastError: Exception? = null
            for ((idx, baseUrl) in freeSpaces.withIndex()) {
                try {
                    val serverNum = idx + 1
                    onStatus("Connecting to Free Fast Server #$serverNum...", 20)
                    val uploadedImg = uploadToGradio(baseUrl, imgFile, "image/jpeg")

                    onStatus("Uploading motion video to Server #$serverNum...", 40)
                    val uploadedVid = uploadToGradio(baseUrl, vidFile, "video/mp4")

                    onStatus("Processing Character & Motion Swap on Server #$serverNum...", 60)
                    val eventId = submitGradioJob(baseUrl, uploadedImg, uploadedVid)

                    onStatus("Rendering fast output on Server #$serverNum...", 78)
                    val resultUrl = pollGradioResult(baseUrl, eventId)

                    onStatus("Downloading video to phone...", 92)
                    val outFile = File(context.cacheDir, "SwapStudio_FastOnline_${System.currentTimeMillis()}.mp4")
                    downloadFile(resultUrl, outFile)
                    saveVideoToGallery(outFile)

                    onStatus("DONE! Saved to Movies/SwapStudio", 100)
                    return
                } catch (e: Exception) {
                    lastError = e
                }
            }
            throw RuntimeException("All free servers busy right now: ${lastError?.message}")
        } finally {
            imgFile.delete()
            vidFile.delete()
        }
    }

    private fun copyUriToTempFile(uri: Uri, name: String): File {
        val out = File(context.cacheDir, name)
        context.contentResolver.openInputStream(uri)?.use { input ->
            FileOutputStream(out).use { output -> input.copyTo(output) }
        } ?: throw RuntimeException("Cannot read file: $name")
        return out
    }

    private fun uploadToGradio(baseUrl: String, file: File, mimeType: String): String {
        val boundary = "----SwapStudioBoundary${UUID.randomUUID()}"
        val conn = (URL("$baseUrl/gradio_api/upload").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 15000
            readTimeout = 60000
            setRequestProperty("Content-Type", "multipart/form-data; boundary=$boundary")
        }

        DataOutputStream(conn.outputStream).use { dos ->
            dos.writeBytes("--$boundary\r\n")
            dos.writeBytes("Content-Disposition: form-data; name=\"files\"; filename=\"${file.name}\"\r\n")
            dos.writeBytes("Content-Type: $mimeType\r\n\r\n")
            file.inputStream().use { it.copyTo(dos) }
            dos.writeBytes("\r\n--$boundary--\r\n")
            dos.flush()
        }

        if (conn.responseCode !in 200..299) {
            throw RuntimeException("Server busy (HTTP ${conn.responseCode})")
        }
        val resp = conn.inputStream.bufferedReader().use { it.readText() }
        return JSONArray(resp).getString(0)
    }

    private fun submitGradioJob(baseUrl: String, imgPath: String, vidPath: String): String {
        val payload = JSONObject().apply {
            put("data", JSONArray().apply {
                put(JSONObject().put("path", imgPath))
                put(JSONObject().put("path", vidPath))
                put(12)  // Fast step count for quick free GPU turnaround
                put(2.0) // Guidance scale
            })
        }

        val conn = (URL("$baseUrl/gradio_api/call/infer").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 15000
            readTimeout = 45000
            setRequestProperty("Content-Type", "application/json")
        }

        conn.outputStream.use { it.write(payload.toString().toByteArray(Charsets.UTF_8)) }
        if (conn.responseCode !in 200..299) {
            throw RuntimeException("Queue full (HTTP ${conn.responseCode})")
        }
        val resp = conn.inputStream.bufferedReader().use { it.readText() }
        return JSONObject(resp).getString("event_id")
    }

    private fun pollGradioResult(baseUrl: String, eventId: String): String {
        val conn = (URL("$baseUrl/gradio_api/call/infer/$eventId").openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = 20000
            readTimeout = 240000
        }

        BufferedReader(InputStreamReader(conn.inputStream)).use { reader ->
            var line: String?
            while (reader.readLine().also { line = it } != null) {
                val trimmed = line!!.trim()
                if (trimmed.startsWith("data:")) {
                    val jsonStr = trimmed.removePrefix("data:").trim()
                    if (jsonStr.startsWith("[")) {
                        val arr = JSONArray(jsonStr)
                        val first = arr.get(0)
                        if (first is JSONObject) {
                            if (first.has("url")) return first.getString("url")
                            if (first.has("path")) return "$baseUrl/gradio_api/file=${first.getString("path")}"
                        } else if (first is String && first.startsWith("http")) {
                            return first
                        }
                    }
                }
            }
        }
        throw RuntimeException("Server timed out")
    }

    private fun downloadFile(fileUrl: String, dest: File) {
        val conn = (URL(fileUrl).openConnection() as HttpURLConnection).apply {
            instanceFollowRedirects = true
            connectTimeout = 20000
            readTimeout = 120000
        }
        conn.inputStream.use { input ->
            FileOutputStream(dest).use { output -> input.copyTo(output) }
        }
    }

    private fun saveVideoToGallery(file: File) {
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, file.name)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/SwapStudio")
            }
        }
        val uri = context.contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values) ?: return
        context.contentResolver.openOutputStream(uri)?.use { out ->
            file.inputStream().use { input -> input.copyTo(out) }
        }
    }
}
