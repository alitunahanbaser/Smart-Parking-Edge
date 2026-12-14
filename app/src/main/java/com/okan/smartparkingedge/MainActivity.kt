package com.okan.smartparkingedge

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.os.Bundle
import android.view.ScaleGestureDetector
import android.view.View
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Collections
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private val DEBUG_UI = true

    private val BACKEND_URL = Secrets.BACKEND_URL
    private lateinit var sender: EventSender
    private val sendCooldownMap = mutableMapOf<String, Long>()
    private val SEND_COOLDOWN_MS = 8_000L

    private lateinit var tvAvailable: TextView
    private lateinit var tvEntryExit: TextView
    private lateinit var etCapacity: EditText
    private lateinit var btnSetCap: Button
    private lateinit var btnMinus: Button
    private lateinit var btnPlus: Button
    private lateinit var previewView: PreviewView
    private lateinit var cameraContainer: FrameLayout
    private lateinit var virtualLine: View
    private lateinit var seekLine: SeekBar
    private lateinit var btnToggle: Button
    private lateinit var btnReverseDirection: Button
    private lateinit var tvLogs: TextView
    private lateinit var ivDebug: ImageView

    private var totalCapacity = 100
    private var occupiedCount = 0
    private var entryCount = 0
    private var exitCount = 0
    private var lineRatio = 0.55f
    private var isMonitoring = false
    private var reverseDirection = false
    private var isProcessingFrame = false
    private var camera: Camera? = null

    private var pythonEngine: PyObject? = null
    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private var plateSession: OrtSession? = null
    private val textRecognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private val logHistory = mutableListOf<String>()

    private val plateCooldownMap = mutableMapOf<String, Long>()
    private val activeVehicles = mutableMapOf<String, Long>()
    private val COOLDOWN_MS = 10_000L

    private var lastLiveMs = 0L
    private var lastLiveText = ""
    private var lastGoodPlate: String? = null
    private var lastGoodMs = 0L
    private val votes = mutableListOf<Pair<Long, String>>()

    private val toDigit = mapOf('O' to '0', 'I' to '1', 'B' to '8', 'S' to '5', 'Z' to '2', 'G' to '6')
    private val toLetter = mapOf('0' to 'O', '1' to 'I', '8' to 'B', '5' to 'S', '2' to 'Z', '6' to 'G')
    private val trRegex = Regex("^(0[1-9]|[1-7][0-9]|8[01])[A-Z]{1,3}[0-9]{2,4}$")

    private val requestPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted ->
            if (isGranted) startCamera()
            else Toast.makeText(this, "Camera permission required", Toast.LENGTH_LONG).show()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvAvailable = findViewById(R.id.tvAvailable)
        tvEntryExit = findViewById(R.id.tvEntryExit)
        etCapacity = findViewById(R.id.etCapacity)
        btnSetCap = findViewById(R.id.btnSetCap)
        btnMinus = findViewById(R.id.btnMinus)
        btnPlus = findViewById(R.id.btnPlus)
        previewView = findViewById(R.id.previewView)
        cameraContainer = findViewById(R.id.cameraContainer)
        virtualLine = findViewById(R.id.virtualLine)
        seekLine = findViewById(R.id.seekLine)
        btnToggle = findViewById(R.id.btnToggle)
        btnReverseDirection = findViewById(R.id.btnReverseDirection)
        tvLogs = findViewById(R.id.tvLogs)
        ivDebug = findViewById(R.id.ivDebug)
        sender = EventSender(applicationContext, BACKEND_URL, "Gate 1", Secrets.DEVICE_KEY)
        sender.flush()

        if (!DEBUG_UI) ivDebug.visibility = View.GONE

        loadState()
        updateUI()

        Thread {
            try {
                if (!Python.isStarted()) {
                    Python.start(AndroidPlatform(this))
                }
                val py = Python.getInstance()
                val engine = py.getModule("parking_engine")
                engine.callAttr("reset_counters")
                pythonEngine = engine

                val env = OrtEnvironment.getEnvironment()
                val modelBytes = assets.open("yolov8n.onnx").readBytes()
                val opts1 = OrtSession.SessionOptions()
                opts1.setIntraOpNumThreads(4)
                opts1.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                val session = env.createSession(modelBytes, opts1)
                val plateBytes = assets.open("plate.onnx").readBytes()
                val opts2 = OrtSession.SessionOptions()
                opts2.setIntraOpNumThreads(4)
                opts2.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                val plateSess = env.createSession(plateBytes, opts2)
                ortEnv = env
                ortSession = session
                plateSession = plateSess

                runOnUiThread {
                    Toast.makeText(this, "AI Engine Ready", Toast.LENGTH_SHORT).show()
                }
            } catch (e: Exception) {
                e.printStackTrace()
                runOnUiThread {
                    Toast.makeText(this, "Init Error: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }.start()

        btnSetCap.setOnClickListener {
            val newCap = etCapacity.text.toString().toIntOrNull()
            if (newCap != null && newCap > 0) {
                totalCapacity = newCap
                saveState()
                updateUI()
            }
        }

        btnPlus.setOnClickListener {
            if (occupiedCount < totalCapacity) {
                occupiedCount++
                saveState()
                updateUI()
            }
        }

        btnMinus.setOnClickListener {
            if (occupiedCount > 0) {
                occupiedCount--
                saveState()
                updateUI()
            }
        }

        seekLine.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                lineRatio = (progress + 10) / 100f
                updateLineVisual()
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })

        cameraContainer.post { updateLineVisual() }

        btnToggle.setOnClickListener {
            isMonitoring = !isMonitoring
            if (isMonitoring) {
                pythonEngine?.callAttr("reset_counters")
                entryCount = 0
                exitCount = 0
                plateCooldownMap.clear()
                clearVotes()
                sendCooldownMap.clear()
                lastLiveText = ""
                updateUI()
                btnToggle.text = "STOP"
                btnToggle.setBackgroundColor(0xFFF44336.toInt())
            } else {
                btnToggle.text = "START"
                btnToggle.setBackgroundColor(0xFF4CAF50.toInt())
            }
        }

        btnReverseDirection.setOnClickListener {
            reverseDirection = !reverseDirection
            btnReverseDirection.text = if (reverseDirection) "Dir: Reversed" else "Dir: Normal"
        }

        if (savedInstanceState != null) {
            isMonitoring = savedInstanceState.getBoolean("monitoring")
            entryCount = savedInstanceState.getInt("entry")
            exitCount = savedInstanceState.getInt("exit")
            reverseDirection = savedInstanceState.getBoolean("reverse")
            seekLine.progress = savedInstanceState.getInt("line", 45)
            logHistory.clear()
            logHistory.addAll(savedInstanceState.getStringArrayList("logs") ?: arrayListOf())
            tvLogs.text = logHistory.joinToString("\n")
            btnReverseDirection.text = if (reverseDirection) "Dir: Reversed" else "Dir: Normal"
            if (isMonitoring) {
                btnToggle.text = "STOP"
                btnToggle.setBackgroundColor(0xFFF44336.toInt())
            }
            updateUI()
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun updateLineVisual() {
        val containerHeight = cameraContainer.height
        if (containerHeight > 0) {
            virtualLine.translationY = containerHeight * lineRatio
        }
    }

    private fun setupPinchToZoom() {
        val scaleGestureDetector = ScaleGestureDetector(this,
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    val zoomState = camera?.cameraInfo?.zoomState?.value ?: return true
                    val currentZoom = zoomState.zoomRatio
                    val newZoom = (currentZoom * detector.scaleFactor)
                        .coerceIn(zoomState.minZoomRatio, zoomState.maxZoomRatio)
                    camera?.cameraControl?.setZoomRatio(newZoom)
                    return true
                }
            })

        previewView.setOnTouchListener { _, event ->
            scaleGestureDetector.onTouchEvent(event)
            true
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }

            val imageAnalyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { analysis ->
                    analysis.setAnalyzer(cameraExecutor) { imageProxy ->
                        processImageProxy(imageProxy)
                    }
                }

            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA
            cameraProvider.unbindAll()
            camera = cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalyzer)
            setupPinchToZoom()
        }, ContextCompat.getMainExecutor(this))
    }

    private fun runVehicleModel(env: OrtEnvironment, session: OrtSession, tensorBytes: ByteArray): ByteArray {
        val floatBuffer = ByteBuffer.wrap(tensorBytes)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        val inputTensor = OnnxTensor.createTensor(
            env, floatBuffer, longArrayOf(1, 3, 320, 320)
        )
        try {
            val inputName = session.inputNames.iterator().next()
            val outputs = session.run(Collections.singletonMap(inputName, inputTensor))
            try {
                val rawOutTensor = outputs[0] as OnnxTensor
                val outFloatBuf = rawOutTensor.floatBuffer
                val bytes = ByteArray(outFloatBuf.remaining() * 4)
                ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer().put(outFloatBuf)
                return bytes
            } finally {
                outputs.close()
            }
        } finally {
            inputTensor.close()
        }
    }

    private fun processImageProxy(imageProxy: ImageProxy) {
        val pyEngine = pythonEngine
        val env = ortEnv
        val session = ortSession

        if (!isMonitoring || pyEngine == null || env == null || session == null || isProcessingFrame) {
            imageProxy.close()
            return
        }

        isProcessingFrame = true
        try {
            val bitmap = imageProxy.toBitmap()
            val rotated = rotateBitmap(bitmap, imageProxy.imageInfo.rotationDegrees.toFloat())
            val stream = ByteArrayOutputStream()
            rotated.compress(Bitmap.CompressFormat.JPEG, 90, stream)
            val jpegBytes = stream.toByteArray()

            val prepList = pyEngine.callAttr("preprocess_frame", jpegBytes).asList()
            val tensorBytes = prepList[0].toJava(ByteArray::class.java)
            val origW = prepList[1].toInt()
            val origH = prepList[2].toInt()

            val outBytes = runVehicleModel(env, session, tensorBytes)

            val resStr = pyEngine.callAttr(
                "postprocess_detections", outBytes, origW, origH, lineRatio, reverseDirection
            ).toString()

            val json = JSONObject(resStr)
            val eventsArr = json.optJSONArray("events")
            val eventCount = eventsArr?.length() ?: 0

            if (eventCount == 0) {
                liveRead(rotated)
            }

            for (k in 0 until eventCount) {
                handleEvent(rotated, eventsArr!!.getJSONObject(k))
            }
        } catch (e: Exception) {
            e.printStackTrace()
        } finally {
            isProcessingFrame = false
            imageProxy.close()
        }
    }

    private fun handleEvent(rotated: Bitmap, eventObj: JSONObject) {
        android.util.Log.d("EVENT", "fired")
        val dir = eventObj.getString("direction")
        val time = eventObj.getString("time")
        val cropArr = eventObj.getJSONArray("crop")

        val x1 = cropArr.getInt(0).coerceIn(0, rotated.width - 1)
        val y1 = cropArr.getInt(1).coerceIn(0, rotated.height - 1)
        val x2 = cropArr.getInt(2).coerceIn(x1 + 1, rotated.width)
        val y2 = cropArr.getInt(3).coerceIn(y1 + 1, rotated.height)

        val carCrop = Bitmap.createBitmap(rotated, x1, y1, x2 - x1, y2 - y1)
        val plateOnly = detectPlate(carCrop)
        val plateBmp = plateOnly ?: carCrop
        val dbg = if (plateOnly != null) "PLATE" else "CAR"
        android.util.Log.d(
            "CROP",
            "plateFound=${plateOnly != null} car=${carCrop.width}x${carCrop.height} out=${plateBmp.width}x${plateBmp.height}"
        )
        val upscale = minOf(3f, 1280f / maxOf(plateBmp.width, plateBmp.height))
        val scaledPlate = Bitmap.createScaledBitmap(
            plateBmp,
            (plateBmp.width * upscale).toInt().coerceAtLeast(1),
            (plateBmp.height * upscale).toInt().coerceAtLeast(1),
            true
        )
        if (DEBUG_UI) runOnUiThread { ivDebug.setImageBitmap(scaledPlate) }
        val inputImage = InputImage.fromBitmap(scaledPlate, 0)

        textRecognizer.process(inputImage)
            .addOnSuccessListener { visionText ->
                val raw1 = visionText.text.replace("\n", " ").trim()
                android.util.Log.d("OCR_TEST", "Raw1: $raw1")
                val plate1 = findPlate(visionText.text)
                if (plate1 != null) {
                    publishResult(plate1, raw1, dir, time, dbg)
                } else {
                    val enhanced = enhance(scaledPlate)
                    textRecognizer.process(InputImage.fromBitmap(enhanced, 0))
                        .addOnSuccessListener { visionText2 ->
                            val raw2 = visionText2.text.replace("\n", " ").trim()
                            android.util.Log.d("OCR_TEST", "Raw2: $raw2")
                            val plate2 = findPlate(visionText2.text)
                            val raw = if (raw2.isNotEmpty()) raw2 else raw1
                            publishResult(plate2, raw, dir, time, dbg)
                        }
                        .addOnFailureListener {
                            publishResult(null, raw1, dir, time, dbg)
                        }
                }
            }
            .addOnFailureListener {
                publishResult(null, "", dir, time, dbg)
            }
    }

    private fun publishResult(readPlate: String?, raw: String, dir: String, time: String, dbg: String) {
        if (readPlate != null) addVote(readPlate)
        val voted = voteBest()
        val recent = recentPlate()
        val plate = voted ?: readPlate ?: recent
        val src = when {
            voted != null -> "vote"
            readPlate != null -> "read"
            recent != null -> "live"
            else -> "none"
        }
        val nowMs = System.currentTimeMillis()
        val finalPlate = plate ?: if (raw.isNotEmpty()) "RAW: $raw" else "UNKNOWN"

        if (plate != null) {
            val key = "$plate|$dir"
            val lastTime = plateCooldownMap[key] ?: 0L
            if (nowMs - lastTime < COOLDOWN_MS) {
                return
            }
            plateCooldownMap[key] = nowMs

            if (dir == "ENTRY") {
                entryCount++
                occupiedCount = (occupiedCount + 1).coerceAtMost(totalCapacity)
            } else {
                exitCount++
                occupiedCount = (occupiedCount - 1).coerceAtLeast(0)
            }
            saveState()
            updateUI()

            val lastSent = sendCooldownMap[plate] ?: 0L
            if (nowMs - lastSent >= SEND_COOLDOWN_MS) {
                sendCooldownMap[plate] = nowMs
                sender.enqueue(plate)
            }
        }

        var logSuffix = ""
        if (plate != null) {
            if (dir == "ENTRY") {
                activeVehicles[plate] = nowMs
            } else if (dir == "EXIT") {
                val enteredAt = activeVehicles.remove(plate)
                if (enteredAt != null) {
                    val stayMinutes = ((nowMs - enteredAt) / 60_000L).coerceAtLeast(1)
                    logSuffix = " (${stayMinutes} min)"
                }
            }
        } else {
            logSuffix = " (not counted)"
        }

        val tag = if (DEBUG_UI) " [$dbg $src]" else ""
        logHistory.add(0, "[$time] $dir -> $finalPlate$logSuffix$tag")
        if (logHistory.size > 30) logHistory.removeAt(logHistory.lastIndex)
        tvLogs.text = logHistory.joinToString("\n")
    }

    private fun recentPlate(): String? {
        val p = lastGoodPlate ?: return null
        lastGoodPlate = null
        if (System.currentTimeMillis() - lastGoodMs > 5000L) return null
        return p
    }

    private fun liveRead(frame: Bitmap) {
        val now = System.currentTimeMillis()
        if (now - lastLiveMs < 800) return
        lastLiveMs = now
        val plate = detectPlate(frame) ?: return
        val up = minOf(3f, 1280f / maxOf(plate.width, plate.height))
        val big = Bitmap.createScaledBitmap(
            plate,
            (plate.width * up).toInt().coerceAtLeast(1),
            (plate.height * up).toInt().coerceAtLeast(1),
            true
        )
        if (DEBUG_UI) runOnUiThread { ivDebug.setImageBitmap(big) }
        textRecognizer.process(InputImage.fromBitmap(big, 0))
            .addOnSuccessListener { vt ->
                val p = findPlate(vt.text)
                android.util.Log.d("LIVE", "read=${vt.text.replace("\n", " ")} plate=$p")
                if (p != null) {
                    addVote(p)
                    lastGoodPlate = p
                    lastGoodMs = System.currentTimeMillis()
                }
                val best = voteBest()
                if (best != null && best != lastLiveText) {
                    lastLiveText = best
                    if (DEBUG_UI) {
                        val t = java.text.SimpleDateFormat("HH:mm:ss", java.util.Locale.US).format(java.util.Date())
                        logHistory.add(0, "[$t] LIVE -> $best")
                        if (logHistory.size > 30) logHistory.removeAt(logHistory.lastIndex)
                        tvLogs.text = logHistory.joinToString("\n")
                    }
                }
            }
    }

    private fun hamming(a: String, b: String): Int {
        if (a.length != b.length) return 99
        var d = 0
        for (i in a.indices) if (a[i] != b[i]) d++
        return d
    }

    @Synchronized
    private fun addVote(p: String) {
        votes.add(System.currentTimeMillis() to p)
    }

    @Synchronized
    private fun clearVotes() {
        votes.clear()
    }

    @Synchronized
    private fun voteBest(): String? {
        val now = System.currentTimeMillis()
        votes.removeAll { now - it.first > 4000 }
        var best: String? = null
        var bestKey = 0
        for (c in votes.map { it.second }.distinct()) {
            val near = votes.count { hamming(it.second, c) <= 1 }
            val exact = votes.count { it.second == c }
            val key = near * 100 + exact
            if (near >= 3 && key > bestKey) {
                bestKey = key
                best = c
            }
        }
        return best
    }

    private fun fromTokens(line: String): String? {
        val tokens = line.split(Regex("[^A-Z0-9]+")).filter { it.isNotEmpty() }
        var best: String? = null
        var bestChanged = 99
        for (i in 0..(tokens.size - 3)) {
            val a = tokens[i]
            val b = tokens[i + 1]
            val c = tokens[i + 2]
            if (a.length != 2 || b.length !in 1..3 || c.length !in 2..4) continue
            val s = a + b + c
            val p = a.map { toDigit[it] ?: it }.joinToString("") +
                    b.map { toLetter[it] ?: it }.joinToString("") +
                    c.map { toDigit[it] ?: it }.joinToString("")
            var changed = 0
            for (k in p.indices) if (p[k] != s[k]) changed++
            if (changed <= 2 && trRegex.matches(p) && changed < bestChanged) {
                best = p
                bestChanged = changed
            }
        }
        return best
    }

    private fun findPlate(text: String): String? {
        val lines = text.uppercase().split("\n")
        for (line in lines) {
            val t = fromTokens(line)
            if (t != null) return t
        }
        var best: String? = null
        var bestKey = Int.MAX_VALUE
        for (line in lines) {
            val base = line.filter { it.isLetterOrDigit() }
            for (skip in 0..2) {
                if (base.length - skip !in 6..9) continue
                val s = base.substring(skip)
                for (l in 1..3) {
                    val d = s.length - 2 - l
                    if (d !in 2..4) continue
                    val city = s.substring(0, 2)
                    val letters = s.substring(2, 2 + l)
                    val nums = s.substring(2 + l)
                    val p = city.map { toDigit[it] ?: it }.joinToString("") +
                            letters.map { toLetter[it] ?: it }.joinToString("") +
                            nums.map { toDigit[it] ?: it }.joinToString("")
                    var changed = 0
                    for (i in p.indices) if (p[i] != s[i]) changed++
                    if (changed <= 2 && trRegex.matches(p)) {
                        val key = changed * 10 + skip
                        if (key < bestKey) {
                            bestKey = key
                            best = p
                        }
                    }
                }
            }
        }
        return best
    }

    private fun enhance(src: Bitmap): Bitmap {
        val out = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val cm = ColorMatrix()
        cm.setSaturation(0f)
        val c = 1.8f
        val t = (-0.5f * c + 0.5f) * 255f
        cm.postConcat(
            ColorMatrix(
                floatArrayOf(
                    c, 0f, 0f, 0f, t,
                    0f, c, 0f, 0f, t,
                    0f, 0f, c, 0f, t,
                    0f, 0f, 0f, 1f, 0f
                )
            )
        )
        val paint = Paint()
        paint.colorFilter = ColorMatrixColorFilter(cm)
        canvas.drawBitmap(src, 0f, 0f, paint)
        return out
    }

    @Suppress("UNCHECKED_CAST")
    private fun detectPlate(src: Bitmap): Bitmap? {
        val env = ortEnv ?: return null
        val session = plateSession ?: return null
        var tensor: OnnxTensor? = null
        var out: OrtSession.Result? = null
        try {
            val size = 640
            val scale = minOf(size / src.width.toFloat(), size / src.height.toFloat())
            val nw = (src.width * scale).toInt().coerceAtLeast(1)
            val nh = (src.height * scale).toInt().coerceAtLeast(1)
            val padX = (size - nw) / 2
            val padY = (size - nh) / 2
            val resized = Bitmap.createScaledBitmap(src, nw, nh, true)
            val pixels = IntArray(nw * nh)
            resized.getPixels(pixels, 0, nw, 0, 0, nw, nh)
            val area = size * size
            val data = FloatArray(3 * area) { 114f / 255f }
            for (y in 0 until nh) {
                for (x in 0 until nw) {
                    val p = pixels[y * nw + x]
                    val idx = (y + padY) * size + (x + padX)
                    data[idx] = ((p shr 16) and 0xFF) / 255f
                    data[area + idx] = ((p shr 8) and 0xFF) / 255f
                    data[2 * area + idx] = (p and 0xFF) / 255f
                }
            }
            tensor = OnnxTensor.createTensor(
                env, FloatBuffer.wrap(data), longArrayOf(1, 3, size.toLong(), size.toLong())
            )
            out = session.run(mapOf(session.inputNames.first() to tensor))
            val arr = (out[0].value as Array<Array<FloatArray>>)[0]
            android.util.Log.d("PLATE", "maxConf=${arr[4].maxOrNull()} src=${src.width}x${src.height}")
            var best = -1
            var bestConf = 0.4f
            for (i in arr[4].indices) {
                if (arr[4][i] > bestConf) {
                    bestConf = arr[4][i]
                    best = i
                }
            }
            if (best < 0) return null
            val bw = arr[2][best]
            val bh = arr[3][best]
            val padW = bw * 0.1f
            val padH = bh * 0.2f
            val x1 = ((arr[0][best] - bw / 2 - padW - padX) / scale).toInt().coerceIn(0, src.width - 1)
            val y1 = ((arr[1][best] - bh / 2 - padH - padY) / scale).toInt().coerceIn(0, src.height - 1)
            val x2 = ((arr[0][best] + bw / 2 + padW - padX) / scale).toInt().coerceIn(x1 + 1, src.width)
            val y2 = ((arr[1][best] + bh / 2 + padH - padY) / scale).toInt().coerceIn(y1 + 1, src.height)
            return Bitmap.createBitmap(src, x1, y1, x2 - x1, y2 - y1)
        } catch (e: Exception) {
            android.util.Log.e("PLATE", "detect failed", e)
            return null
        } finally {
            tensor?.close()
            out?.close()
        }
    }

    private fun rotateBitmap(source: Bitmap, angle: Float): Bitmap {
        if (angle == 0f) return source
        val matrix = Matrix()
        matrix.postRotate(angle)
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
    }

    private fun saveState() {
        val prefs = getSharedPreferences("SmartParkingPrefs", Context.MODE_PRIVATE)
        prefs.edit()
            .putInt("totalCapacity", totalCapacity)
            .putInt("occupiedCount", occupiedCount)
            .apply()
    }

    private fun loadState() {
        val prefs = getSharedPreferences("SmartParkingPrefs", Context.MODE_PRIVATE)
        totalCapacity = prefs.getInt("totalCapacity", 100)
        occupiedCount = prefs.getInt("occupiedCount", 0)
        etCapacity.setText(totalCapacity.toString())
    }

    private fun updateUI() {
        val available = (totalCapacity - occupiedCount).coerceAtLeast(0)
        tvAvailable.text = "$available / $totalCapacity"
        tvEntryExit.text = "IN: $entryCount  |  OUT: $exitCount"
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putBoolean("monitoring", isMonitoring)
        outState.putInt("entry", entryCount)
        outState.putInt("exit", exitCount)
        outState.putBoolean("reverse", reverseDirection)
        outState.putInt("line", seekLine.progress)
        outState.putStringArrayList("logs", ArrayList(logHistory))
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        textRecognizer.close()
        plateSession?.close()
        ortSession?.close()
        ortEnv?.close()
    }
}
