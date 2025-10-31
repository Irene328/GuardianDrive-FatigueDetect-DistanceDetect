package com.example.guardiandrive

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Rect
import android.graphics.RectF
import android.os.*
import android.util.Log
import android.widget.SeekBar
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.example.guardiandrive.databinding.ActivityDistanceBinding
import com.example.myapplication.* // ✅ 引用 myapplication 模組
import java.util.concurrent.Executors
import kotlin.math.max
import android.content.Intent

@OptIn(ExperimentalGetImage::class)
class DistanceActivity : AppCompatActivity() {

    private lateinit var binding: ActivityDistanceBinding
    private var carDetector: CarDetector? = null
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private var screenW = 0
    private var screenH = 0
    private val smoother = DistanceSmoother(5)

    private val prefs by lazy { getSharedPreferences("cfg", Context.MODE_PRIVATE) }
    private var thresholdM = 20
    private var testMode = false
    private var mockDistanceM = 30
    private var lastDistanceM: Double? = null

    private lateinit var vibrator: Vibrator
    private var alarmOn = false
    private var lastBelowTs = 0L
    private var lastAboveTs = 0L
    private val debounceOnMs = 500L
    private val debounceOffMs = 1000L
    private var appStartTs = 0L
    private val warmUpMs = 1500L
    private var hasAnyDetection = false

    companion object {
        private const val REQUEST_CODE_CAMERA = 10
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityDistanceBinding.inflate(layoutInflater)
        setContentView(binding.root)

        supportActionBar?.apply {
            title = "前車距離監測"
            setDisplayHomeAsUpEnabled(true)
        }

        appStartTs = System.currentTimeMillis()
        vibrator = getSystemService(Context.VIBRATOR_SERVICE) as Vibrator

        // ✅ 指定使用 myapplication 模組裡的音效檔
        AlarmSoundManager.init(this, com.example.myapplication.R.raw.alarm_beep)
        AlarmSoundManager.setLooping(true)

        // 初始化畫面
        binding.previewView.implementationMode =
            androidx.camera.view.PreviewView.ImplementationMode.COMPATIBLE
        binding.previewView.scaleType =
            androidx.camera.view.PreviewView.ScaleType.FILL_CENTER
        binding.previewView.post {
            screenW = binding.previewView.width
            screenH = binding.previewView.height
        }

        // 載入模型
        try {
            assets.openFd("efficientdet_lite2.tflite").use { fd ->
                Log.d("MODEL", "tflite length = ${fd.length} bytes")
            }
            carDetector = CarDetector(this)
        } catch (e: Exception) {
            Log.e("MODEL", "CarDetector init FAILED", e)
            binding.txtDistance.text = "Model load failed"
        }

        // 檢查相機權限
        if (allPermissionsGranted()) startCamera()
        else ActivityCompat.requestPermissions(
            this,
            arrayOf(Manifest.permission.CAMERA),
            REQUEST_CODE_CAMERA
        )

        // SeekBar 與 UI 控制
        setupThresholdControls()
        setupMockControls()

        // ✅ 使用 switchTest 來返回主畫面
        binding.switchTest.setOnCheckedChangeListener { _, isChecked ->
            if (isChecked) {
                val intent = Intent(this, MainActivity::class.java)
                intent.addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                startActivity(intent)
                finish() // 結束 DistanceActivity
            }
        }
    }

    private fun allPermissionsGranted(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(binding.previewView.surfaceProvider)
            }

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build().also {
                    it.setAnalyzer(cameraExecutor, this::processImageProxy)
                }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
            } catch (e: Exception) {
                Log.e("Camera", "bind error", e)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun mapNormalizedBoxToView(norm: RectF, srcRotatedW: Int, srcRotatedH: Int, viewW: Int, viewH: Int): Rect {
        val scale = max(viewW / srcRotatedW.toFloat(), viewH / srcRotatedH.toFloat())
        val drawnW = srcRotatedW * scale
        val drawnH = srcRotatedH * scale
        val dx = (viewW - drawnW) / 2f
        val dy = (viewH - drawnH) / 2f
        val l = dx + norm.left * drawnW
        val t = dy + norm.top * drawnH
        val r = dx + norm.right * drawnW
        val b = dy + norm.bottom * drawnH
        return Rect(l.toInt(), t.toInt(), r.toInt(), b.toInt())
    }

    private fun processImageProxy(imageProxy: ImageProxy) {
        val rotation = imageProxy.imageInfo.rotationDegrees
        val detector = carDetector

        if (detector == null) {
            runOnUiThread { showNoVehicle("Model not ready") }
            imageProxy.close()
            return
        }

        val vehicles: List<CarResult> = try {
            detector.detect(imageProxy)
        } catch (e: Exception) {
            Log.e("Detector", "detect failed", e)
            emptyList()
        }

        if (screenW == 0 || screenH == 0) {
            runOnUiThread { showNoVehicle("Estimating...") }
            imageProxy.close()
            return
        }

        val crop = imageProxy.cropRect
        val srcRotW = if (rotation % 180 == 0) crop.width() else crop.height()
        val srcRotH = if (rotation % 180 == 0) crop.height() else crop.width()

        val boxesInView = vehicles.map { car ->
            val vr = mapNormalizedBoxToView(car.box, srcRotW, srcRotH, binding.previewView.width, binding.previewView.height)
            car to vr
        }

        val roi = FrontCarHeuristics.frontRoi(screenW, screenH)
        val candidates = boxesInView.filter { FrontCarHeuristics.rectIoU(it.second, roi) > 0.2f }.map { it.second }
        val front = FrontCarHeuristics.pickFrontCar(candidates, screenW, screenH)

        runOnUiThread {
            if (front != null) {
                hasAnyDetection = true
                val px = front.width()
                val distance = if (testMode) mockDistanceM.toDouble()
                else DistanceEstimator.estimateDistance(px, 1.8f, 920f)
                lastDistanceM = distance
                val smooth = smoother.push(distance)
                binding.overlayView.update(roi, front)
                binding.overlayView.setDistance(smooth.toFloat(), 12f)
                updateDistanceAndAlert(smooth)
            } else {
                binding.overlayView.update(roi, null)
                binding.overlayView.setDistance(null, 12f)
                lastDistanceM = null
                showNoVehicle()
            }
        }

        imageProxy.close()
    }

    private fun currentDistanceM(): Double? =
        if (testMode) mockDistanceM.toDouble() else lastDistanceM

    private fun updateDistanceAndAlert(distanceM: Double) {
        val now = System.currentTimeMillis()
        binding.txtDistance.text = "距離：${"%.1f".format(distanceM)} m"

        if (now - appStartTs < warmUpMs || !hasAnyDetection) {
            stopAlarmCompletely()
            binding.txtAlert.visibility = android.view.View.GONE
            return
        }

        val tooClose = distanceM < thresholdM
        binding.txtAlert.visibility = if (tooClose) android.view.View.VISIBLE else android.view.View.GONE
        if (tooClose && !alarmOn) triggerHaptics()

        if (tooClose) {
            if (lastBelowTs == 0L) lastBelowTs = now
            lastAboveTs = 0L
            if (!alarmOn && now - lastBelowTs >= debounceOnMs) {
                alarmOn = true
                AlarmSoundManager.play(this)
            }
        } else {
            if (lastAboveTs == 0L) lastAboveTs = now
            lastBelowTs = 0L
            if (alarmOn && now - lastAboveTs >= debounceOffMs) stopAlarmCompletely()
        }
    }

    private fun showNoVehicle(extra: String? = null) {
        binding.txtDistance.text = if (extra == null) "距離：-- m" else "距離：-- m ($extra)"
        binding.txtAlert.visibility = android.view.View.GONE
        stopAlarmCompletely()
    }

    private fun stopAlarmCompletely() {
        alarmOn = false
        lastBelowTs = 0L
        lastAboveTs = 0L
        AlarmSoundManager.stop()
    }

    private fun triggerHaptics() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O)
            vibrator.vibrate(VibrationEffect.createOneShot(180, VibrationEffect.DEFAULT_AMPLITUDE))
        else @Suppress("DEPRECATION") vibrator.vibrate(180)
    }

    private fun setupThresholdControls() {
        binding.seekThreshold.progress = thresholdM
        binding.seekThreshold.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                thresholdM = progress.coerceAtLeast(1)
                binding.txtThreshold.text = "警報門檻：$thresholdM m"
                prefs.edit().putInt("threshold_m", thresholdM).apply()
            }
            override fun onStartTrackingTouch(p0: SeekBar?) {}
            override fun onStopTrackingTouch(p0: SeekBar?) {}
        })
    }

    private fun setupMockControls() {
        binding.seekMock.progress = mockDistanceM
        binding.seekMock.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                mockDistanceM = progress.coerceAtLeast(1)
                binding.txtMock.text = "模擬距離：$mockDistanceM m"
                prefs.edit().putInt("mock_m", mockDistanceM).apply()
                if (testMode) updateDistanceAndAlert(mockDistanceM.toDouble())
            }
            override fun onStartTrackingTouch(p0: SeekBar?) {}
            override fun onStopTrackingTouch(p0: SeekBar?) {}
        })
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE_CAMERA && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        stopAlarmCompletely()
        AlarmSoundManager.release()
        cameraExecutor.shutdown()
    }

    override fun onSupportNavigateUp(): Boolean {
        finish()
        return true
    }
}
