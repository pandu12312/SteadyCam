package com.example.rockscan

import android.Manifest
import android.content.ContentValues
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.SurfaceTexture
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.media.MediaRecorder
import android.opengl.*
import android.os.*
import android.provider.MediaStore
import android.view.*
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.*

object Stab {
    @Volatile var d = ident()
    @Volatile var roll = 0f
    @Volatile var enabled = true
    @Volatile var horizon = true
    @Volatile var flip = false
    @Volatile var tau = 0.5
    @Volatile var zoom = 1.15f
    private var last = 0L
    private var cur = ident()
    private var fx = 0.0
    private var fy = 1.0

    fun ident() = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    private fun mul(a: DoubleArray, b: DoubleArray): DoubleArray {
        val r = DoubleArray(9)
        for (i in 0..2) for (j in 0..2)
            r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j]
        return r
    }

    private fun expR(x: Double, y: Double, z: Double): DoubleArray {
        val th = sqrt(x * x + y * y + z * z)
        val a = if (th < 1e-9) 1.0 else sin(th) / th
        val b = if (th < 1e-9) 0.5 else (1 - cos(th)) / (th * th)
        return doubleArrayOf(
            1 - b * (y * y + z * z), -a * z + b * x * y, a * y + b * x * z,
            a * z + b * x * y, 1 - b * (x * x + z * z), -a * x + b * y * z,
            -a * y + b * x * z, a * x + b * y * z, 1 - b * (x * x + y * y)
        )
    }

    private fun logR(m: DoubleArray): DoubleArray {
        val c = ((m[0] + m[4] + m[8] - 1) / 2).coerceIn(-1.0, 1.0)
        val th = acos(c)
        val s = if (th < 1e-6) 0.5 else th / (2 * sin(th))
        return doubleArrayOf((m[7] - m[5]) * s, (m[2] - m[6]) * s, (m[3] - m[1]) * s)
    }

    fun onGyro(w: FloatArray, ts: Long) {
        if (last == 0L) { last = ts; return }
        val dt = min((ts - last) / 1e9, 0.05)
        last = ts
        if (!enabled) { cur = ident(); d = cur; return }
        var m = mul(expR(-w[0] * dt, -w[1] * dt, -w[2] * dt), cur)
        val v = logR(m)
        val k = exp(-dt / tau)
        m = expR(v[0] * k, v[1] * k, v[2] * k)
        cur = m
        d = m
    }

    fun onAccel(ax: Float, ay: Float) {
        val m = hypot(ax, ay)
        if (m > 3f) { fx += (ax / m - fx) * 0.05; fy += (ay / m - fy) * 0.05 }
        roll = atan2(fx, fy).toFloat().coerceIn(-2.79f, 2.79f)
    }
}

class GlPipe(private val outSurface: Surface, private val vw: Int, private val vh: Int) {
    private val th = HandlerThread("gl").apply { start() }
    private val h = Handler(th.looper)
    private var dpy: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var ctx: EGLContext = EGL14.EGL_NO_CONTEXT
    private var cfg: EGLConfig? = null
    private var winSurf: EGLSurface = EGL14.EGL_NO_SURFACE
    private var recSurf: EGLSurface = EGL14.EGL_NO_SURFACE
    private var recW = 720
    private var recH = 1280
    private var prog = 0
    private var tex = 0
    private lateinit var st: SurfaceTexture
    private val tm = FloatArray(16)
    @Volatile var rot = 90
    @Volatile var aspect = 16f / 9f
    private val quad = ByteBuffer.allocateDirect(32).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
        put(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)); position(0)
    }
    private val loc = IntArray(8)

    private val VS = "attribute vec2 aPos; varying vec2 vPos; void main(){ vPos=aPos; gl_Position=vec4(aPos,0.0,1.0); }"
    private val FS = """
        #extension GL_OES_EGL_image_external : require
        precision highp float;
        varying vec2 vPos;
        uniform samplerExternalOES uS;
        uniform mat3 uD;
        uniform mat2 uRot;
        uniform mat4 uTM;
        uniform float uRoll;
        uniform float uZoom;
        uniform float uAsp;
        void main() {
          float th = 0.5;
          float tv = th * uAsp;
          vec3 v = vec3(vPos.x * th / uZoom, vPos.y * tv / uZoom, -1.0);
          float c = cos(uRoll); float s = sin(uRoll);
          v = vec3(c * v.x - s * v.y, s * v.x + c * v.y, -1.0);
          vec3 d = uD * v;
          if (d.z > -0.02) { gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0); return; }
          vec2 p = vec2(d.x / (-d.z) / th, d.y / (-d.z) / tv);
          if (abs(p.x) > 1.0 || abs(p.y) > 1.0) { gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0); return; }
          vec2 b = uRot * p;
          vec2 tc = (uTM * vec4(b * 0.5 + 0.5, 0.0, 1.0)).xy;
          gl_FragColor = texture2D(uS, tc);
        }
    """.trimIndent()

    fun start(onReady: (SurfaceTexture) -> Unit) { h.post { init(); onReady(st) } }

    private fun sh(type: Int, src: String): Int {
        val s = GLES20.glCreateShader(type)
        GLES20.glShaderSource(s, src); GLES20.glCompileShader(s)
        return s
    }

    private fun init() {
        dpy = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        val v = IntArray(2)
        EGL14.eglInitialize(dpy, v, 0, v, 1)
        val a = intArrayOf(
            EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8,
            EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT, 0x3142, 1, EGL14.EGL_NONE
        )
        val cs = arrayOfNulls<EGLConfig>(1)
        val n = IntArray(1)
        EGL14.eglChooseConfig(dpy, a, 0, cs, 0, 1, n, 0)
        cfg = cs[0]
        ctx = EGL14.eglCreateContext(dpy, cfg, EGL14.EGL_NO_CONTEXT,
            intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE), 0)
        winSurf = EGL14.eglCreateWindowSurface(dpy, cfg, outSurface, intArrayOf(EGL14.EGL_NONE), 0)
        EGL14.eglMakeCurrent(dpy, winSurf, winSurf, ctx)
        prog = GLES20.glCreateProgram()
        GLES20.glAttachShader(prog, sh(GLES20.GL_VERTEX_SHADER, VS))
        GLES20.glAttachShader(prog, sh(GLES20.GL_FRAGMENT_SHADER, FS))
        GLES20.glBindAttribLocation(prog, 0, "aPos")
        GLES20.glLinkProgram(prog)
        val names = arrayOf("uS", "uD", "uRot", "uTM", "uRoll", "uZoom", "uAsp")
        for (i in names.indices) loc[i] = GLES20.glGetUniformLocation(prog, names[i])
        val t = IntArray(1)
        GLES20.glGenTextures(1, t, 0)
        tex = t[0]
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, tex)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        st = SurfaceTexture(tex)
        st.setOnFrameAvailableListener({ draw() }, h)
    }

    private fun draw() {
        if (winSurf == EGL14.EGL_NO_SURFACE) return
        EGL14.eglMakeCurrent(dpy, winSurf, winSurf, ctx)
        try { st.updateTexImage() } catch (e: Exception) { return }
        st.getTransformMatrix(tm)
        render(vw, vh, true)
        EGL14.eglSwapBuffers(dpy, winSurf)
        if (recSurf != EGL14.EGL_NO_SURFACE) {
            EGL14.eglMakeCurrent(dpy, recSurf, recSurf, ctx)
            render(recW, recH, false)
            EGLExt.eglPresentationTimeANDROID(dpy, recSurf, st.timestamp)
            EGL14.eglSwapBuffers(dpy, recSurf)
        }
    }

    private fun render(w: Int, hh: Int, letterbox: Boolean) {
        val asp = aspect
        GLES20.glViewport(0, 0, w, hh)
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
        if (letterbox) {
            val rh = min(hh, (w * asp).toInt())
            val rw = (rh / asp).toInt()
            GLES20.glViewport((w - rw) / 2, (hh - rh) / 2, rw, rh)
        }
        GLES20.glUseProgram(prog)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, tex)
        GLES20.glUniform1i(loc[0], 0)
        val d = Stab.d
        val m = FloatArray(9) { i ->
            if (Stab.flip) d[i].toFloat() else d[(i % 3) * 3 + i / 3].toFloat()
        }
        GLES20.glUniformMatrix3fv(loc[1], 1, false, m, 0)
        val r = Math.toRadians(rot.toDouble()).toFloat()
        GLES20.glUniformMatrix2fv(loc[2], 1, false, floatArrayOf(cos(r), sin(r), -sin(r), cos(r)), 0)
        GLES20.glUniformMatrix4fv(loc[3], 1, false, tm, 0)
        val roll = if (Stab.horizon) Stab.roll * (if (Stab.flip) -1f else 1f) else 0f
        val a = abs(roll)
        val sc = (cos(a) + asp * sin(a)).coerceAtMost(2.2f)
        GLES20.glUniform1f(loc[4], roll)
        GLES20.glUniform1f(loc[5], Stab.zoom * sc)
        GLES20.glUniform1f(loc[6], asp)
        GLES20.glEnableVertexAttribArray(0)
        GLES20.glVertexAttribPointer(0, 2, GLES20.GL_FLOAT, false, 0, quad)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
    }

    fun startRec(s: Surface, w: Int, hh: Int) {
        h.post {
            recW = w; recH = hh
            recSurf = EGL14.eglCreateWindowSurface(dpy, cfg, s, intArrayOf(EGL14.EGL_NONE), 0)
        }
    }

    fun stopRec(done: () -> Unit) {
        h.post {
            if (recSurf != EGL14.EGL_NO_SURFACE) {
                EGL14.eglDestroySurface(dpy, recSurf); recSurf = EGL14.EGL_NO_SURFACE
            }
            done()
        }
    }

    fun release() {
        h.post {
            try {
                EGL14.eglMakeCurrent(dpy, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                if (recSurf != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(dpy, recSurf)
                EGL14.eglDestroySurface(dpy, winSurf); winSurf = EGL14.EGL_NO_SURFACE
                EGL14.eglDestroyContext(dpy, ctx)
                st.release()
            } catch (e: Exception) { }
            th.quitSafely()
        }
    }
}

class MainActivity : AppCompatActivity(), SensorEventListener {
    private var pipe: GlPipe? = null
    private var st: SurfaceTexture? = null
    private var provider: ProcessCameraProvider? = null
    private var permsOk = false
    private var started = false
    private var rec: MediaRecorder? = null
    private var pfd: ParcelFileDescriptor? = null
    private lateinit var sm: SensorManager
    private val sth = HandlerThread("sens").apply { start() }
    private lateinit var recBtn: Button

    private fun tbtn(label: String, on: Boolean, cb: (Boolean) -> Unit): Button {
        var s = on
        val bt = Button(this)
        bt.textSize = 11f
        bt.isAllCaps = false
        fun upd() { bt.text = label + (if (s) " ON" else " OFF") }
        bt.setOnClickListener { s = !s; upd(); cb(s) }
        upd()
        return bt
    }

    private fun bar(label: String, max: Int, start: Int, cb: (Int, TextView) -> Unit): View {
        val box = LinearLayout(this)
        box.orientation = LinearLayout.VERTICAL
        val tv = TextView(this)
        tv.setTextColor(0xFFFFFFFF.toInt())
        val sb = SeekBar(this)
        sb.max = max
        sb.progress = start
        sb.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(s: SeekBar?, p: Int, u: Boolean) { cb(p, tv) }
            override fun onStartTrackingTouch(s: SeekBar?) {}
            override fun onStopTrackingTouch(s: SeekBar?) {}
        })
        cb(start, tv)
        box.addView(tv); box.addView(sb)
        return box
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        sm = getSystemService(Context.SENSOR_SERVICE) as SensorManager

        val root = FrameLayout(this)
        val sv = SurfaceView(this)
        root.addView(sv, FrameLayout.LayoutParams(-1, -1))

        val panel = LinearLayout(this)
        panel.orientation = LinearLayout.VERTICAL
        panel.setBackgroundColor(0x99000000.toInt())
        panel.setPadding(24, 16, 24, 16)

        recBtn = Button(this)
        recBtn.text = "REC"
        recBtn.setOnClickListener { toggleRec() }
        panel.addView(recBtn)

        val row = LinearLayout(this)
        val lp = LinearLayout.LayoutParams(0, -2, 1f)
        row.addView(tbtn("STAB", true) { Stab.enabled = it }, lp)
        row.addView(tbtn("HORIZON", true) { Stab.horizon = it }, lp)
        row.addView(tbtn("FLIP", false) { Stab.flip = it }, lp)
        val rotBtn = Button(this)
        rotBtn.text = "ROT"
        rotBtn.textSize = 11f
        rotBtn.setOnClickListener { pipe?.let { p -> p.rot = (p.rot + 90) % 360 } }
        row.addView(rotBtn, lp)
        panel.addView(row)

        panel.addView(bar("", 100, 30) { p, tv ->
            Stab.tau = 0.05 + p / 100.0 * 1.45
            tv.text = "Kehalusan: " + String.format("%.2f", Stab.tau) + " dtk"
        })
        panel.addView(bar("", 50, 15) { p, tv ->
            Stab.zoom = 1f + p / 100f
            tv.text = "Crop/zoom: " + String.format("%.2f", Stab.zoom) + "x"
        })
        root.addView(panel, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM))
        setContentView(root)

        sv.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {}
            override fun surfaceChanged(holder: SurfaceHolder, f: Int, w: Int, hh: Int) {
                if (pipe == null) {
                    val p = GlPipe(holder.surface, w, hh)
                    pipe = p
                    p.start { t -> runOnUiThread { st = t; tryStart() } }
                }
            }
            override fun surfaceDestroyed(holder: SurfaceHolder) {
                try { provider?.unbindAll() } catch (e: Exception) { }
                pipe?.release(); pipe = null; st = null; started = false
            }
        })

        val ask = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { r ->
            permsOk = r.values.all { it }
            tryStart()
        }
        val need = arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO).filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (need.isEmpty()) permsOk = true else ask.launch(need.toTypedArray())
    }

    private fun tryStart() {
        val t = st ?: return
        val p = pipe ?: return
        if (!permsOk || started) return
        started = true
        val ex = ContextCompat.getMainExecutor(this)
        val f = ProcessCameraProvider.getInstance(this)
        f.addListener({
            val cp = f.get()
            provider = cp
            val prev = Preview.Builder().setTargetAspectRatio(AspectRatio.RATIO_16_9).build()
            prev.setSurfaceProvider(ex, Preview.SurfaceProvider { req ->
                val r = req.resolution
                t.setDefaultBufferSize(r.width, r.height)
                p.aspect = max(r.width, r.height).toFloat() / min(r.width, r.height)
                val s = Surface(t)
                req.provideSurface(s, ex) { s.release() }
                req.setTransformationInfoListener(ex) { info -> p.rot = info.rotationDegrees }
            })
            cp.unbindAll()
            cp.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, prev)
        }, ex)
    }

    private fun toggleRec() {
        if (rec == null) startRec() else stopRec()
    }

    private fun startRec() {
        val p = pipe ?: return
        try {
            val ts = System.currentTimeMillis()
            val mr = MediaRecorder()
            mr.setAudioSource(MediaRecorder.AudioSource.MIC)
            mr.setVideoSource(MediaRecorder.VideoSource.SURFACE)
            mr.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
            if (Build.VERSION.SDK_INT >= 29) {
                val cv = ContentValues()
                cv.put(MediaStore.Video.Media.DISPLAY_NAME, "SteadyCam_$ts.mp4")
                cv.put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                cv.put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/SteadyCam")
                val uri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, cv)!!
                pfd = contentResolver.openFileDescriptor(uri, "w")
                mr.setOutputFile(pfd!!.fileDescriptor)
            } else {
                val dir = getExternalFilesDir(Environment.DIRECTORY_MOVIES)
                mr.setOutputFile(File(dir, "SteadyCam_$ts.mp4").absolutePath)
            }
            mr.setVideoEncoder(MediaRecorder.VideoEncoder.H264)
            mr.setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
            mr.setVideoSize(720, 1280)
            mr.setVideoFrameRate(30)
            mr.setVideoEncodingBitRate(8_000_000)
            mr.setAudioEncodingBitRate(128000)
            mr.setAudioSamplingRate(44100)
            mr.prepare()
            p.startRec(mr.surface, 720, 1280)
            mr.start()
            rec = mr
            recBtn.text = "STOP"
        } catch (e: Exception) {
            Toast.makeText(this, "Gagal rekam: " + e.message, Toast.LENGTH_LONG).show()
        }
    }

    private fun stopRec() {
        val mr = rec ?: return
        rec = null
        recBtn.text = "REC"
        pipe?.stopRec {
            runOnUiThread {
                try { mr.stop() } catch (e: Exception) { }
                mr.release()
                try { pfd?.close() } catch (e: Exception) { }
                Toast.makeText(this, "Video tersimpan di Movies/SteadyCam", Toast.LENGTH_LONG).show()
            }
        }
    }

    override fun onResume() {
        super.onResume()
        val hd = Handler(sth.looper)
        val gyro = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
        val acc = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        if (gyro != null) sm.registerListener(this, gyro, SensorManager.SENSOR_DELAY_FASTEST, hd)
        if (acc != null) sm.registerListener(this, acc, SensorManager.SENSOR_DELAY_GAME, hd)
        Toast.makeText(this, if (gyro != null) "Gyroscope: ADA" else "Gyroscope: TIDAK ADA (hanya Horizon lock)", Toast.LENGTH_LONG).show()
    }

    override fun onPause() {
        super.onPause()
        sm.unregisterListener(this)
        if (rec != null) stopRec()
    }

    override fun onSensorChanged(e: SensorEvent) {
        if (e.sensor.type == Sensor.TYPE_GYROSCOPE) Stab.onGyro(e.values, e.timestamp)
        else if (e.sensor.type == Sensor.TYPE_ACCELEROMETER) Stab.onAccel(e.values[0], e.values[1])
    }

    override fun onAccuracyChanged(s: Sensor?, a: Int) {}
}
