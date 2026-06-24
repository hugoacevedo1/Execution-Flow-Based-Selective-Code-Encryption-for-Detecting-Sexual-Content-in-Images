package com.example.tfg

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.view.View
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.cardview.widget.CardView
import androidx.core.content.ContextCompat
import kotlinx.coroutines.*


class MainActivity : AppCompatActivity() {

    // Vistas
    private lateinit var imgPreview   : ImageView
    private lateinit var btnGallery   : Button
    private lateinit var btnCamera    : Button
    private lateinit var btnAnalyze   : Button
    private lateinit var tvResult     : TextView
    private lateinit var tvDetail     : TextView
    private lateinit var progressBar  : ProgressBar
    private lateinit var cardResult   : CardView
    private lateinit var tvResultLabel: TextView

    // Modelo y estado
    private var classifier   : ContentClassifier? = null
    private var currentBitmap: Bitmap? = null
    private val scope = CoroutineScope(Dispatchers.Main + SupervisorJob())

    // Launcher galeria
    private val galleryLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK) {
            result.data?.data?.let { loadImageFromUri(it) }
        }

    }

    // Launcher camara
    private val cameraLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK) {
            (result.data?.extras?.get("data") as? Bitmap)?.let { setCurrentImage(it) }
        }
    }

    
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        bindViews()
        setupListeners()
        initClassifier()
    }

    override fun onDestroy() {
        super.onDestroy()
        scope.cancel()
        classifier?.close()
    }

    //vistas
    private fun bindViews() {
        imgPreview    = findViewById(R.id.imgPreview)
        btnGallery    = findViewById(R.id.btnGallery)
        btnCamera     = findViewById(R.id.btnCamera)
        btnAnalyze    = findViewById(R.id.btnAnalyze)
        tvResult      = findViewById(R.id.tvResult)
        tvDetail      = findViewById(R.id.tvDetail)
        progressBar   = findViewById(R.id.progressBar)
        cardResult    = findViewById(R.id.cardResult)
        tvResultLabel = findViewById(R.id.tvResultLabel)

        btnAnalyze.isEnabled  = false
        cardResult.visibility = View.GONE
    }

    private fun setupListeners() {
        btnGallery.setOnClickListener { openGallery() }
        btnCamera.setOnClickListener  { openCamera()  }
        btnAnalyze.setOnClickListener { analyzeImage() }
    }

    //Clasificador
    private fun initClassifier() {
        scope.launch {
            withContext(Dispatchers.IO) {
                classifier = ContentClassifier(this@MainActivity)
            }
        }
    }

    // Galeria / Camara 
    private fun openGallery() {
        val intent = Intent(Intent.ACTION_PICK,
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI).apply {
            type = "image/*"
        }
        galleryLauncher.launch(intent)
    }

    private fun openCamera() {
        cameraLauncher.launch(Intent(MediaStore.ACTION_IMAGE_CAPTURE))
    }

    private fun loadImageFromUri(uri: Uri) {
        try {
            val stream = contentResolver.openInputStream(uri)
            val bitmap = BitmapFactory.decodeStream(stream)
            stream?.close()
            bitmap?.let { setCurrentImage(it) }
        } catch (e: Exception) {
            showError("Error al cargar la imagen: ${e.message}")
        }
    }

    private fun setCurrentImage(bitmap: Bitmap) {
        currentBitmap = bitmap
        imgPreview.setImageBitmap(bitmap)
        imgPreview.visibility = View.VISIBLE
        btnAnalyze.isEnabled  = true
        cardResult.visibility = View.GONE
    }

    // Analisis

    private fun analyzeImage() {
        val bitmap = currentBitmap ?: return

        progressBar.visibility = View.VISIBLE
        btnAnalyze.isEnabled   = false
        cardResult.visibility  = View.GONE

        scope.launch {
            try {
                val results = withContext(Dispatchers.IO) {
                    classifier?.classify(bitmap)
                } ?: run {
                    showError("El modelo no esta listo, espera un momento.")
                    return@launch
                }
                showResults(results)
            } catch (e: Exception) {
                android.util.Log.e("CLASSIFY_ERROR", "Error completo", e)
                showError("Error en el analisis: ${e.message}")

            } finally {
                progressBar.visibility = View.GONE
                btnAnalyze.isEnabled   = true
            }
        }
    }

    //Resultados
    private fun showResults(results: Map<String, Float>) {
        val explicit = ContentClassifier.isExplicit(results)

        cardResult.visibility = View.VISIBLE

        if (explicit) {
            cardResult.setCardBackgroundColor(
                ContextCompat.getColor(this, android.R.color.holo_red_light))
            tvResultLabel.text = "CONTENIDO EXPLICITO"
            tvResult.text      = "Esta imagen contiene contenido para adultos."
        } else {
            cardResult.setCardBackgroundColor(
                ContextCompat.getColor(this, android.R.color.holo_green_light))
            tvResultLabel.text = "CONTENIDO SEGURO"
            tvResult.text      = "No se ha detectado contenido explicito."
        }

        //probabilidades ordenadas de mayor a menor
        tvDetail.text = buildString {
            appendLine("Probabilidades por clase:\n")
            results.entries.sortedByDescending { it.value }.forEach { (cls, prob) ->
                val pct    = (prob * 100).toInt()
                val filled = (pct / 5).coerceIn(0, 20)
                val bar    = "[" + "#".repeat(filled) + ".".repeat(20 - filled) + "]"
                val marker = if (prob >= ContentClassifier.THRESHOLD) "  <<" else ""
                appendLine("  ${cls.padEnd(8)} $bar $pct%$marker")
            }
        }
    }

    private fun showError(msg: String) {
        progressBar.visibility = View.GONE
        btnAnalyze.isEnabled   = currentBitmap != null
        Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
    }
}