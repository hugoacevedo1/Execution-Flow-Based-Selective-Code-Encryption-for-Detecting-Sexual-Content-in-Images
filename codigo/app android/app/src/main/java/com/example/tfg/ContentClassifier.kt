package com.example.tfg

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class ContentClassifier(private val context: Context) {

    companion object {
        // Ficheros de los modelos
        const val BACKBONE_FILE    = "backbone.tflite"
        const val CLASSIFIER_FILE  = "clasificador.enc"

        // Dimensiones de entrada del backbone (EfficientNet-Lite3)
        const val IMG_WIDTH   = 280
        const val IMG_HEIGHT  = 280

        // Tamaño del vector de caracteristicas que sale del backbone, numero de clases y threshold a 0.5
        const val FEATURE_SIZE = 1280

        const val NUM_CLASSES = 4
        const val THRESHOLD   = 0.5f

        val CLASS_NAMES = listOf("naked", "normal", "porn", "sexual")

       //mira si una clase supera el umbral para ser explicita
        fun isExplicit(results: Map<String, Float>): Boolean =
            (results["naked"]  ?: 0f) >= THRESHOLD ||
                    (results["porn"]   ?: 0f) >= THRESHOLD ||
                    (results["sexual"] ?: 0f) >= THRESHOLD
    }

    // Solo el backbone se mantiene en memoria, es publico
    private val backboneInterpreter: Interpreter
    private val options: Interpreter.Options

    init {
        options = Interpreter.Options().apply {
            numThreads = 4
            useNNAPI = true   // aceleracion hardware Android
        }

        // Cargar backbone directamente desde assets (no esta cifrado)
        backboneInterpreter = Interpreter(loadModelFile(context, BACKBONE_FILE), options)
    }

    //carga fichero sin cifrar
    private fun loadModelFile(context: Context, filename: String): MappedByteBuffer {
        val fd = context.assets.openFd(filename)
        val stream = FileInputStream(fd.fileDescriptor)
        val channel = stream.channel
        return channel.map(
            FileChannel.MapMode.READ_ONLY,
            fd.startOffset,
            fd.declaredLength
        )
    }

    //Preprocesa imagen, escala a 280x280 y normaliza a [0,1]
    private fun preprocess(bitmap: Bitmap): ByteBuffer {
        val scaled = Bitmap.createScaledBitmap(bitmap, IMG_WIDTH, IMG_HEIGHT, true)
        val buffer = ByteBuffer.allocateDirect(1 * IMG_HEIGHT * IMG_WIDTH * 3 * 4)
        buffer.order(ByteOrder.nativeOrder())

        val pixels = IntArray(IMG_WIDTH * IMG_HEIGHT)
        scaled.getPixels(pixels, 0, IMG_WIDTH, 0, 0, IMG_WIDTH, IMG_HEIGHT)

        for (pixel in pixels) {
            buffer.putFloat(((pixel shr 16) and 0xFF) / 255.0f)  // R
            buffer.putFloat(((pixel shr 8)  and 0xFF) / 255.0f)  // G
            buffer.putFloat( (pixel          and 0xFF) / 255.0f)  // B
        }
        buffer.rewind()
        return buffer
    }

    
    fun classify(bitmap: Bitmap): Map<String, Float> {
        // Preprocesar la imagen
        val input = preprocess(bitmap)

        //Pasar por el backbone para obtener el vector de caracteristicas
        val features = Array(1) { FloatArray(FEATURE_SIZE) }
        backboneInterpreter.run(input, features)

        //Descifrar el clasificador en memoria (solo durante la inferencia)
        val decryptor = ModelDecryptor()
        val classifierBytes = decryptor.decryptModel(context, CLASSIFIER_FILE)
        val classifierBuffer = ByteBuffer.allocateDirect(classifierBytes.size)
        classifierBuffer.order(ByteOrder.nativeOrder())
        classifierBuffer.put(classifierBytes)
        classifierBuffer.rewind()
        
        //crea interprete de clasificador, que solo existe en memoria
        val classifierInterpreter = Interpreter(classifierBuffer, options)

        //Pasar el vector de caracteristicas por el clasificador
        val output = Array(1) { FloatArray(NUM_CLASSES) }
        classifierInterpreter.run(features, output)

        //Destruir clasificador y limpiar datos sensibles de memoria
        classifierInterpreter.close()
        classifierBytes.fill(0)     // sobreescribir bytes descifrados con ceros
        decryptor.clearKey()        // sobreescribir clave con ceros

        //Mapear resultados a nombres de clase
        return CLASS_NAMES.zip(output[0].toList()).toMap()
    }

   //libera backbone
    fun close() {
        backboneInterpreter.close()
    }
}