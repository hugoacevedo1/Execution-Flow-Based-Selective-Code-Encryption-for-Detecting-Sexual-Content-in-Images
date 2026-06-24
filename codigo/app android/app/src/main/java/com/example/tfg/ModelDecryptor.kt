package com.example.tfg

import android.content.Context
import javax.crypto.Cipher
import javax.crypto.spec.IvParameterSpec
import javax.crypto.spec.SecretKeySpec

class ModelDecryptor {

    companion object {
       //parte B de la clave, esta ofuscada
        private const val CLAVE_PARTE_B = "5223082D876825EF"

        // Tamaño del IV
        private const val IV_SIZE = 16
    }

    //Almacena la clave completa
    private var keyBytes: ByteArray? = null

    
    fun decryptModel(context: Context, encryptedAssetName: String): ByteArray {
        try {
            // Reconstruir la clave completa
            val parteA = hexStringToByteArray(BuildConfig.MODEL_KEY_A)
            val parteB = hexStringToByteArray(CLAVE_PARTE_B)
            keyBytes = parteA + parteB  // 128 bits =16 bytes

            // Lee fichero cifrado
            val encryptedData = context.assets.open(encryptedAssetName).use { stream ->
                stream.readBytes()
            }

            //Extrae el IV
            val iv = encryptedData.copyOfRange(0, IV_SIZE)

            //Extrae los datos cifrados
            val cipherData = encryptedData.copyOfRange(IV_SIZE, encryptedData.size)

            // Configurar AES en modo desencriptado
            val secretKey = SecretKeySpec(keyBytes, "AES")
            val ivSpec = IvParameterSpec(iv)
            val cipher = Cipher.getInstance("AES/CBC/PKCS5Padding")
            cipher.init(Cipher.DECRYPT_MODE, secretKey, ivSpec)

            //Desencriptar y devolver los bytes en claro
            return cipher.doFinal(cipherData)

        } catch (e: Exception) {
            throw RuntimeException(
                "Error al desencriptar el modelo '$encryptedAssetName': ${e.message}", e
            )
        }
    }

   //Sobreescribe la clave con 0 para limpiarla de memoria
    fun clearKey() {
        keyBytes?.let { key ->
            key.fill(0)
            keyBytes = null
        }
    }

   //Convierte string a byteArray
    private fun hexStringToByteArray(hex: String): ByteArray {
        val len = hex.length
        val data = ByteArray(len / 2)
        for (i in 0 until len step 2) {
            data[i / 2] = ((Character.digit(hex[i], 16) shl 4) +
                    Character.digit(hex[i + 1], 16)).toByte()
        }
        return data
    }
}