
# ─TensorFlow Lite 
# No ofuscar las clases de TFLite para que el Interpreter funcione
-keep class org.tensorflow.lite.** { *; }
-keepclassmembers class org.tensorflow.lite.** { *; }
-dontwarn org.tensorflow.lite.**

# Kotlin Coroutines
-dontwarn kotlinx.coroutines.**

# Cifrado Java 
# Las clases de javax.crypto deben mantenerse para el desencriptado AES
-keep class javax.crypto.** { *; }
-keep class javax.crypto.spec.** { *; }



#-keepattributes SourceFile,LineNumberTable
#-renamesourcefileattribute SourceFile

-assumenosideeffects class android.util.Log {
    public static int v(...);
    public static int d(...);
    public static int i(...);
}