import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
}

//Lee clave en local properties
val localProps = Properties().apply {
    val file = rootProject.file("local.properties")
    if (file.exists()) load(file.inputStream())
}
val modelKeyA: String = localProps.getProperty("MODEL_KEY_A", "")

android {
    namespace = "com.example.tfg"
    compileSdk = 36

    // Evita que Gradle comprima los .tflite y .enc al empaquetar
    androidResources {
        noCompress += listOf("tflite", "enc")
    }

    defaultConfig {
        applicationId = "com.example.tfg"
        minSdk = 24
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        // Inyecta la parte A de la clave como campo de BuildConfig
        buildConfigField("String", "MODEL_KEY_A", "\"$modelKeyA\"")
    }

    // Habilitar generacion de BuildConfig
    buildFeatures {
        buildConfig = true
    }

    buildTypes {
        debug {
            // En debug tambien inyectamos la clave para poder probar
            isMinifyEnabled = false
        }
        release {
            // Activar ofuscacion
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    kotlinOptions {
        jvmTarget = "11"
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.material)
    implementation(libs.androidx.activity)
    implementation(libs.androidx.constraintlayout)

    // TensorFlow Lite
    implementation("org.tensorflow:tensorflow-lite:2.13.0")
    implementation("org.tensorflow:tensorflow-lite-support:0.4.4")

    // UI
    implementation("androidx.cardview:cardview:1.0.0")

    // Coroutines
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3")

    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
}