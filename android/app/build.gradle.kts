plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.crosschick.freshness"
    // Google Play: aplikasi baru wajib targetSdk 36 sejak 31 Agu 2026.
    compileSdk = 36
    ndkVersion = "27.0.12077973"

    defaultConfig {
        applicationId = "com.crosschick.freshness"
        minSdk = 24
        targetSdk = 36
        versionCode = 2           // 0.2.0 (2 Des 2026): gerbang "bukan ayam" untuk foto/galeri
        versionName = "0.2.0"

        ndk {
            // Tambahkan "x86_64" bila ingin menjalankan di emulator.
            abiFilters += listOf("arm64-v8a")
        }
        externalNativeBuild {
            cmake {
                // TFLite selalu dibangun Release: build Debug sangat lambat saat inferensi.
                arguments += listOf(
                    "-DANDROID_STL=c++_shared",
                    "-DCMAKE_BUILD_TYPE=Release",
                )
                cppFlags += "-std=c++17"
                // Hanya bangun library JNI aplikasi. Tanpa ini AGP membangun semua target
                // shared library/executable TFLite (termasuk wrapper Python yang butuh Python.h).
                targets += "freshness_jni"
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildTypes {
        debug {
            ndk {
                // Emulator di PC (x86_64). Rilis tetap arm64-v8a saja.
                abiFilters += "x86_64"
            }
        }
        release {
            isMinifyEnabled = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }

    androidResources {
        noCompress += "tflite"
    }

    buildFeatures {
        viewBinding = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

val cameraxVersion = "1.4.2"

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("androidx.constraintlayout:constraintlayout:2.2.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.8.7")
    implementation("androidx.exifinterface:exifinterface:1.3.7")
    implementation("com.google.android.material:material:1.12.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")

    // Kamera live (Mode 2: kotak panduan + label real-time)
    implementation("androidx.camera:camera-core:$cameraxVersion")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.camera:camera-view:$cameraxVersion")

    testImplementation("junit:junit:4.13.2")
}
