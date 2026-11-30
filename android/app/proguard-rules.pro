# Method native dipanggil lewat JNI berdasarkan nama -> jangan di-obfuscate.
-keepclasseswithmembernames,includedescriptorclasses class * {
    native <methods>;
}
-keep class com.crosschick.freshness.ml.FreshnessNative { *; }

# Nama konstanta enum disimpan di SQLite riwayat (status, confidence_level) dan SharedPreferences (tema) lewat
# Enum.name/valueOf → jangan diganti R8, agar data lama tetap terbaca setelah update aplikasi.
-keepclassmembers enum com.crosschick.freshness.** {
    <fields>;
    public static **[] values();
    public static ** valueOf(java.lang.String);
}
