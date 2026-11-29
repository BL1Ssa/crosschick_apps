Letakkan file berikut di folder ini (atau jalankan scripts/copy_model_to_android.ps1):

  freshness_model.tflite   <- hasil training/export_tflite.py (model v1.0: 2 output, signature `serve`)
  labels.txt               <- urutan kelas, satu per baris (sama dengan training): segar, tidak_segar
  calibration.json         <- onset_h, rentang tampilan, ambang keyakinan & petunjuk kualitas (FreshnessScorer)
