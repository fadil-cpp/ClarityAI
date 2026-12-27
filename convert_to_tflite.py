import tensorflow as tf

model = tf.keras.models.load_model("clarityai_cnn_lstm.keras")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Force pure TFLite built-in ops (no Flex delegate needed)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]

tflite_model = converter.convert()
with open("clarityai_cnn_lstm.tflite", "wb") as f:
    f.write(tflite_model)

print(f"Saved pure TFLite model: clarityai_cnn_lstm.tflite ({len(tflite_model) / (1024*1024):.2f} MB)")
