import tensorflow as tf
import tf2onnx
import onnx

model = tf.keras.models.load_model("clarityai_cnn_lstm.keras")

# Use the exact input shape shown in your earlier log: (None, 400), float32
input_signature = [tf.TensorSpec(shape=(None, 400), dtype=tf.float32, name="input_layer")]

onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=input_signature, opset=15)
onnx.save(onnx_model, "clarityai_cnn_lstm.onnx")

print("Saved clarityai_cnn_lstm.onnx")
