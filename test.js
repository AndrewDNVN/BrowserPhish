const tf = require('@tensorflow/tfjs-node');

// Create a simple 2x2 matrix (tensor)
const tensor = tf.tensor([[1, 2], [3, 4]]);

console.log("TensorFlow version:", tf.version.tfjs);
console.log("Backend:", tf.getBackend());
console.log("Our Tensor:");
tensor.print();
