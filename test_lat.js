const tf = require('@tensorflow/tfjs-node');

async function runLatencyBenchmark() {
  console.log("Building baseline MLP model...");
  
  // Define a simple Feed-Forward Neural Network
  const model = tf.sequential();
  model.add(tf.layers.dense({units: 16, inputShape: [6], activation: 'relu'}));
  model.add(tf.layers.dense({units: 8, activation: 'relu'}));
  model.add(tf.layers.dense({units: 1, activation: 'sigmoid'})); // Outputs probability between 0 and 1

  model.compile({optimizer: 'adam', loss: 'binaryCrossentropy', metrics: ['accuracy']});

  // Mock DOM Feature Vector: [hiddenIframes, scriptCount, domDepthpasswordInputs, emptyLinks, suspiciousForms
  const mockFeatures = tf.tensor2d([[1, 45, 1200, 1, 12, 1]]) 

  console.log("Running warmup inference...");
  // Run once to initialize the graph (warmup)
  model.predict(mockFeatures);

  console.log("Benchmarking inference latency...");
  const iterations = 100;
  const start = performance.now();
  
  for (let i = 0; i < iterations; i++) {
    tf.tidy(() => {
      const pred = model.predict(mockFeatures);
      pred.dataSync(); // Force tensor resolution to accurately benchmark execution time
    });
  }
  
  const end = performance.now();
  const avgLatency = (end - start) / iterations;

  console.log(`Average Inference Time over ${iterations} runs: ${avgLatency.toFixed(4)} milliseconds`);
}

runLatencyBenchmark();