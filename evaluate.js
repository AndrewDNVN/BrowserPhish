const tf = require('@tensorflow/tfjs-node');
const fs = require('fs');
const path = require('path');

//pulling only the untouched version of the data
//stems from feedback
const CONFIG = {
  MODEL_DIR: 'file://./tfjs_model/model.json',
  NORM_PATH: './tfjs_model/normalization.json',
  DATASET_PATH: './untouched_test.json', // './dataset.json' './untouched_test.json' for the clean version
  TEST_SPLIT: 1.0, // .2 when using dataset.json
  THRESHOLD: 0.5 // see ROC table
};

async function evaluateModel() {
  console.log("Loading model, metadata, and dataset.");
  
  if (!fs.existsSync('./tfjs_model')) {
    throw new Error("Trained model directory not found.");
  }
  // load model, bounds and the raw data for evaluation
  const model = await tf.loadLayersModel(CONFIG.MODEL_DIR);
  const normBounds = JSON.parse(fs.readFileSync(CONFIG.NORM_PATH, 'utf8'));
  const rawData = JSON.parse(fs.readFileSync(CONFIG.DATASET_PATH, 'utf8'));

  // Get the test slice
  const testSize = Math.floor(rawData.length * CONFIG.TEST_SPLIT);
  const testData = rawData.slice(rawData.length - testSize);

  //param's for data capture
  let tp = 0, fp = 0, tn = 0, fn = 0;

  console.log(`Evaluating on test split (${testData.length} samples).`);

  const scores = [];
  tf.tidy(() => {
    for (const sample of testData) {
      const normalized = sample.input.map((val, i) =>
        (val - normBounds.min[i]) / ((normBounds.max[i] - normBounds.min[i]) || 1)
      );
      const inputTensor = tf.tensor2d([normalized]);
      const score = model.predict(inputTensor).dataSync()[0];
      scores.push({ score, actual: sample.label });
    }
  });

  for (const thresh of [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]) {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (const { score, actual } of scores) {
      const pred = score >= thresh ? 1 : 0;
      if (pred === 1 && actual === 1) tp++;
      else if (pred === 1 && actual === 0) fp++;
      else if (pred === 0 && actual === 0) tn++;
      else if (pred === 0 && actual === 1) fn++;
    }
    const total = tp + fp + tn + fn;
    const acc = (((tp + tn) / total) * 100).toFixed(2);
    const fpr = ((fp / (fp + tn)) * 100).toFixed(2);
    const fnr = ((fn / (fn + tp)) * 100).toFixed(2);
    console.log(`Threshold ${thresh.toFixed(2)} | Acc: ${acc}% | FPR: ${fpr}% | FNR: ${fnr}% | TP:${tp} FP:${fp} TN:${tn} FN:${fn}`);
  }

};

evaluateModel();